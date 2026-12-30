package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"image"
	"io"
	"log"
	"net/http"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/media"
	"github.com/adrianliechti/wingman/config"
	"github.com/adrianliechti/wingman/pkg/policy/noop"
	"github.com/adrianliechti/wingman/server/openai/embeddings"
	"github.com/adrianliechti/wingman/server/openai/models"
	"github.com/adrianliechti/wingman/server/openai/shared"
	"github.com/go-chi/chi/v5"
)

type encoderEngine interface {
	Task() string
	Embed(context.Context, engine.EmbedRequest) (engine.EmbedResult, error)
	Rerank(context.Context, engine.RerankRequest) (engine.RerankResult, error)
	Decide(context.Context, engine.DecisionRequest) (engine.DecisionResult, error)
}

type encoderAPI struct {
	name  string
	model encoderEngine
}

var errInference = errors.New("model inference failed")

func modelError(err error) error {
	if errors.Is(err, engine.ErrInvalidRequest) {
		return err
	}
	// Keep backend details in the server log.
	log.Printf("model inference failed: %v", err)
	return errInference
}

// Expose only the operation implemented by this checkpoint. The embedding
// route extends the OpenAI input with task selection and inline media.
func encoderHandler(name string, model encoderEngine) http.Handler {
	cfg := &config.Config{Policy: noop.New()}
	cfg.RegisterModel(name)
	api := encoderAPI{name, model}
	r := chi.NewMux()
	r.Route("/v1", func(r chi.Router) {
		models.New(cfg).Attach(r)
		switch model.Task() {
		case "embed":
			r.Post("/embeddings", api.handle(api.embed))
		case "rerank":
			r.Post("/rerank", api.handle(api.rerank))
		case "decide":
			r.Post("/decisions", api.handle(api.decide))
		}
	})
	return http.MaxBytesHandler(r, 4<<20)
}

func (a encoderAPI) handle(call func(context.Context, []byte) (any, error)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		body, err := io.ReadAll(r.Body)
		var limit *http.MaxBytesError
		if errors.As(err, &limit) {
			shared.WriteError(w, http.StatusRequestEntityTooLarge, err)
			return
		}
		if err == nil {
			err = json.Unmarshal(body, &req)
		}
		if err != nil {
			shared.WriteError(w, http.StatusBadRequest, err)
			return
		}
		if req.Model != "" && req.Model != a.name {
			shared.WriteError(w, http.StatusNotFound, fmt.Errorf("unknown model %q", req.Model))
			return
		}
		resp, err := call(r.Context(), body)
		if err != nil {
			status := http.StatusBadRequest
			if errors.Is(err, errInference) {
				status = http.StatusInternalServerError
			}
			shared.WriteError(w, status, err)
			return
		}
		shared.WriteJson(w, resp)
	}
}

func inlineImage(s string, pixels *int) (image.Image, error) {
	header, data, ok := strings.Cut(s, ",")
	if !ok || !strings.HasPrefix(header, "data:image/") || !strings.HasSuffix(header, ";base64") {
		return nil, errors.New("expected a base64 image data URL")
	}
	raw, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, err
	}
	return media.Decode(bytes.NewReader(raw), pixels)
}

func embeddingInput(raw jsontext.Value, pixels *int) (engine.EmbeddingInput, error) {
	var in engine.EmbeddingInput
	if raw.Kind() == '"' {
		err := json.Unmarshal(raw, &in.Text)
		return in, err
	}
	var part struct {
		Text  *string   `json:"text"`
		Image *string   `json:"image"`
		Video []string  `json:"video"`
		FPS   float64   `json:"fps"`
		Audio []float32 `json:"audio"`
	}
	if err := json.Unmarshal(raw, &part, json.RejectUnknownMembers(true)); err != nil {
		return in, err
	}
	if part.Text == nil && part.Image == nil && len(part.Video) == 0 && len(part.Audio) == 0 {
		return in, errors.New("expected text, image, video or audio input")
	}
	if part.Text != nil {
		in.Text = *part.Text
	}
	if part.Image != nil {
		img, err := inlineImage(*part.Image, pixels)
		if err != nil {
			return in, err
		}
		in.Image = img
	}
	for _, frame := range part.Video {
		img, err := inlineImage(frame, pixels)
		if err != nil {
			return in, err
		}
		in.Video = append(in.Video, img)
	}
	in.Audio, in.FPS = part.Audio, part.FPS
	return in, nil
}

func (a encoderAPI) embed(ctx context.Context, body []byte) (any, error) {
	var req struct {
		Input      jsontext.Value `json:"input"`
		Task       string         `json:"task"`
		PromptName string         `json:"prompt_name"`
		Dimensions *int           `json:"dimensions"`
		Encoding   string         `json:"encoding_format"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, err
	}
	if req.Encoding != "" && req.Encoding != "float" && req.Encoding != "base64" {
		return nil, errors.New("encoding_format must be float or base64")
	}
	in := engine.EmbedRequest{Task: req.Task, PromptName: req.PromptName}
	if req.Dimensions != nil {
		if *req.Dimensions < 1 {
			return nil, errors.New("dimensions must be positive")
		}
		in.Dimensions = *req.Dimensions
	}
	values := []jsontext.Value{req.Input}
	if req.Input.Kind() == '[' {
		if err := json.Unmarshal(req.Input, &values); err != nil {
			return nil, err
		}
	}
	pixels := 64 << 20
	for i, raw := range values {
		if raw.Kind() == '[' {
			var parts []jsontext.Value
			if err := json.Unmarshal(raw, &parts); err != nil || len(parts) == 0 {
				return nil, fmt.Errorf("input %d needs at least one part", i)
			}
			var fused engine.EmbeddingInput
			for j, p := range parts {
				input, err := embeddingInput(p, &pixels)
				if err != nil {
					return nil, fmt.Errorf("input %d part %d: %w", i, j, err)
				}
				fused.Parts = append(fused.Parts, input)
			}
			in.Inputs = append(in.Inputs, fused)
			continue
		}
		input, err := embeddingInput(raw, &pixels)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		in.Inputs = append(in.Inputs, input)
	}
	out, err := a.model.Embed(ctx, in)
	if err != nil {
		return nil, modelError(err)
	}
	resp := embeddings.EmbeddingList{Object: "list", Model: a.name,
		Usage: &embeddings.Usage{PromptTokens: out.InputTokens, TotalTokens: out.InputTokens}}
	for i, vector := range out.Embeddings {
		item := embeddings.Embedding{Object: "embedding", Index: i, Embedding: vector}
		if req.Encoding == "base64" {
			buf, err := binary.Append(nil, binary.LittleEndian, vector)
			if err != nil {
				return nil, err
			}
			item.Embedding = base64.StdEncoding.EncodeToString(buf)
		}
		resp.Data = append(resp.Data, item)
	}
	return resp, nil
}

type document struct {
	Text string `json:"text"`
}

func (a encoderAPI) rerank(ctx context.Context, body []byte) (any, error) {
	var req struct {
		Query            string           `json:"query"`
		Documents        []jsontext.Value `json:"documents"`
		TopN             int              `json:"top_n"`
		Instruction      string           `json:"instruction"`
		ReturnDocuments  *bool            `json:"return_documents"`
		ReturnEmbeddings bool             `json:"return_embeddings"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, err
	}
	in := engine.RerankRequest{Query: req.Query, TopN: req.TopN, Instruction: req.Instruction, ReturnEmbeddings: req.ReturnEmbeddings}
	for i, raw := range req.Documents {
		var doc struct {
			Text *string `json:"text"`
		}
		if raw.Kind() == '"' {
			if err := json.Unmarshal(raw, &doc.Text); err != nil {
				return nil, err
			}
		} else if err := json.Unmarshal(raw, &doc); err != nil || doc.Text == nil {
			return nil, fmt.Errorf("document %d must be a string or a text object", i)
		}
		in.Documents = append(in.Documents, *doc.Text)
	}
	out, err := a.model.Rerank(ctx, in)
	if err != nil {
		return nil, modelError(err)
	}
	type ranked struct {
		Index     int       `json:"index"`
		Document  *document `json:"document,omitzero"`
		Score     float64   `json:"relevance_score"`
		Embedding []float32 `json:"embedding,omitempty"`
	}
	results := make([]ranked, len(out.Results))
	for i, r := range out.Results {
		results[i] = ranked{Index: r.Index, Score: r.RelevanceScore, Embedding: r.Embedding}
		if req.ReturnDocuments == nil || *req.ReturnDocuments {
			results[i].Document = &document{Text: r.Document}
		}
	}
	return map[string]any{"model": a.name, "results": results, "usage": map[string]int{"total_tokens": out.InputTokens}}, nil
}
