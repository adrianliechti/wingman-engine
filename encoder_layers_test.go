package engine

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

func TestGPUEncoderLayers(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	// More rows than one feed-forward slice.
	checkEncoderLayers(t, backend, [][2]int{{20, 15}, {6, 8}})
}

// Each kind has its own normalization, rotary layout, feed-forward block and
// attention regions. Compare the resident layers with the CPU and with the
// path that returns to the CPU after every operation.
func checkEncoderLayers(t *testing.T, backend string, sizes [][2]int) {
	for kind, config := range map[string]string{
		vision.Qwen: `{"hidden_size":144,"intermediate_size":272,"num_heads":2,"depth":2,"patch_size":4,
			"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":16}`,
		vision.Muse: `{"hidden_size":192,"intermediate_size":256,"num_attention_heads":2,"num_hidden_layers":2,"patch_size":4,
			"layer_types":["window_attention","full_attention"],"pos_emb_height":8,"pos_emb_width":8,"merge_size":2,"patch_temporal":2}`,
		vision.Inkling: `{"hidden_size":128,"mlp_ratio":4,"num_attention_heads":2,"num_hidden_layers":2,"native_patch_size":4,
			"adapter_merge_size":2,"posemb_grid_size":4,"projection_hidden_dim":64}`,
		vision.Mistral: `{"hidden_size":256,"intermediate_size":320,"num_attention_heads":2,"num_hidden_layers":2,"patch_size":14,"spatial_merge_size":2}`,
		vision.Gemma: `{"hidden_size":128,"intermediate_size":192,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,
			"num_hidden_layers":2,"patch_size":4,"pooling_kernel_size":3,"position_embedding_size":840,"standardize":true,
			"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":100}}`,
	} {
		t.Run(kind, func(t *testing.T) {
			e := randomEncoder(t, kind, config)
			ctx := context.Background()
			var frames []vision.Frame
			for i, size := range sizes {
				img := image.NewRGBA(image.Rect(0, 0, 256, 256))
				for j := range img.Pix {
					img.Pix[j] = byte(j * (i + 7) >> 3)
				}
				img.SetRGBA(3, 5, color.RGBA{255, 0, 0, 255})
				frames = append(frames, vision.Frame{A: img, B: img, Width: size[0], Height: size[1]})
			}
			want, err := e.Encode(ctx, frames)
			if err != nil {
				t.Fatal(err)
			}
			d, err := gpu.NewImageDevice(ctx, backend, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close()
			resident := &residentCounter{d, d.(vision.LayerDevice), 0}
			for name, device := range map[string]vision.Device{"resident": resident, "separate": struct{ vision.Device }{d}} {
				got, err := e.EncodeWithDevice(ctx, frames, device)
				if err != nil {
					t.Fatal(name, err)
				}
				var diff, norm float64
				for i := range want {
					for j, v := range want[i] {
						e := float64(got[i][j] - v)
						diff += e * e
						norm += float64(v) * float64(v)
					}
				}
				if e := math.Sqrt(diff / norm); !(e < 5e-5) {
					t.Errorf("%s relative error %g", name, e)
				}
			}
			if resident.runs == 0 {
				t.Error("no layers were resident")
			}
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err := e.EncodeWithDevice(canceled, frames, d); err != context.Canceled {
				t.Error(err)
			}
		})
	}
}

// Count the batches that did not fall back to separate operations.
type residentCounter struct {
	vision.Device
	layers vision.LayerDevice
	runs   int
}

func (r *residentCounter) EncodeLayers(x []float32, t vision.Tower) (bool, error) {
	ok, err := r.layers.EncodeLayers(x, t)
	if ok {
		r.runs++
	}
	return ok, err
}

// The constructor names the first missing parameter and its shape. Add random
// BF16 values until it accepts the checkpoint.
func randomEncoder(t *testing.T, kind, config string) *vision.Encoder {
	t.Helper()
	missing := regexp.MustCompile(`^(\S+): (?:expected floating point|missing or invalid vision matrix) \[([\d ]+)\]`)
	s := &checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{}}
	rng := rand.New(rand.NewPCG(5, 7))
	dir := t.TempDir()
	for {
		e, err := vision.New(kind, 96, json.RawMessage(config), s)
		if err == nil {
			return e
		}
		m := missing.FindStringSubmatch(err.Error())
		if m == nil {
			t.Fatal(err)
		}
		name, count := m[1], 1
		if strings.Contains(err.Error(), "matrix") {
			name += ".weight"
		}
		var shape []int
		for _, v := range strings.Fields(m[2]) {
			n, _ := strconv.Atoi(v)
			shape = append(shape, n)
			count *= n
		}
		data := make([]byte, 0, 2*count)
		for range count {
			v := rng.NormFloat64() / math.Sqrt(float64(shape[len(shape)-1]))
			if len(shape) == 1 {
				v = 1 + rng.NormFloat64()/10
			}
			data = binary.LittleEndian.AppendUint16(data, uint16(math.Float32bits(float32(v))>>16))
		}
		path := filepath.Join(dir, strconv.Itoa(len(s.Tensors)))
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		s.Tensors[name] = checkpoint.Tensor{File: path, DType: "BF16", Shape: shape, Size: int64(len(data))}
	}
}
