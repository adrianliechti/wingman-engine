# Jina Reranker v3.5

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Run inference locally on CPU, Metal or CUDA. The checkpoint link includes the model card and license terms.

[CLI](#cli) · [HTTP API](#http-api) · [Go API](#go-api) · [CUDA benchmarks](#cuda-benchmarks) · [Verification](#verification)

| Checkpoint | Download | CLI | Go method | HTTP POST |
| --- | ---: | --- | --- | --- |
| [jina-reranker-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 1.21 GB | `rerank` | `Rerank` | `/v1/rerank` |

## CLI

`task run` selects the command from the snapshot name. For a custom directory, pass both `REPO=jinaai/...` and `MODEL=/path/to/snapshot`, or use the corresponding `bin/wingman` subcommand with `-model /path/to/snapshot`. Use source weights (`Options.Bits = 0`).

```sh
task run REPO=jinaai/jina-reranker-v3.5 BACKEND=cpu -- \
  -query 'Where is Bern?' -document 'Bern is in Switzerland.' -document 'Paris is in France.' -top-n 1
```

The reranker scores passages together in groups of up to 125. It truncates the query at 1,024 tokens and each passage at 8,192 tokens. Results include the original text and zero-based document indices. Relevance scores are cosine similarities and can be negative. Use `-instruction` for additional guidance and `-return-embeddings` to include the selected document vectors.

## HTTP API

Start one checkpoint per server. Each exposes `/v1/models` and the operation listed in the table. Run the HTTP request in a second terminal.

```sh
task server REPO=jinaai/jina-reranker-v3.5 NAME=rank BACKEND=cpu LISTEN=127.0.0.1:8081
```

```sh
curl http://127.0.0.1:8081/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"rank","query":"Where is Bern?","documents":["Paris is in France.",{"text":"Bern is in Switzerland."}],"top_n":1}'
```

Reranking also accepts `instruction`, `return_documents` and `return_embeddings`.

## Go API

With `jina-reranker-v3.5` open, pass the query and the complete list of candidate documents together.

```go
model, err := engine.Open("jina-reranker-v3.5", engine.Options{Backend: "cpu"})
if err != nil {
    return err
}
defer model.Close()
ranked, err := model.Rerank(ctx, engine.RerankRequest{
    Query: "Where is Bern?", TopN: 1,
    Documents: []string{"Paris is in France.", "Bern is in Switzerland."},
})
if err != nil {
    return err
}
fmt.Println(ranked.Results[0].Index, ranked.Results[0].RelevanceScore)
```

## CUDA benchmarks

For long text inputs on CUDA, set `WINGMAN_CUDA_FP16=1` to enable fused attention for embeddings and reranking. This path uses FP16 operands and FP32 accumulation on supported Tensor Cores. These DGX Spark measurements include model loading and one CLI request per run.

| Workload | Default | `WINGMAN_CUDA_FP16=1` | Difference from default |
| --- | ---: | ---: | --- |
| Rerank 16 passages, 131,584 tokens across two blocks | 1,494.0 s | 106.5 s | Identical ordering, all scores within 0.000344 |

## Verification

Use `task verify REPO=jinaai/jina-reranker-v3.5` to check a download and `task test-model REPO=jinaai/jina-reranker-v3.5 BACKEND=cpu` to check inference.
