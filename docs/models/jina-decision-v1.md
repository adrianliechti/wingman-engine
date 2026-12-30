# Jina Decision v1

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Run inference locally on CPU, Metal or CUDA. The checkpoint link includes the model card and license terms.

[CLI](#cli) · [HTTP API](#http-api) · [Go API](#go-api) · [Verification](#verification)

| Checkpoint | Download | CLI | Go method | HTTP POST |
| --- | ---: | --- | --- | --- |
| [jina-decision-v1](https://huggingface.co/jinaai/jina-decision-v1) | 51.65 GB | `decide` | `Decide` | `/v1/decisions` |

## CLI

`task run` selects the command from the snapshot name. For a custom directory, pass both `REPO=jinaai/...` and `MODEL=/path/to/snapshot`, or use the corresponding `bin/wingman` subcommand with `-model /path/to/snapshot`. Decision uses the Gemma 4 26B backbone with a dedicated scoring head and accepts the same [weight and KV settings](gemma-4.md#local-weight-precision).

Decision accepts a JSON file via `-input` or reads standard input. Use `choice` for named options, `noul` for a yes/no probability and `score` for the expected zero-based index of an ordered scale. Each question is evaluated separately against the shared state.

```sh
task run REPO=jinaai/jina-decision-v1 BACKEND=metal -- -input - <<'JSON'
{
  "state": "The latest deploy failed. Customers cannot publish.",
  "questions": {
    "team": {"type":"choice","instructions":"Who should help?","criteria":{"billing":"Charges and refunds","support":"Technical failures"}},
    "blocked": {"type":"noul","instructions":"Is the customer blocked?"},
    "severity": {"type":"score","instructions":"Rate the impact.","criteria":["none","minor","major","critical"]}
  }
}
JSON
```

## HTTP API

Start one checkpoint per server. Each exposes `/v1/models` and the operation listed in the table. Run the HTTP request in a second terminal.

```sh
task server REPO=jinaai/jina-decision-v1 NAME=decision BACKEND=metal LISTEN=127.0.0.1:8082
```

```sh
curl http://127.0.0.1:8082/v1/decisions -H 'Content-Type: application/json' \
  -d '{"model":"decision","state":"Customers cannot publish.","questions":{"blocked":{"type":"noul","instructions":"Is publishing blocked?"}}}'
```

Decisions support the keyed JSON format used by the CLI and Wingman's text `input` with a `questions` array of `predicate`, `choice` or `score` questions.

## Go API

With `jina-decision-v1` open, ask one or more questions about the same state. Use `json.RawMessage` for ordered choice criteria or decode the [CLI input](#cli) into an `engine.DecisionRequest` with `encoding/json`. Option order controls the assignment of marker tokens. Go maps are encoded in sorted key order.

```go
model, err := engine.Open("jina-decision-v1", engine.Options{Backend: "cpu", Bits: 4})
if err != nil {
    return err
}
defer model.Close()
result, err := model.Decide(ctx, engine.DecisionRequest{
    State: "Customers cannot publish.",
    Questions: map[string]engine.DecisionQuestion{
        "team": {Type: "choice", Criteria: json.RawMessage(`{"support":"Technical failures","billing":"Invoices"}`)},
        "blocked": {Type: "noul", Instructions: "Is publishing blocked?"},
    },
})
if err != nil {
    return err
}
fmt.Println(result.Answers["team"].Choice, *result.Answers["blocked"].Noul)
```

## Verification

Use `task verify REPO=jinaai/jina-decision-v1` to check a download and `task test-model REPO=jinaai/jina-decision-v1 BACKEND=cpu` to check inference.
