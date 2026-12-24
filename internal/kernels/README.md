# Kernel layout

Use `internal/kernels/<family>/<operation>.<extension>`. Keep the Go reference,
native implementations and tests for an operation together. Add a file only
for a backend that implements it.

For example, Jina text, vision encoders and Qwen-Image diffusion share the
GPU implementation of grouped attention.

| Part | Location |
| --- | --- |
| Adapter selection and sequence boundaries | [Jina model](../jina/ops.go) and [text layers](../jina/text.go) |
| CPU scratch and device calls | [cpu.Device](../cpu/device.go) |
| Device buffers and native dispatch | [gpu.Device](../gpu/device.go) and [GPU attention](../gpu/attention.go) |
| CPU math and reference cases | [attention.Grouped](attention/grouped.go) and [grouped_test.go](attention/grouped_test.go) |
| Shared scalar, Metal and CUDA entry point | [wm_attention_grouped](attention/grouped.inc) |
| Metal specialization | [wm_attention_grouped_tile128](attention/grouped.metal) |
| Bidirectional image attention | [Metal](attention/image.metal) and [CUDA](attention/image.cuh) |
| CUDA launch conditions | [wm_launch_attention_grouped](attention/grouped.cuh) |

## Where code belongs

- Models choose the sequence of operations, weights, masks and adapters.
- Each backend has an [executor](../cpu/executor.go) for [graph programs](../graph)
  and a [device](../cpu/device.go) for encoder calls. The [GPU executor](../gpu/executor.go)
  and [GPU device](../gpu/device.go) follow the same split. Methods that
  schedule work or need private backend state stay in the backend package.
- Kernels operate on supplied buffers. A Go package can use the matrix and
  parallel primitives in [dense](../dense). Native-only families need no Go
  package. Shared parameter layouts and platform helpers live in [common](common).
- Use the family as the Go package name, as in `attention.Grouped`. Both
  devices expose `GroupedAttention`. The native command is `ATTENTION_GROUPED`
  and the entry point is `wm_attention_grouped`. A suffix can describe a tile
  or data format. Use a model name when it changes the computation, as in
  [Inkling's relative bias and attention sink](attention/inkling.inc).

## Adding an operation

1. Define the layout, dimensions, supported formats and masking behavior.
   Put reference tests beside the implementation. Cover partial tiles,
   boundary positions and fallback cases as applicable.
2. For a new native command, append a row to [ops.def](../gpu/ops.def).
   Row order determines the numeric ID. The last field maps a graph step to
   that command. Leave it empty for a command submitted directly by a device.
   Existing commands can gain specializations without another ID.
3. Put the portable entry point in a `.inc` file. Include it once in
   [portable.h](portable.h), after its dependencies. CUDA and the scalar
   harness include that header. The [Metal source builder](sources.go)
   reads the same ordered includes.
4. For a Metal specialization, list its `.metal` file in
   [metal.sources](metal.sources) and its pipeline and device requirements
   in [metal.def](../gpu/metal.def). For CUDA, include the `.cuh` file from
   [cuda.cu](../gpu/cuda.cu) and check eligibility in the family dispatcher.
   Keep the portable path available for unsupported shapes.
5. Run `task test` for CPU and scalar parity. Run `task test-gpu BACKEND=metal`
   or `task test-gpu BACKEND=cuda` on matching hardware. The registry and
   source checks also run in CPU-only builds.
