// Shared by the scalar harness, CUDA and the runtime Metal compiler.
// Keep these quoted includes in dependency order, one per line.
#include "common/platform.inc"
#include "common/weights.inc"

#include "kv/position.inc"
#include "kv/pack.inc"

#include "activation/gate.inc"
#include "activation/gelu.inc"
#include "activation/geglu.inc"
#include "activation/silu.inc"
#include "activation/head_gate.inc"
#include "activation/sqrelu.inc"
#include "activation/snake.inc"

#include "projection/dense.inc"
#include "projection/pack.inc"
#include "projection/slice_bias.inc"

#include "attention/score.inc"
#include "attention/softmax.inc"
#include "attention/mix.inc"
#include "attention/image_qk.inc"
#include "attention/rotate.inc"
#include "attention/causal.inc"
#include "attention/grouped.inc"
#include "attention/relative.inc"
#include "attention/rope.inc"
#include "attention/pool.inc"
#include "attention/index.inc"
#include "attention/select.inc"
#include "attention/mistral.inc"
#include "attention/inkling.inc"

#include "convolution/patch.inc"
#include "convolution/temporal.inc"
#include "convolution/causal.inc"
#include "convolution/inkling.inc"

#include "draft/history.inc"
#include "draft/dspark.inc"
#include "draft/dflash.inc"

#include "embedding/streams.inc"
#include "embedding/ple.inc"

#include "experts/route.inc"
#include "experts/project.inc"
#include "experts/shared.inc"
#include "experts/mistral.inc"

#include "normalization/modulate.inc"
#include "normalization/image.inc"
#include "normalization/rms.inc"
#include "normalization/l2.inc"
#include "normalization/gated_rms.inc"
#include "normalization/index.inc"
#include "normalization/inkling.inc"

#include "recurrent/decay.inc"
#include "recurrent/delta.inc"
#include "recurrent/gdp.inc"

#include "residual/add.inc"
#include "residual/streams.inc"
#include "residual/mistral.inc"
#include "residual/inkling.inc"

#include "sampling/select.inc"
