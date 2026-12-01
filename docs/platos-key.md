# Plato's Key donor encoding

This port adds Qwen3.5-0.8B text encoding and the matching Plato's Key ridge
projection into MiniMax-H3's 5120-wide conditioning space. The published small
donor is **0.8B**, not 0.9B. It is distinct from the published 9B donor.

The output is a feature array for a compatible consumer. This does not add an
H3 generator or image-understanding model. The existing Qwen-Image encoder uses
4096-wide features and cannot accept this H3 key's output.

## Pinned inputs

Both repositories declare Apache-2.0 licensing in their model metadata.

| Input | Revision | SHA-256 |
|---|---|---|
| [Qwen3.5-0.8B Q8_0 GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) | `1c0b5292de5ccd62235595d1557c0d70d46c3d9d` | `49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30` |
| [0.8B ridge key](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3) | `973b0fb2c7a758f31c8874982070e94ad2fa1226` | `ac7800190af65e7dd51f6286d851c6cf362b93177106daddde1a5d744e43de34` |

The files are 833,590,240 and 20,997,108 bytes respectively. Download size is
not a measured GPU memory requirement.

## Execution contract

The command takes local, pinned inputs and creates a new output directory:

```sh
nextrocm platos-key encode \
  --donor /path/to/Qwen3.5-0.8B-Q8_0.gguf \
  --key /path/to/minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors \
  --text-file prompt.txt --out conditioning-output --gpu 0
```

It writes `conditioning.f32` (little-endian rows of 5120 F32 values),
`tokens.json`, and `report.json`. The report identifies the inputs and output,
records the shape and elapsed encoding time, and reports token truncation.
An existing output directory is rejected. Runtime and silo selection use the
normal nextrocm loader settings.

The native encoder uses plain donor tokenization without a chat template or
automatic BOS/EOS insertion, up to 512 tokens. It rejects literal special-token
inputs until masking parity is established. It takes normalized hidden rows
from the 24-layer main decoder and skips the vocabulary projection. Fused GGUF
QKV/gate and beta/alpha tensors are exposed as checked, nonoverlapping row views;
their arithmetic is unchanged.

After collecting the hidden rows, the encoder releases the donor and its
session before allocating the ridge projector. The projection uses the
existing Qwen35 F32 matrix-vector and bias-add operations. Sink replacement is
an explicit library option requiring a supplied native sink; the command-line
path disables it. LoRA and vision keys are outside this port's scope.

## Validation boundaries

CPU references separate implementation correctness from quantization effects.
The native Q8 path is compared with independent equations using the same Q8
weights. Projection is compared with an unfused F64 calculation from the actual
native hidden rows, with a prospective floating-point error bound.

A separate CPU diagnostic compares Q8 and BF16 GGUF weights using the same F32
equations and official-tokenizer prompt IDs. Across four prompts, normalized
hidden-state relative L2 differences are about 1.62–2.01%. Projected whole-array
differences are about 0.110–0.383%, but the worst individual rows differ by
5.09–10.67%. Whole-array averages therefore do not establish downstream quality.
This diagnostic is neither BF16 activation execution nor an H3 image-quality
test.

The first hardware lifecycle check passed on both Mycroft and WOPR: all 26
hidden-state taps for a 17-token fixture matched the original full-forward
path bit for bit, with matching checkpoints and next-token logits. Callback
failure/reset checks passed and tracked device allocations returned to zero.
Sampled process DRM peaks were 1,208,885,248 and 1,212,526,592 bytes respectively.
These are diagnostic process peaks, not a general maximum for all prompts.

With both paths consuming every normalized row, matched ABBA measurements for
that fixture reduced scalar encoding time from 1.357 to 0.904 seconds on
Mycroft and from 1.195 to 0.816 seconds on WOPR by skipping the vocabulary head.
Chunk-eight encoding took 0.381 and 0.632 seconds, combining batching with head
skipping. These measurements exclude model loading and ridge projection.

Independent numerical validation passed on both machines for lengths 1, 8,
17, and 33: all 26 captured hidden-state arrays per case met the original donor
gate (`0.05 + 0.01 * abs(reference)` per value). Both GPU projection and folded
host projection met their prospective bounds against the unfused F64 mapping
of the actual native normalized rows. No tolerance was changed after capture.
The largest donor absolute difference was 0.002079. Sampled DRM peaks for these
staged donor-plus-projection captures were 1,156,427,776 bytes on Mycroft and
1,159,258,112 bytes on WOPR. Those capture programs do not report allocator
counters; the headless cleanup result above is a separate check.

## Dedicated silo performance

Mycroft's 33-token warm-encoder ABBA comparison passed full normalized-row and
checkpoint equality across all legs, the independent CPU gate, and allocation
cleanup checks. Each leg used three warmups and five measured passes, including
the normalized-row readbacks required by the encoder API.

| Mycroft configuration | Baseline median | Two-row variant median | Reduction |
|---|---:|---:|---:|
| Scalar, chunk 1 | 1.763958 s | 0.946703 s | 46.33% |
| Batched, chunk 8 | 0.711186 s | 0.685473 s | 3.62% |

These are pooled medians of ten measured passes per mode, excluding loading
and ridge projection. Mycroft is an integrated GPU; PCIe transfer-link matching
is not applicable, and GPU clock telemetry was not collected for these legs.
The result supports a bounded workload improvement, not a universal speedup.

The selected Mycroft configuration is chunk 8 with the two-row variant. It uses
a dedicated Plato silo directory; ordinary service silos and existing Qwen
models keep their settings. The variant exports only `nq35_mv`, preserves the
original reduction order for each output, and delegates non-Q8 types to the
original implementation. WOPR's full numerical and checkpoint checks also
passed; its fastest observed configuration uses **chunk 1**, rather than
Mycroft's chunk 8. A final four-leg comparison against the existing specialized
scalar mode measured 1.263732 versus 1.131835 seconds (10.44% lower observed
latency). All 32 normalized-row arrays and four checkpoints matched exactly,
and the independent CPU and cleanup gates passed.

WOPR's PCIe link ran at 2.5 GT/s in both baseline legs and one candidate leg,
but at 8 GT/s in the other candidate leg. The candidate's 2.5 GT/s leg was
still faster than both baseline legs. This supports the observed configuration
choice, but the four legs do not isolate kernel performance under identical
hardware conditions. No power settings were changed, and no universal kernel
speedup is claimed.

To opt into the dedicated profile, set the loader variables for this command
only. On Mycroft, use the deployed distribution directory and chunk 8:

```sh
NEXTROCM_LIB="$DIST/libnextrocm-llm.so" \
NS_SILO=1 NS_SILO_NAME=qwen35 NS_SILO_REQUIRED=1 NS_SILO_VARIANT=two-rows \
NS_SILO_DIR="$DIST/platos-silo" NS_Q35_SCALAR=0 NS_Q35_CHUNK=8 \
  "$DIST/nextrocm" platos-key encode \
  --donor "$MODELS/platos-key-qwen35-0.8b/Qwen3.5-0.8B-Q8_0.gguf" \
  --key "$MODELS/platos-key-qwen35-0.8b/minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors" \
  --text-file prompt.txt --out conditioning-output --gpu 0
```

`DIST` is the deployment's distribution directory and `MODELS` its model
directory. For WOPR, change `NS_Q35_CHUNK=8` to `NS_Q35_CHUNK=1` and use its own
deployed distribution. The ordinary command without these overrides remains available.
Do not copy a variant compiled for one GPU architecture onto another card.

The reproducible CPU reference and prospective numerical gates are in
[`reference/platos-key`](../reference/platos-key/README.md). Compact
[`performance receipts`](../reference/platos-key/performance.json) distinguish
the headless baseline, batched execution, and silo comparisons. The optional
[`kernel build and operator checks`](../tooling/platos-key/README.md) preserve
the original runtime and do not install or auto-enable a variant.

## Deployment and lifecycle

The encoder CLI is deployed and tested on both Mycroft and WOPR. The installed
binary SHA-256 is
`95d3554a804b9411d127a813f568617b0c52c16073c7d650146dba3aa6856799`.
This is a binary identity, not a Git commit identifier.

For the 23-token official-tokenizer prompt, each installed command's complete
117,760-value conditioning output matched its own card's validated baseline
bit for bit. The production API also passed cancellation before loading,
after loading, during donor taps, and after the first projection row; every
retry matched the full baseline and tracked device allocations returned to
zero after every call. These checks do not claim forced interruption of an
in-flight HIP kernel or downstream H3 quality.
Mycroft's API cancellation probe used the standard silo; its selected variant
has separate installed-output parity checks. WOPR's cancellation probe used
the selected two-row variant with chunk 1.

Both final live checks verified the running binary, unchanged complete model
registries (34 entries on Mycroft and 5 on WOPR), unchanged existing runtime
libraries, 16 ready voices per host, unloaded workers, and an idle GPU in auto
mode. The donor/key files are separate encoder assets, not a registered H3
generator. See the compact [deployment receipts](../reference/platos-key/deployment.json)
for input, variant, installed-output and audit identities.
