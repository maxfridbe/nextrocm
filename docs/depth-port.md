# Depth Anything V2 Small

The native image engine supports relative inverse depth from individual pictures through `image depth`. It uses the Small checkpoint, DINOv2-S/14 backbone and DPT head in float32. Near surfaces have larger values; outputs are not distances in metres. This port adds no depth browser UI or video-control workflow.

The exact 99,173,660-byte checkpoint is [Depth-Anything-V2-Small-hf at revision 5426e4f0](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99), SHA-256 `3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70`. Its Apache-2.0 license applies to the Small checkpoint; Base and Large are not supported by this port. Model licensing does not override repository component licenses.

## Build and use

Build the native libraries for the actual GPU target using `kernels/build.sh --target gfx1035 --out /absolute/new-build --execute` (use `gfx803` for RX 550). The manifest retains existing speech and vision arithmetic and adds one checked F32 pixel-shuffle kernel. The `depth-anything-v2` silo exports only that new operation; other operations resolve from the existing shared image library. Build the CLI through the normal repository build/embedding procedure, or select the matching libraries explicitly.

```sh
nextrocm models pull depth-anything-v2-small
NEXTROCM_LIB=/absolute/new-build/libnextrocm-image.so \
NS_SILO_DIR=/absolute/new-build/silo NS_SILO_REQUIRED=1 NS_SILO_VARIANT=none \
  nextrocm image depth picture.png --model depth-anything-v2-small --out depth-output
```

The command writes a grayscale depth PNG and complete F32 input/depth arrays. Standalone CLI validation uses explicit silo environment settings; the card also requires the silo for managed worker launches. Do not infer web support from an enabled image-model card.

## Validation on two GPUs

Four fixed inputs were compared against the unchanged original CPU reference: a constant image, an edge, a rectangular picture and a square scene. All eight complete arrays passed; each native network output also repeated with identical bits. Both runs required the pixel-only silo and used their previously deployed shared image runtime. This is bounded numerical and lifecycle evidence, not a general depth-quality evaluation.

| Measurement | Mycroft, gfx1035 | WOPR, RX 550 gfx803 |
|---|---:|---:|
| Maximum input error | 4.7684e-7 | 4.7684e-7 |
| Maximum depth error / CPU range | 1.8446e-5 | 1.4710e-5 |
| Sampled process GPU allocation | 0.837 GB | 0.841 GB |
| Tracked allocation peak | 0.966 GB | 0.966 GB |
| Tracked bytes after model drop | 0 | 0 |
| Memory samples | 387 | 767 |

Network timings below include upload, GPU work and depth readback, but exclude model loading, CPU preprocessing, final resize and PNG writing. They are first-pass timings for these fixed fixtures, not a general throughput benchmark.

| Processed input | Mycroft | WOPR |
|---|---:|---:|
| Constant, 518×518 | 3.011 s | 5.377 s |
| Edge, 686×518 | 4.981 s | 10.460 s |
| Picture, 518×980 | 10.268 s | 20.849 s |
| Scene, 518×518 | 2.962 s | 5.417 s |

GPU allocation measurements are sampled DRM VRAM+GTT, not a continuous physical-VRAM bound. Both process groups drained. Source hashes, exact runtime/checkpoint identities and independently checked numerical results are in [the source-only provenance receipt](../reference/depthanything/provenance.json). Full reproduction and fixed acceptance criteria are in [the CPU reference instructions](../reference/depthanything/README.md).

## Memory admission

The 2 GiB card reservation budgets allocated process memory. Across all admitted patch grids (at most 4096 tokens including the class token), the conservative tensor bound is 1,669,493,508 bytes, including overlapping old/new arenas during resizing, two position buffers and two zero-index buffers. Adding a 256 MiB driver/rounding allowance gives 1,937,928,964 bytes, below 2 GiB. The allowance is a budget, not a universal driver-memory guarantee.

The native 1 GiB free-memory reserve remains unchanged and is separate from allocated memory. The scheduler retains its own headroom. Inputs are bounded to 40 million pixels; processed attention sequences exceeding the native token bound are rejected before preprocessing/workspace allocation. The fixed Small tensor geometry is validated before weights reach the GPU, and workspace admission occurs before allocation.

## Installed deployment, 2026-11-30

Depth Anything V2 Small is installed and registered on Mycroft and WOPR. Both installed CLIs passed `image depth --model depth-anything-v2-small` with the required pixel-only silo and their existing shared image runtime. The installed binary SHA-256 is `a62e32576e86e559f721ca68c00e89b8ded0f18a4cb9fe0a3024fc7214a0d212`; this identifies the executable, not a Git commit.

Each installed test checked all 1,522,920 input values and 507,640 depth values for the rectangular fixture against the CPU reference, in addition to the earlier four-fixture validation. Input error was 4.7684e-7 on both hosts. Depth error divided by the CPU range was 1.3704e-5 on Mycroft and 1.4710e-5 on WOPR, below the fixed 1e-4 limit.

| Installed CLI measurement, 518×980 processed input | Mycroft | WOPR |
|---|---:|---:|
| Mean time per picture, two timing runs | 10.320 s | 21.051 s |
| Sampled process GPU allocation | 0.837 GB | 0.840 GB |

These times include preprocessing, network execution and final resize, but exclude model loading and PNG/file writing. They describe this fixture, not general throughput. Both test process groups drained. The installed CLI does not expose allocator-drop counters; the earlier capture harness supplies that separate evidence.

Deployment health checks passed on both hosts. Existing registry objects and ordering were preserved: Mycroft went from 31 to 34 entries (Depth, VoxCPM2 and VibeVoice 1.5B INT8 added), and WOPR from four to five (Depth added). The [small deployment receipt](../reference/depthanything/deployment.json) retains binary, runtime and audit hashes without private paths or raw fixture data. Depth remains CLI-only; these checks do not add a depth browser interface or video workflow.
