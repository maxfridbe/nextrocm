# Depth pixel-shuffle reproduction

The private operation is `ns_depth_pixel_shuffle_add`, declared in
[`depth.h`](../../kernels/image/depthanything/depth.h). Its indexing follows
`vid_pixel_shuffle_add_k` in nextcuda revision
`7475e214f73e72c2183ddc735e89628e3af14558`,
`kernels/diffusion/nsd_video.inc`, lines 136–147. The source-file SHA-256 is
recorded in [provenance.json](provenance.json).

The HIP implementation narrows the API to F32, checks positive dimensions and
bounded spans before device access, and computes the same scatter with one
rounded F32 addition. It does not replace the existing shared linear, layer
normalization, GELU, residual-add or attention operations. Those remain in
`kernels/ops/speech.hip`; shared image operations remain in
`kernels/diffusion/vision.hip`.

Run the CPU geometry/span test from the repository root:

```sh
c++ -std=c++17 -Wall -Wextra -Werror tooling/depth/geometry_test.cpp -o /tmp/depth-geometry-test
/tmp/depth-geometry-test
```

Build the selected target using `kernels/build.sh`. The resulting compatibility
runtime contains both the shared memory ABI and the pixel operation. The
pixel-only architecture silo intentionally does not contain the memory ABI and
cannot be supplied alone to this standalone validator.

```sh
python3 -B tooling/depth/validate_pixel.py /absolute/libnextrocm-runtime.so EXPECTED_SHA256 /absolute/new-output
```

Run that GPU command only within the repository's serialized watchdog, with
an explicitly selected device, externally pinned validator/runtime, a suitable
device-memory cap, host reserve and timeout. The validator neither stops
services nor acquires a GPU queue lock itself.

The fixed operator gate covers 15 shapes with `r=1,2,4`, batch and odd-dimension
cases, 1,389,948 F32 values, repeated full-byte comparisons, input immutability,
redzones, 19 rejected calls, valid recovery and allocation drop to zero.
Its CPU oracle uses forward scatter, independently of the kernel's inverse
output indexing. Saved `.f32` files contain expected bytes written **after**
full GPU equality assertions; they are not separate raw GPU dumps. Hash all
saved payloads and retain the external watchdog report with the native report.

This operator gate passed on gfx1035 and gfx803 with the frozen validator
recorded in `provenance.json`. That does not admit an arbitrary rebuilt runtime,
prove all shared math operations, or replace the original full Depth model
reference and lifecycle gates. No private model weights or run artifacts are
included here.
