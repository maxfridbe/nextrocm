# Relative depth

Depth Anything V2 Small estimates relative inverse depth from an RGB or RGBA picture: nearby surfaces are brighter. Values are relative, not metres. This port exposes the native CLI and engine depth method; it does not add a depth web UI or video-control workflow.

```sh
nextrocm models pull depth-anything-v2-small
nextrocm image depth picture.png --model depth-anything-v2-small --out depth-output
```

The command writes a grayscale PNG, normalized input floats, and the full network depth floats for reference comparison. The processor preserves aspect ratio on a 14-pixel grid near 518 pixels. Input pictures are limited to 40 million pixels; the processed patch sequence must fit the existing 4096-token attention bound. The Small checkpoint is Apache-2.0; larger non-commercial checkpoints are not supported.

The 2 GiB process reservation covers a conservative 1,669,493,508-byte tensor bound, including old and new arenas during resizing, plus a 256 MiB allowance for the driver and allocation rounding. That allowance is a budget, not a universal driver-memory guarantee. The native admission check separately requires 1 GiB of free device memory; that reserve is not allocated and is not counted twice in the card reservation. The scheduler also retains its own headroom. The required `depth-anything-v2` silo supplies pixel shuffle; the existing shared runtime supplies the other operations. Actual numerical and hardware validation belongs to the release receipt; source availability alone is not a passing GPU test.
