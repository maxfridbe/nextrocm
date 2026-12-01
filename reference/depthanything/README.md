# Depth Anything CPU reference

`ref.py` is the unchanged CPU-only reference from nextcuda commit `7475e214f73e72c2183ddc735e89628e3af14558`. It constructs the Transformers model from the fixed Small configuration and reads a local safetensors checkpoint. It does not execute model-repository code or download weights. `provenance.json` records source, checkpoint, environment and validation identities. The original `compare_upstream.py` only prints diagnostics; it is not an acceptance test.

Use the pinned Small checkpoint from the [model card](../../model-cards/image/depth-anything-v2-small.yml). The tested CPU environment was PyTorch `2.9.1+cpu`, Transformers `4.57.3`, NumPy `2.3.5`, Pillow `12.0.0`, and safetensors `0.7.0`. Install CPU PyTorch in an isolated environment, then the other pinned packages. Keep at least 8 GiB host memory available beyond reference workspace.

Prepare at least four PNGs with unique simple stems, including square and rectangular pictures, a constant image and an edge. Supply the **same files** to both runs. Run from the repository root, with `MODEL` set to the pinned checkpoint path:

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -I reference/depthanything/ref.py --model "$MODEL" --out cpu-reference \
  square.png rectangle.png constant.png edge.png
python reference/depthanything/freeze_reference.py \
  --model "$MODEL" --reference cpu-reference --out reference-manifest.json \
  square.png rectangle.png constant.png edge.png
```

Record the printed manifest SHA-256 **before native execution**. The freezer requires the exact model and oracle hashes, complete finite output arrays, and at least four distinct fixtures. Retain the Python environment and command logs separately.

Build `depth_capture` with `cargo build --release -p nextrocm-image-depthanything --example depth_capture`. Run under the repository GPU watchdog, with the correct image runtime, required depth silo, external input hashes, an exclusive GPU lease and a device allocation cap. The capture arguments are `MODEL NEW_OUTPUT_DIR PICTURE...`; it requires `NEXTROCM_LIB`, checks the checkpoint hash, repeats each network output bit-for-bit, records all output hashes, and checks allocation cleanup. Its `CAPTURE_COMPLETE` status is not a numerical pass.

```sh
python reference/depthanything/compare_strict.py reference-manifest.json \
  cpu-reference native-output --manifest-sha256 "$FROZEN_MANIFEST_SHA256" \
  --output comparison.json
python reference/depthanything/test_compare_strict.py
```

The prospective limits, fixed before GPU output review, are full-input maximum absolute error ≤ `1e-6` and full-depth maximum absolute error divided by the CPU depth range ≤ `1e-4`. A zero CPU range requires exact values. Missing fixtures, changed hashes, wrong byte lengths, nonfinite values or any failed limit reject the comparison. These are this port's declared limits, not acceptance criteria inferred from the upstream diagnostic script.

Private fixture pictures, full arrays, checkpoints, binaries and device logs are deliberately not included here. The source-only receipt retains their hashes and measured results; it does not substitute for rerunning the complete gate on a new build or GPU.
