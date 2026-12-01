# Independent Plato-key reference checks

This package reproduces text-only donor hidden states and the ridge projection on CPU. It imports the pinned original Qwen reference equations, never the native implementation. The adjacent HF source is retained as equation provenance, with its copyright header and Apache license; it is not imported as a Transformers model. Model weights and the key payload are not included.

Install CPU-only PyTorch, NumPy and `gguf-connector`. The executed environment used Torch 2.9.1+cpu, NumPy 2.3.5 and gguf-connector 3.7.8. Supply the exact Q8 or BF16 GGUF and ridge key identified in `provenance.json`. Asset hashes are checked before calculation. No downloads happen in the reference tools.

```sh
python cpu_reference.py --model MODEL.gguf --key KEY.safetensors --out NEW_CPU_DIR
```

Default cases use lengths 1, 8, 17 and 33 with token IDs `1 + (i * 7919) % 100000`, in both FP32 and FP16-KV modes. `--cases` accepts a JSON list of objects containing `input_ids`, or a tokenizer fixture with a `raw` array. `--mode fp16kv` runs only the native comparison mode. `--source` can select another location for the same hash-pinned original oracle; it cannot substitute different equations.

The wrapper exposes contiguous QKV/Z and beta/alpha row views without changing the original forward arithmetic. It excludes the one MTP block and evaluates all 24 text-decoder layers. The saved projection uses unfused F64 centering and multiplication, rounded to F32. Output array paths are relative to the CPU report, so captures can be moved intact.

After producing a native capture with the reviewed `encode` example and validating its external watchdog/runtime/model identity:

```sh
python compare_native.py NATIVE_CAPTURE --cpu-report NEW_CPU_DIR/report.json \
  --cpu-report-sha256 EXPECTED_REPORT_SHA256 --key KEY.safetensors --out NEW_COMPARISON.json
```

The expected CPU report hash must come from a separately verified reference receipt. The comparator checks exact token IDs, every embedding and layer output, final normalized rows, file coverage, shapes, finite values and input stability. Donor tolerance remains `0.05 + 0.01 * abs(reference)` per element. Projection is independently checked against an unfused F64 calculation using the **actual native normalized rows**, with a prospective bound for reduction, bias addition/folding, F64 arithmetic and gfx803 subnormal flushing. The reviewed key has scale exactly one. Missing or extra capture files fail. This comparator does not replace external device-memory, allocation cleanup or loaded-library identity checks.

BF16-GGUF runs use F32 equations over BF16 weights: they measure Q8 weight-quantization impact, not actual BF16 activation execution, text quality or downstream H3 conditioning quality. Report per-token errors as well as aggregate errors: a large first projected row can dominate aggregate norms. No new quantization-quality threshold is asserted.

```sh
python -m unittest test_fused_weight_views test_compare_native test_portable_authority
```

`provenance.json` records equation and converter revisions, hashes and the frozen executed comparator's hash. Converter sources document compatible fused-row layout; their revision is not proof of the exact converter executable used by the model publisher.

`validation.json` contains the completed fixed-token numerical checks on both GPUs, separate headless lifecycle checks and report-only real-prompt quantization diagnostics. Diagnostic capture timings include taps/readbacks and are not end-to-end generation benchmarks.
