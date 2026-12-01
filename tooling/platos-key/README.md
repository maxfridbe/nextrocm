# Private Plato's Key donor kernel experiment

This optional build targets the tested Qwen3.5-0.8B Q8_0 donor. It does not
alter the ordinary Qwen35 runtime, install a variant, or create an automatic
device-match manifest. Do not place its output in a shared production silo
directory. If approved, use a dedicated Plato's Key silo directory with an
explicit variant selection; keep other Qwen models on their existing bindings.

`two_rows.hip` is the validated source unchanged. It includes the original
Qwen35 translation unit with only its matvec export renamed privately, then
provides a two-output-row Q8 implementation. Each row retains the original
256-thread accumulation partition and 128-to-1 shared-memory reduction tree.
Other weight types call the private original implementation. Linking hides
everything except `nq35_mv`; the existing shared runtime supplies the context,
allocator, streams and errors. No shared-runtime functions are defined publicly.

Run from an existing compiler environment:

```sh
python3 tooling/platos-key/build_variant.py --arch gfx803 --out /tmp/platos-gfx803-new --diagnostic-runtime
python3 tooling/platos-key/build_variant.py --arch gfx1035 --out /tmp/platos-gfx1035-new --diagnostic-runtime
c++ -I. -std=c++17 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror tooling/platos-key/operator.cpp -ldl -o /tmp/platos-operator
/tmp/platos-operator --cpu-only
```

The optional `--diagnostic-runtime` also builds a diagnostic runtime exposing
the original (`nq35_mv_original`), specialized (`nq35_mv_fast`) and candidate
(`nq35_mv`) controls plus the standard runtime ABI. The single-export variant
alone intentionally cannot satisfy that diagnostic ABI. Set `NS_PROFILE=gpu`
only for operator event measurements; execute through the existing bounded
GPU watchdog. Its optional arguments are `RUNTIME ROWS COLS Q8_FILE`; without
matrix arguments it covers 35 synthetic geometries and four input patterns.
Every output is compared bitwise across all three controls and against an
independent full-row decoded F64 error bound. Guards, repeats, 15 rejected calls,
recovery and F32 fallback are also checked. A 350ms context hold follows all
measurements solely for external memory sampling. Explicit frees are checked;
the diagnostic runtime exposes no allocator-counter assertion here.

Use the original compiler floating-point flags. The tested gfx803 build retains
the original F32 flush-to-zero mode; gfx1035 retains its original denormal mode.
These results do not establish universal IEEE equivalence across architectures.
Event intervals include possible host-submission gaps and are not model timings.

Before promotion, retain full donor-state and projection reference checks,
checkpoint/lifecycle coverage, actual selected-symbol library identities and
repeated end-to-end measurements. `NS_Q35_SCALAR=0` selects this candidate;
other scalar modes may bypass it. Compare the real default and specialized
controls rather than claiming gains solely against an artificially slow control.
Chunked prefill still uses the unchanged `nq35_mv_batch` path. The tiny 32-row
matrix was slightly slower in initial operator trials; no dispatch exception
was added after observing those results.
