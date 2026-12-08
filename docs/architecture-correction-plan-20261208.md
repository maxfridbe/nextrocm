# Architecture correction plan — 2026-12-08

Implementation and measured scope: [architecture corrections](architecture-corrections-20261208.md). The acceptance items below are the original plan; the implementation report distinguishes executed checks from limitations.

Status: source review and implementation plan only. No production code, model settings, services or deployments changed during this review.

## Compared revisions

- nextsycl `origin/main`: `ab87a683d19075417c3b0908aac59af53eb5d552`, fetched on December 8.
- Previous nextsycl architecture baseline: `17a52c3b0d6a55afb2dc19632e1265979823dd06`.
- nextrocm working/deployed-source branch: `port/mycroft-models-20261130`, `5de8f0f4c3d8bdabb4abd030f8ea843f63ccb4cc`.
- nextrocm `origin/main`: `e07c06638bd236cf6300ce7a8b76e64cce4e45c3`, also fetched. It is an ancestor of the branch; the ten branch commits have not been merged into main.

The earlier port already has `/internal_api`, route tables, generated clients, direct saved-file downloads, optional files and metadata-preserving refresh. Retain those foundations. The corrections below address incomplete behavior and newer upstream contracts, rather than replacing the ROCm implementation wholesale.

## 1. Finish the idle-worker boundary first

**Evidence:** nextsycl `113b1c73`; nextrocm `glue/serve/src/home/mod.rs`, `Home::open`.

Our previous change exempts only GET `internal_api/info`, `internal_api/progress` and `internal_api/gpu` from `ensure`. History, file links and other passive GETs still take the loading path. This is narrower than the upstream fix and leaves paths that can reload a model after idle unload. This is a source finding, not a newly observed live incident.

Change the classification to explicit work: opening the model page, submitting work, or upgrading a live connection may load it; passive requests observe existing workers and otherwise return a structured asleep/retryable response. Preserve the existing lease, pin, hold, maintenance and GPU-lock behavior. Serve saved files independently where possible; a file download must not require model residency.

**Acceptance:** real HTTP fixtures cover every polling/history/file endpoint, query strings, a wrong model sharing the kind, an idle exit between observation and forwarding, and an explicit next request that reloads exactly once. A page left open must not restart workers. Test saved downloads after unloading, including links rewritten by the UI.

## 2. Replace repeated base64 transport with the current blob contract

**Evidence:** nextsycl `41a5677d`, `cae6010e`, `e16fa296`, `8363efee`, `ab87a683`; upstream `docs/api/blob.md`, `home/blob.rs`, `media.rs`. Our `home/api.rs::uploads_in` currently reads uploaded files and converts them back to base64; `system.files.get` also returns base64 chunks.

Implement the final contract directly, not the intermediate REST design:

- `POST /rpc/blob.upload`: raw request bytes, authenticated, returns an ID in the usual result envelope and `X-Blob-Id`.
- `POST /rpc/blob.download`: JSON ID/offset/length request, streamed raw response; errors retain the RPC error envelope.
- `POST /rpc/blob.stat` and `POST /rpc/blob.delete`: ordinary typed RPC methods.
- No GET/PUT/DELETE routes under `/rpc`, no `/rpc/blob/<id>`, and no Range/query-string variation of this contract.
- Use upstream XXH3-128 content IDs and deduplication semantics. IDs are not authorization or cryptographic integrity evidence; retain SHA-256 for release/model verification.
- Resolve `blob:<id>`, legacy uploads and inline media once at the front door. Forward a controlled file reference to workers instead of another base64 copy. Add IDs to output items and support `response_format: "blob"`.
- Keep existing upload forms, URL/base64 result formats, `system.files.get`, and legacy download links during migration. Do not remove them until the generated clients and tested callers have moved.

Port `home/blob.rs` and `media.rs` with adaptations to nextrocm paths and supported model kinds. Wire authentication, job submission, output registration, file deletion, typed methods and schema together. Model3D transport support does not imply new engines; video-specific consumption stays unavailable until a native video consumer exists.

**File-reference boundary:** reject caller-supplied `nsfile:` recursively in decoded JSON, including escaped spellings and nested speaker/image objects. Workers may read only canonical paths inside explicitly supplied media roots. Test symlink escapes, traversal, missing files and wrong media families. Review deletion semantics explicitly: an output blob names the existing output file, and content deduplication means callers share an ID.

**Acceptance:** byte-exact upload/download/chunk/dedup tests; MIME/signature disagreement; missing/wrong authentication; malformed IDs and offsets; size limits; deletion/stale sidecars; multipart compatibility; legacy links after unload. Inspect the actual forwarded request/job body to prove large base64 payloads are absent. Measure host-memory behavior on both hosts before choosing any changed limits: upstream's 256 MiB upload ceiling is not proof of bounded decoded-memory use.

## 3. Make runtime and container settings describe ROCm correctly

**Evidence:** nextsycl `657ffb54`; nextrocm `cli/nextrocm/src/container.rs`, `native.rs`, and worker launch paths in `glue/serve/src/home/life.rs`.

The optional container fallback still contains inherited Intel environment forwarding, a default `ONEAPI_DEVICE_SELECTOR`, and an Intel setup script. Native execution is the default when `NS_CONTAINER_ENGINE` is absent, so this finding does not establish that the deployed services use the broken fallback. It does mean that copying the latest nextsycl mounting fix alone would leave a misleading backend contract.

Audit native, CLI-container and service-worker launch paths together. Define one ROCm-appropriate environment/path policy, preserving `NEXTROCM_LIB`, required silo selection and device configuration. Mount actual files referenced by forwarded settings, including supported comma lists and `path:scale` syntax. Preserve canonical paths and read-only access except for explicitly writable outputs. Supply media roots consistently to native workers and container workers before enabling file references in step 2. Keep the two concerns in separate reviewable commits, but release them together when the transport depends on them.

**Acceptance:** captured launch-argv tests for paths outside cwd, symlinks, settings lists, spaces, output permissions and existing silo overrides. A real container smoke test must resolve the deployed shared libraries, silos and reference files. Do not claim container coverage from CPU argument tests or native service tests alone.

## 4. Tighten the API's types without changing forwarding behavior

**Evidence:** nextsycl `80236b68`, `cc04cc7e`; `glue/serve/src/home/mod.rs` untyped-answer ratchet. nextrocm already uses route tables and generates static/live OpenAPI from them, but its chat front-door reply remains `Sent<Value>` and some relayed request types are incomplete.

Reuse typed request/response definitions between workers and the public front door, with the upstream `Given<T>` pattern where raw-body forwarding must remain compatible. Preserve streaming, multipart bytes, unknown extension fields, headers and query handling. Add an inventory of currently untyped answers that rejects additions and requires removal when a route becomes typed. Build that inventory from nextrocm's actual routes; do not copy upstream's historical count of 48.

Retain existing `Checked<T>` validation: its constructor already checks conformance, including at manual response-writing sites that then access `.0`. Its current policy differs by build: debug builds return an answer-shape error, while release builds log a mismatch and send the original answer (`vendor/rpcgen/src/route.rs`). Test and document that distinction; do not describe release behavior as strict rejection or change it accidentally during the type migration.

Regenerate the API documents and all affected clients from the final contract, retaining ROCm-only features and explicit unsupported-method behavior. Keep the existing stronger route-namespace guard. Do not expose an unsupported realtime or video model just because upstream documents one.

**Acceptance:** route/document/client agreement, no new untyped responses, typed successful responses, invalid-response failures where checks are intended, and real HTTP forwarding tests for both streaming and multipart forms. Retain all six deprecated file-link declarations until their consumers migrate.

## 5. Make audio settings and model lifecycle honest

**Evidence:** nextsycl `4812622a` (audio defaults), `b568cf4d` (archive state), `5da0b00d`/`07aca6c0` (local parts), `3407bde0` and `6fb671e1` (card metadata).

Our audio server currently reports and falls back to `engine.defaults()`. Add the explicit precedence request > validated registry/card defaults > engine defaults for steps and guidance, and show the effective values in info and the speech UI. Do not mistake duration defaults for enforced request limits. Check existing ROCm model semantics before adopting shared numeric limits.

Extend optional/refresh support with explicit archived state: archived files are not ordinary missing downloads, and `NS_AUTO_PULL` must not silently reacquire them. Preserve metadata, order, overrides and the existing registry backup behavior. Add locally placed file roles without cross-model accidental reuse. Only enable `local.make` recipes for commands actually implemented in ROCm, using argument arrays, temporary output and required size/hash validation; unsupported drafter recipes must fail explicitly.

Propagate summary/trained-resolution metadata where supported. These fields describe models; they must not silently relax memory admission or create new runtime capabilities.

**Acceptance:** effective defaults at load and request time, invalid settings rejected before inference, archive/unarchive with auto-pull enabled, refresh on a copied registry preserving all existing fields, interrupted local generation, wrong hash and unsupported recipes. No live registry rewrite is necessary to ship schema support.

## 6. Add bounded operational statistics after the contracts stabilize

**Evidence:** nextsycl `6fb671e1`, `home/stats.rs` and later model sorting/UI changes.

Port the bounded recorder and `system.stats` rather than accumulating more one-off production status formats: last 100 runs per model, bounded asynchronous writes, versioned metrics, and numeric/coarse-category allowlists. Never persist prompt text, media paths, voice names, tokens or request labels in this statistics store. Preserve existing job/history behavior.

Report actual per-kind metrics, loaded models and resource observations with their sampling limitations. A dropped/full recorder or database failure must not fail an inference request. This supplements, not replaces, independent numerical references and deployment receipts. The existing HIP allocator guards and memory reservation policy remain authoritative.

**Acceptance:** retention, recorder saturation, restart/version compatibility, disabled/missing database, privacy sentinel tests, and metrics from real supported image/audio/chat work without double-counting.

## Delivery order and release gates

1. Fix idle observation and add its HTTP regression tests.
2. Correct launch/media-root handling, then implement blob transport and update clients as one coherent release.
3. Strengthen types and schema/client checks alongside those additions.
4. Add audio/card/lifecycle corrections in separate small commits.
5. Add statistics and the corresponding UI after contracts are stable.

Use the existing branch as the review baseline, then compare main again before integration. Main was an ancestor at review time; merge/push is a separate execution step, not something this plan performs.

Before deployment: affected CPU suites, generated-output consistency, strict UI builds, compiled UI interaction tests, complete release/asset hashes and rollback files. The previous 243 tests and deployed binary remain historical evidence, not validation of this proposed work.

For Mycroft and WOPR, take fresh registry/voice/service/library inventories rather than assuming the old counts. Preserve existing shared and architecture-specific silos, Plato's Key configuration and WOPR's validated voice memory policy. Test one host at a time under the established exclusive GPU queue, observed cleanup and host/device memory bounds. Add bounded actual ESRGAN/Whisper/voice inference through the changed transport, compare outputs to the existing references, and test idle unload/reload and saved-file access. The prior namespace deployment checked loading and HTTP delivery but did not run inference; this release needs that additional evidence.

Final gates: installed CLI identity, served frontend hashes, required silo mappings during inference, unchanged registry/voice/library snapshots unless an explicit migration was intended, no leftover workers, healthy service and normal automatic GPU power mode. Roll back the coordinated CLI/UI change if those checks fail.

## Not part of this correction

No new Qwen4, DeepSeek, H3, Janus, Jeveration, voice-conversion or other model engines. No copying Intel kernels, memory figures or performance claims onto AMD. The compared upstream core/sys directories have no changes in this interval; an additional generic runtime rewrite is not justified by this review. The existing route-table architecture and proven ROCm silo/kernel work should be preserved.
