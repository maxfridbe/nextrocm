# Architecture corrections, 2026-12-08

This update follows nextsycl `ab87a683d19075417c3b0908aac59af53eb5d552`, after the earlier structural import at `17a52c3b`. It changes transport, lifecycle, catalog handling and presentation; it does not change model kernels or numerical algorithms.

## Worker lifecycle and media

Only a worker page, an upgrade, or a POST can start an unloaded worker. Passive requests for information, progress, files and assets return retryable HTTP 503 with `asleep: true`. Polling a stale page no longer brings its model back into memory.

Authenticated `POST /rpc/blob.upload` accepts raw media bytes and returns a content ID and `blob:` reference. `POST /rpc/blob.download` accepts `{id, offset?, length?}` and streams bytes. JSON RPC `blob.stat` and `blob.delete` manage those IDs. Generated image/audio/3D file results retain their existing URL and gain an ID; `response_format: "blob"` requests this saved-file transport. Existing base64 callers and deprecated saved-file links remain supported.

The front door resolves uploaded media to internal `nsfile:` references. Public clients cannot supply these references. Workers read only canonical files within configured media roots; traversal and symlink escapes are rejected. Native launches receive the shared roots, and container launches mount them read-only. ROCm launches use `/dev/kfd`, `/dev/dri` and AMD/ROCm environment settings instead of Intel selectors or setvars. Container argument tests do not establish a separate container inference result.

Blob publication and deletion are serialized within the service. Content IDs are deduplication identifiers, not authorization credentials. The existing service authentication remains required.

## Catalog and audio

Audio steps and guidance use explicit request values, then validated card/registry defaults, then engine defaults. The info response and advanced speech controls expose those defaults and bounds. Duration defaults are not newly enforced duration limits.

`models archive` records where an operator moved model files; it does not move or delete them. Archived catalog entries are labeled and automatic pulling refuses them. Explicit pulling remains an operator action. `models unarchive` removes the record. Local file roles support existing placed files and explicit argument-array generation recipes, with temporary outputs and required size/SHA-256 verification for generated files. Unsupported commands fail through the CLI; no new model engine or drafter is supplied by this port.

Card summaries, release metadata and trained resolutions are propagated to the catalog UI. Refresh preserves manually overridden fields and the existing registry metadata behavior. This release does not refresh either machine's live registry.

## Contracts and statistics

Chat completion metadata now has shared schema types. A route test ratchets the remaining untyped responses: only the existing internal chat and dynamic OpenAPI handlers are allowed. This is schema coverage, not a new validator for every streamed response.

`system.stats {model, limit?}` reads a bounded SQLite run recorder. It keeps the latest 100 runs per model and a bounded resource-sample ring. Writes use a bounded background channel. Metric extraction uses numeric and coarse-category allowlists, excluding prompt text, media paths, voices, seeds and request labels. Recorder failure must not fail inference. The home UI exposes run charts and observed speed summaries. No new video backend is introduced.

## Verification

The affected CPU suites passed: 221 service tests (one existing ignored test), 21 model tests, 23 CLI tests and five API architecture tests. All four strict web builds and compiled interaction/link checks passed. These cover authenticated blob roundtrips and chunking, media containment, passive worker polling, proxy contracts, typed-route ratcheting, statistics privacy/retention and existing catalog preservation.

Hardware deployment results are recorded separately after installed-binary checks. Live validation compares blob and base64 inference on each host, checks saved files and statistics, exercises passive polling after unload, and verifies the served frontend bytes. Memory figures are sampled observations, not continuous bounds. Existing native memory admission remains in force.

## Installed results

Both Mycroft and WOPR run CLI SHA-256 `1912ad3c775fe904e8b6b8667181410e78a9b2ebd41b4bbe26750514866d5bb3`. The [deployment receipt](../reference/structural/deployment-20261208.json) binds the actual checks and retained evidence.

- All 321 served frontend files matched the release; Home, image and audio HTML/CSS matched too.
- A 32×32 image upscaled to 128×128 with identical decoded PNG data through base64 and blob inputs on each host. Whisper returned identical text through both paths. This proves transport parity, not transcription accuracy.
- Both inference runs appeared in each model's bounded statistics. Passive polls after unload returned asleep responses without starting a worker.
- Named-voice synthesis produced complete, non-silent 2.4-second mono PCM16 WAVs at 48 kHz on both hosts. Live worker maps confirmed the existing Vox silos. The effective steps/guidance matched registry defaults. This is an integrity smoke test, not a voice-similarity evaluation.
- The highest sampled service-plus-worker DRM use during voice checks was 3,463,278,592 bytes on Mycroft and 3,475,791,872 bytes on WOPR. Host reserve and device limits passed every recorded sample.
- Entire registry bytes remained unchanged (34 entries on Mycroft, five on WOPR), as did the 24 standard runtime files and three dedicated Plato's Key files. Both finished healthy, with 16 ready voices, unloaded workers and automatic GPU power mode.

Two initial Mycroft checker failures were test-client issues: a raw PNG incorrectly labeled as JSON, and an assertion expecting an HTTP error instead of the existing JSON-RPC error envelope. Both failures and cleanup receipts were retained; corrected checks passed without changing the installed release.
