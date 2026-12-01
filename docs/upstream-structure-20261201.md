# December 2026 structural update

This port follows nextsycl `17a52c3b0d6a55afb2dc19632e1265979823dd06`, particularly the API boundary changes (`30dc55f`, `fcc7abd`, `ba54073`) and optional model-file refresh (`a8fbb82`, `b7bdab9`, `347eab1`). It preserves nextrocm's native engines, memory admission, GPU reservations, generated route tables and existing testing UI controls.

## HTTP boundary

Public clients use authenticated `POST /rpc/<kind>.<method>`, the supported OpenAI routes, and `/openapi.yml`. Health checks, certificates, pages and static assets retain their paths. Worker control routes and page APIs now live under `/internal_api/`; rebuild the web frontends and CLI together and refresh open pages after upgrading. Chat server control routes remain restricted to the Unix socket.

Saved image and audio downloads are read by the front door without loading a worker. `system.files.get` provides bounded base64 chunks and a whole-file SHA-256 on the first chunk. Existing public result-file links remain available as deprecated compatibility routes. The [API standard](api-standard.md) lists the exact classification and removal conditions.

The switcher forwards only its supported public routes, with explicit health forwarding. Old configured studio URLs ending in `/rpc/llm.mode` are translated to `/internal_api/studio/llm.mode`.

## Optional files and registry refresh

Model cards can declare `optional_files`. Ordinary pulls do not download those extras; `models pull <id> --optional --verify` opts into downloading and verifying them. An optional file already present at its card path can be discovered by its declared size; that discovery is not cryptographic verification.

`models refresh <id> --dry-run` previews card changes. Refresh records card provenance, preserves user overrides and unknown registry metadata, and backs up the registry before writing. `--keep FIELD` retains a field and `--reset FIELD` explicitly accepts the card value. Legacy entries or entries from another cards directory require deliberate `--adopt`; inspect the dry run first. Optional paths that disappeared are repointed to an existing matching card path or removed from the entry. Refresh does not download missing weights.

These commands assume serialized registry writers; the backup is not a cross-process compare-and-swap. Deploying this code does not refresh or replace existing model entries.

## Validation

The affected CPU suites pass: 200 service tests (one existing ignored test), 16 model-registry tests, 22 CLI tests and five API-standard tests. The service checks include public-to-worker request rewriting, query/header/body preservation, removed-route rejection, passive polling without reload, saved downloads without a worker, bounded file chunks and the six deprecated file-link declarations. All four frontends build in strict mode; compiled home, image, transcription and file-link tests pass.

The release embeds the tested frontend files. Native engine and GPU library sources are unchanged by this port; the CPU and route checks are not new model-quality or performance measurements.

The release was deployed on Mycroft and WOPR. Live checks on each machine matched all 320 served frontend files against the build, compared saved image/audio downloads through both chunked RPC and legacy links, and loaded the existing ESRGAN and Whisper workers to check their pages, internal routes, old-route rejection and unloading. The voice-library snapshots were unchanged, with 16 ready voices on each host. The complete registries remained unchanged at 34 and five entries respectively, along with the existing GPU libraries and dedicated Plato's Key silos.

These checks exercised HTTP delivery and model loading, not inference or browser rendering. The deployed executable's SHA-256 is `9ba1334232ee664d4b35eed31f97fdef5daeb76244466e217be39ef033bbf936`.

The [deployment record](../reference/structural/deployment.json) binds both hosts' checks and retained evidence hashes. Final checks found both services healthy, all model workers unloaded and GPU activity at zero in automatic power mode.

## Scope

The video server scaffold follows the internal route namespace, but nextrocm does not currently expose the upstream native video start/mount-management command. The newest stale-container-mount repair therefore has no matching deployed command to port. New H3 donor consumers, Janus, Jeveration and Unlimited-SVG engines are separate model ports. This update does not claim to enable them or alter the validated Plato's Key projection and silo selection.
