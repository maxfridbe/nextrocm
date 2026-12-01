# HTTP API standard

The public interface is `POST /rpc/<kind>.<method>`, the OpenAI-compatible routes
actually served, and `GET /openapi.yml`. `/health` and `/cert.pem` remain available.
Browser pages and their static assets are separate from API routes. Other HTTP
interfaces use `/internal_api/`.

This ports the classification from nextsycl commits `30dc55f90d4be8669f7049849c4de889920876e1`,
`fcc7abd258d3219e2209b37ddcdb39452415e700` and
`ba54073ef0ffbe2aa3b9db6cac89cea9cba02db9`. The inventory below describes ROCm's
servers; it does not add upstream model capabilities or new authentication rules.

## Public routes

| Interface | Routes | Servers |
|---|---|---|
| RPC | `POST /rpc/<kind>.<method>` | Front door |
| Model list | `GET /v1/models` | Front door, standalone chat, switcher |
| Chat | `POST /v1/chat/completions` | Front door, standalone chat, switcher |
| Image generation and editing | `POST /v1/images/generations`, `POST /v1/images/edits` | Front door, switcher |
| Audio | `POST /v1/audio/speech`, `POST /v1/audio/transcriptions` | Front door |
| Realtime | `GET /v1/realtime` WebSocket | Reserved standard path; not currently served by this front door |
| API document | `GET /openapi.yml` | Front door |
| Health and certificate | `GET /health`, `GET /cert.pem` | Where implemented |

RPC uses dotted method names and a JSON body for parameters, including identifiers.
It requires the front-door bearer token. Responses use `{ok: true, result: ...}` or
`{ok: false, error: {code, message, retryable, status, method, field}}`; RPC errors
also return HTTP 200. OpenAI-compatible routes retain their own protocol semantics.
`/v1/completions` is not served and is not allow-listed.

Pages are `/`, `/index.html`, `/roll`, and the front door's `/open/<id>/...`.
Static assets use `/ui/` and `/static/`. A proxied page's backend requests use
`/open/<id>/internal_api/...`.

## Internal interfaces

| Server | Internal interface |
|---|---|
| Front door | `/internal_api/state`, `/internal_api/config`, `/internal_api/spec`, `/internal_api/action`, chat-held and video-blocked checks |
| Image | `/internal_api/gpu`, `info`, `progress`, `history`, `cancel`; `/internal_api/v1/models`, `/internal_api/v1/images/generations`, `/internal_api/v1/images/edits`; OCR and transform handlers under `/internal_api/` |
| Audio | Page controls and voice management under `/internal_api/`; OpenAI-shaped handlers under `/internal_api/v1/`; `/internal_api/files/{name}` and `/internal_api/voices/{name}` |
| 3D | Page controls under `/internal_api/`; `/internal_api/model3d/generate`, `/internal_api/model3d/rig`; `/internal_api/files/{name}` |
| Standalone chat | `/internal_api/status`, `/internal_api/server/...`, `/internal_api/chat`; documented public model/chat routes remain |
| Switcher | `/internal_api/idle`, `/internal_api/keep`; only the public model/chat/image paths above are forwarded |
| Video studio | `/internal_api/studio/<method>`, page controls under `/internal_api/`, `/internal_api/engine/...`, `/internal_api/out/`, `/internal_api/thumb/` |
| Video daemon | `/internal_api/engine/...` on its Unix socket |

Internal routes may use GET, POST, path parameters and query strings. Renaming a
route does not make it private by itself: listener binding, socket restrictions,
authentication and access controls remain the responsibility of the server.
The studio's media endpoints retain Range and streaming behavior.

The front door, workers, CLI, pages and generated clients must be deployed together.
The `/api/...` aliases, nonstandard public generation endpoints and alternative
OpenAPI document URLs are removed rather than silently retained.

## File retrieval and temporary aliases

`POST /rpc/system.files.get` takes:

```json
{"kind":"image","name":"answer.png","offset":0,"length":16777216}
```

Implemented local kinds are `image`, `audio`, `model3d` and `voice`. The `video`
kind is reserved and currently returns 409: this port does not provide an active
native video consumer. Offset defaults to zero;
length defaults to, and is bounded by, 16 MiB. The result carries `kind`, `name`,
`size`, `content_type`, `offset`, `length`, `data_base64`, `done` and `sha256`.
The first chunk includes the whole-file hash; later chunks report null. Video
still/live-part retrieval from upstream is not implemented here. Read subsequent chunks from returned
`offset + length` until `done`. Decode base64 and verify the whole-file hash when
provided. Names must be plain filenames, not filesystem paths.

These six GET prefixes remain deprecated compatibility links on the front door:

- `/v1/images/files/`
- `/v1/audio/files/`
- `/v1/video/files/`
- `/v1/video/thumbs/`
- `/v1/model3d/files/`
- `/v1/audio/voices/`

Their OpenAPI entries are deprecated. Workers serve their corresponding internal
file endpoints; this exception does not permit arbitrary `/v1/...` aliases.

**Removal step R1:** after the external platform owner confirms that clients use
`system.files.get`, and front-door logs show no calls to these six prefixes for
14 days, remove their handlers, document entries and test allow-list together.
Update returned links and consumers to `{kind, name}`. This document does not
assert that the removal prerequisites have been met.

## Enforcement and reproduction

`cli/nextrocm/tests/api_standard.rs` checks the eight actual `#[route]` tables,
including multiline declarations and aliases, plus manual dispatch in the nine
listed server files. It rejects new unlisted listeners and route-table files,
missing declared files, wrong public verbs in macro routes, and public worker
OpenAI-shaped routes. Comments, string contents and explicitly gated test modules
are not interpreted as server code; the one external fixture module exclusion
requires its `#[cfg(test)]` declaration to remain present.

Run `cargo test -p nextrocm --test api_standard`. The test performs source reads
only: it does not open a listener, load a model or initialize HIP. Scanner fixtures
cover multiline macros, aliases, manual dispatch, raw strings, ignored client
calls, comments, test modules and listener inventory.

This bounded source recognizer is not a Rust compiler or a proof of authentication,
HTTP behavior, dynamic route construction or client compatibility. New dispatch
syntax requires a scanner fixture and coverage review. The exact `/v1/` prefix
in `home/mod.rs` delegates to the independently scanned front-door leaf table;
it does not allow arbitrary `/v1/` leaf handlers.

The authoritative typed declarations also generate `docs/api/*.openapi.yml` and
page clients through `cargo run -p nextrocm -- gen-api`. Keep the existing generated
client/document parity tests and HTTP behavior tests alongside this source guard.
