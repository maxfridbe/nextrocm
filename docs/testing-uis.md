# Using and testing the image and audio UIs

The image page selects its controls from the loaded model's capabilities: image generation, upscaling, background removal or SVG conversion. A model must be installed and configured before starting its server; building the page does not download weights.

## Speech with saved voices

Open an installed speech model's audio page, choose a saved voice, enter the text to speak and choose a maximum duration. Generate the speech, then use the result's audio player or download its WAV. Saved outputs also appear in speech history. The voice must already exist in that server's saved-voice library; selecting it uses its reference recording.

The live-action check exercises the same compiled generation action:

```sh
node --experimental-default-type=module wfe/test/audio-speech-live.mjs \
  --base http://127.0.0.1:8000/open/voxcpm2-int8/ \
  --voice SAVED_VOICE_NAME --text 'Hello.' --seconds 12 \
  --out /absolute/path/new-speech-check
```

The output directory must not exist. The check verifies the selected voice, submitted text/model/seed, saved-history entry, downloaded WAV structure, PCM duration and non-silent samples, and records the complete WAV hash. It is a Node application-action check, not a browser rendering test, subjective audio assessment or proof of voice similarity. Comparison with retained native PCM is a separate check.

The revised encoder's v3 UI runs passed for a short saved reference and a long saved reference: both produced 4.96 seconds of mono 48 kHz PCM16 audio, with generation times of 47.70 and 83.92 seconds respectively on the tested RX 550. These are individual fixed-prompt measurements, not general throughput. The earlier long-reference run failed memory admission; it remains retained as a failure, and no admission guard was relaxed. A third saved-voice run also passed, producing 3.36 seconds of audio in 35.57 seconds. All three checks exercised generation, saved history and WAV download. Independent ASR recovered the short-reference and third-run words, ignoring case; the long-reference output was transcribed with “I’m” and “W-L-P-R” instead of the requested “I am” and “WOPR”. This is not an exact-transcript pass for all three or a voice-similarity assessment. The final service receipts show all 16 saved voices ready, test workers unloaded and the service active/enabled. Sampled summed process DRM allocations peaked at 3,669,254,144 bytes; this is a sampled bound, not a continuous or allocator measurement. Independent comparisons found all 476,160 PCM bytes identical to the retained pre-change native baseline for each of the short- and long-reference runs. The third run passed WAV structure, duration and non-silence checks; no baseline PCM-parity claim is made for it.

## Canonical route migration

The pages now call worker controls through `internal_api/` relative to their page. For example, a standalone audio page uses `/internal_api/info` and `/internal_api/v1/audio/transcriptions`; through the front door these become `/open/MODEL_ID/internal_api/...`. Public front-door OpenAI routes such as `/v1/audio/transcriptions` and `/v1/images/generations`, and public `/rpc/...` methods, retain their documented paths. See the [API standard](api-standard.md) for the complete boundary.

Update the front door, workers and embedded pages together. Regenerate the typed clients from the backend declarations, build all four pages, then rebuild the executable:

```sh
cargo run -p nextrocm -- gen-api
bash wfe/build.sh
cargo build --release -p nextrocm
node --experimental-default-type=module wfe/test/internal-links.mjs
node --experimental-default-type=module wfe/test/home-controls.mjs
node --experimental-default-type=module wfe/test/image-transforms.mjs
node --experimental-default-type=module wfe/test/audio-transcription.mjs
```

Reload open browser pages after restarting the updated services; an old page still calls the removed worker `/api/...` and `/v1/...` aliases. For development with pages served from disk, retain the `NS_WFE_FROM_DISK=1` setting described below. The UI remaps saved-result links to `internal_api/files/` and saved-voice previews to `internal_api/voices/`, including links returned with an `/open/<id>/` prefix. Inline results keep their data URLs.

The existing image and transcription live harness commands below work with either a standalone worker base URL or `http://127.0.0.1:8000/open/MODEL_ID/`. They assert the canonical worker request path while exercising the same upload, result and download actions. Run them only against the intended loaded model with a new output directory. No new model download is required when reusing the retained fixtures and installed models. The hardware results elsewhere on this page record their original validation runs; they do not constitute a live retest of this route migration.

## Build and open

From the repository root, build the frontends **before** rebuilding the CLI so the executable embeds the new pages:

```sh
bash wfe/build.sh
cargo build --release -p nextrocm
NS_DIST="$PWD/dist" ./target/release/nextrocm image serve real-esrgan \
  --here --wfe --host 127.0.0.1 --port 8086 --out "$PWD/image-results"
```

This example assumes an installed `real-esrgan` registry entry and a compatible native runtime. Follow the [runtime architecture instructions](../tooling/ARCHITECTURE-MIGRATION.md) for the GPU libraries. Open `http://127.0.0.1:8086/`. Replace the model ID to use another installed image model. The `--here` option runs in the current environment, where ROCm and the runtime must be available.

For frontend development without rebuilding the executable, build the pages and set `NS_WFE_FROM_DISK=1` as well as `NS_DIST="$PWD/dist"` on the server command. Otherwise the embedded pages take precedence over files on disk. Refresh the browser after rebuilding.

## Picture workflows

**Upscale:** choose or drop one PNG, JPEG or WebP. The page displays its name and dimensions. Select an advertised variant and scale; denoising appears only for variants that support it. Leave fields at “model default” to retain server defaults. Tile size is measured in input pixels; smaller tiles reduce working memory. Select **Upscale**, then inspect the result and use **save** to download it. Choosing another source replaces the previous one. Controls are disabled while an operation is running.

**Remove background:** load a background-removal model, upload a picture and select **Remove background**. Optionally request a separate mask or mask post-processing. The result and optional mask have separate previews and download links.

**Write SVG:** load a vectorization model and upload a picture. Optional beam count and maximum sequence length retain model defaults when blank. Select **Write SVG** and download the SVG from the result. An output that stops before completion is labelled unfinished. SVG previews use an image element, not injected SVG markup. UI support does not imply that every model setting produces useful SVG output.

When the server saves image outputs, they appear in history and can be downloaded again. Inline-only outputs can be downloaded from the current result. SVG history currently contains metadata only: it does not retain the SVG for later download. Generation models continue to use their existing prompt and generation controls.

## Repeatable checks

The following checks need no model or GPU:

```sh
bash wfe/build.sh image
node --experimental-default-type=module wfe/test/image-transforms.mjs
```

They cover upload validation, variant/scale/noise/tile selection, request bodies, URL and inline results, failure and retry behavior, duplicate prevention, SVG handling, background removal with masks, empty-response rejection, history and the existing generation flow. They use mocked browser and network interfaces; they do not establish browser rendering or model accuracy.

Against a separately started, isolated Real-ESRGAN server, run the compiled application actions with a real PNG:

```sh
node --experimental-default-type=module wfe/test/image-upscale-live.mjs \
  --base http://127.0.0.1:8086/ --input /absolute/path/input.png \
  --out /absolute/path/new-ui-check-directory \
  --variant realesrgan-x4plus --scale 4 --tile 200
```

The output directory must not exist. This check uploads real bytes through the UI action, calls the live API, downloads the output, checks its dimensions and saved-history entry, and writes `report.json` and `output.png`. It uses Node upload adapters, so it is not a browser rendering test. Compare `output.png` against an independently produced reference to establish numerical accuracy separately.

At this revision the interaction checks pass. The new runtime's strict-silo native RGB upscale check also passed two runs against its reference (61.64 dB PSNR, maximum channel difference 1, no retained tracked allocations). The live compiled-UI action checks also passed for RGB (17×13 → 68×52, tile 200) and RGBA (35×9 → 140×36, tile 32): both uploaded actual PNG bytes, obtained a saved result, downloaded it and found it in history. Comparison with the original CPU reference found maximum channel difference 1 in both outputs, with the RGBA alpha channel exactly equal. The isolated server exited successfully and its process group drained; sampled DRM allocations peaked at 218,464,256 bytes. A separate served-page smoke check parsed all 27 modules and constructed 160 virtual DOM nodes across three panels. These are Node application-action and page smoke tests, not an interactive browser rendering test. Background-removal and SVG controls have mocked interaction coverage here, not new live-model validation. These results do not claim a production deployment or validate every image model on every GPU.

## Audio transcription

With an installed recognition model, open its audio server with `--wfe`, using the same frontend build and embedding order described above. For example, substitute your installed model ID in:

```sh
NS_DIST="$PWD/dist" ./target/release/nextrocm audio serve MODEL_ID \
  --here --wfe --host 127.0.0.1 --port 8087
```

Open `http://127.0.0.1:8087/`. A recogniser displays **Transcribe**, while music and text-to-speech models retain their existing controls. Choose or drop a WAV, MP3, FLAC, Ogg or M4A recording up to 64 MiB. The server decodes it; browser playback support may vary by format. Choose an advertised language or leave automatic detection selected. Word timestamps and English translation appear only when supported. An optional initial prompt supplies names, spelling or context.

Select **Transcribe** to see the text, detected language, duration and available timed segments or words. **Cancel** requests cancellation through the existing server API. Download `transcript.txt` or `transcript.json` to keep the result; transcripts are not saved in song history. Empty recognised text is shown as “No speech detected.”

CPU-only checks:

```sh
bash wfe/build.sh audio
node --experimental-default-type=module wfe/test/audio-transcription.mjs
```

These check capability routing, preservation of capabilities during busy info polling, upload limits and read errors, exact request fields, transcript downloads, timestamps, errors/retries/cancellation, duplicate prevention and the existing music/TTS branches.

For an isolated live server and an independently retained expected transcript:

```sh
node --experimental-default-type=module wfe/test/audio-transcription-live.mjs \
  --base http://127.0.0.1:8087/ --input /absolute/path/recording.wav \
  --expected /absolute/path/expected.txt --out /absolute/path/new-audio-check
```

The harness uploads the real WAV through the compiled UI action and checks the returned transcript against the expected file, ignoring only surrounding whitespace. It also checks text/JSON download content and input identities. It uses a Node FileReader adapter, not browser automation. The audio interaction checks and two live UI-action runs passed with `whisper-ggml-tiny.en` on the retained 11-second JFK recording. Both returned the exact expected transcript (apart from permitted surrounding whitespace), two timed segments and matching text/JSON downloads. Reported recognition times were 0.231 and 0.223 seconds; these are this short fixture’s request times, not a general throughput benchmark. Both isolated server runs exited successfully with their process groups drained and sampled DRM allocations peaking at 363,450,368 bytes. The final check found the GPU idle, no KFD compute processes and automatic power management restored. This validates the compiled UI-to-native recognition workflow for that fixture; it does not establish general ASR accuracy, browser rendering or production deployment.

## Deployed on Mycroft

The updated interfaces are deployed at <http://mycroft:8000/>. Use
[ESRGAN](http://mycroft:8000/open/real-esrgan/) or
[Whisper transcription](http://mycroft:8000/open/whisper-ggml-tiny.en/).
Both were tested through that deployed front door on the 680M. The
[deployment record](deployments/mycroft-2026-11-23.md) includes results and rollback
instructions; test workers were unloaded afterward so normal model loading
remains available.

## Depth estimation uses the CLI

Depth Anything V2 Small is installed and its registered CLI path has been tested on Mycroft and WOPR. It has no depth web panel. Use the [Depth CLI guide](depth-port.md) for `image depth`, required silo settings, PNG/F32 outputs and the measured validation results. An enabled Depth model card does not imply an image-UI workflow.
