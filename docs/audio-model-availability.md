# Additional audio models: availability and validation

The candidate cards come from nextcuda commit `7475e214f73e72c2183ddc735e89628e3af14558`. The review also inspected nextsycl commit `bbcd3b3f0389b54c5c7649ee8e6c99de63e7373a`. Mycroft now has the two passing audio candidates and Depth Anything V2 Small deployed; WOPR received Depth only. All 31 original Mycroft registry objects and all four original WOPR objects, their order, and registry metadata were preserved (34 and five entries respectively). The table records bounded validation on 2026-11-30; it does not certify every request or reference length.

| Model | Existing engine | Mycroft validation | WOPR admission |
|---|---|---|---|
| `vibevoice-1.5b-int8` | VibeVoice | Deployed; native, private HTTP and frontdoor PCM parity passed; isolated sampled peak 4.385 GB | Not admitted: measured allocation exceeds 4 GiB |
| `voxcpm2` (half precision) | VoxCPM2 | Deployed; native, private HTTP and frontdoor PCM parity passed; isolated sampled peak 4.911 GB | Not admitted: measured allocation exceeds 4 GiB |
| `vibevoice-1.5b` | VibeVoice | Host-memory reserve rejection during loading; no completed audio | Not admitted; no WOPR fit test |

Catalog availability does not enable a model in a live registry. BF16 VibeVoice is catalog-only. Existing VoxCPM2 cards and the existing WOPR INT8 model remain unchanged by these additions.

## What was tested

Each successful candidate generated twice in separate native processes with seed 42, ten diffusion steps, a four-second output limit, and the same short reference recording. Full PCM bytes matched between repeats. A private server then handled the same request through `/v1/audio/speech`; its saved WAV download matched the native PCM exactly. Both private servers exited through their normal idle timeout, with empty owned process groups and no cleanup signal required.

VibeVoice INT8 produced 3.067 seconds of audio in approximately 8.9–9.0 seconds of synthesis; its private HTTP request took 8.869 seconds. VoxCPM2 half produced 2.56 seconds in approximately 19.9 seconds of synthesis; its private request took 19.786 seconds. These are short-workload observations, not general throughput estimates. Native synthesis times exclude model loading; watchdog wall time also includes input hashing and is not an inference metric.

The watchdog required sampled GPU VRAM plus GTT allocation below 8,000,000,000 bytes and at least 8 GiB of available host RAM. Mycroft is an APU, so these budgets overlap physically and both gates matter. The BF16 attempt reached 5,470,572,544 sampled GPU bytes before host availability fell to 8,566,575,104 bytes, below the 8,589,934,592-byte reserve. It was terminated and drained; no WAV was produced. The memory threshold was not relaxed.

After deployment, authenticated frontdoor requests, proxied model pages, worker information and saved downloads passed for both audio models. Full PCM still matched the native results. The frontdoor requests took 7.628 seconds for VibeVoice INT8 and 20.084 seconds for VoxCPM2 half. Across 1,110 samples, the conservative sum of service and worker GPU allocations peaked at 5,058,965,504 bytes; minimum available host RAM was 8,976,162,816 bytes. Both models were unloaded, followed by a 30-second idle observation. The last memory sample contained the service alone. Page reachability was checked; these checks do not claim browser interaction.

As a separate cross-check, the existing Whisper tiny.en recognizer transcribed both generated WAVs as “Hello, this is a short voice test.” The words match the requested sentence; punctuation differs. Both bounded recognition jobs exited normally within the memory limits. This is a report-only ASR observation, not a listening test or an accuracy certification.

These are fit, execution, repeatability, transport, and cleanup checks. They are not independent numerical-accuracy or listening tests. Existing CPU VoxCPM2 references are available, but the historical INT8 acceptance policy is not a full-precision acceptance threshold. The original CLI checker prints error metrics without enforcing a cutoff. No new numerical PASS is inferred from its exit status, and no allocator-drop claim is inferred from process exit.

For initial local use, the deployed configuration for the two successful candidates uses a four-second default and explicit precision settings (`NS_VV_INT8=1` or `NS_VCP_INT8=0`). A default is not a request maximum. Longer requests, longer references, and additional service overhead still require admission and measurement.

## Reproducible assets and runtime

The two new VibeVoice cards resolve all three asset roles, retaining upstream URLs, byte sizes, and SHA-256 values. Their BF16 GGUF is 5,419,511,520 bytes with SHA-256 `c2b843e0a392050c64d9835b61541d7a02dedd82b630678fcbac5f56a89ae537`. Config and tokenizer pins are in the cards. Runtime INT8 uses this BF16 file, not the existing Q8_0 GGUF.

Full-precision VoxCPM2 reuses the same four assets as the existing INT8 card. Its model SHA-256 is `f7f964cfa9da23653baec6e6f7750719977ad944ed9f95fe52fe3a620506891d`; its AudioVAE SHA-256 is `94b5d51e107e0507d4acc976cfdadb64edd6fd06d1f751dadbf2fd1594274bf1`.

The tested CLI SHA-256 was `1db36f5ef987623e608f6a4f0411c74f14cff5a8e220d2283ab7ff62acd030a0`. The gfx1035 full-audio library SHA-256 was `f8bd4933f1d9769d91c1e89fa275f1e1ae9a8a022f7dcb55b79b6b42cf0942db`. Required architecture silos were enabled, variants disabled, and the full supplied library closure was pinned before and after each job. This describes the tested candidate, not an assertion that every future release has identical bytes.

The deployed frontdoor and observed audio workers used CLI SHA-256 `a62e32576e86e559f721ca68c00e89b8ded0f18a4cb9fe0a3024fc7214a0d212`. Their mapped VibeVoice and VoxCPM2 silos matched the pinned gfx1035 libraries. The earlier `1db36f5e…` CLI identity above remains the native/private-test provenance; it is not the final deployment identity.
