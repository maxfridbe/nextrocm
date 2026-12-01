# VibeVoice 1.5B: BF16 source weights and runtime INT8

These variants use the same BF16 GGUF checkpoint. `vibevoice-1.5b-int8` quantizes the language-model matrices to INT8 when loading; `vibevoice-1.5b` loads them as half precision. The existing `vibevoice-1.5b-q8` card uses a different GGUF file. File quantization and the loaded precision are separate settings.

Both variants use the existing VibeVoice engine: English and Chinese speech at 24 kHz, with voices cloned from recordings. For one voice, supply text and `ref_audio`; for a conversation, use `Speaker N:` lines with recordings in the matching order in `speakers`. There are no built-in voices or written voice-design controls.

```json
{
  "model": "vibevoice-1.5b-int8",
  "input": "Hello. This is a short voice test.",
  "ref_audio": "data:audio/wav;base64,<recording>",
  "seconds": 4,
  "steps": 10,
  "cfg": 1.3,
  "seed": 42,
  "response_format": "wav"
}
```

Use a clean recording of one speaker. Longer recordings increase work on every request. `seconds` bounds the requested take; `steps` controls diffusion work; `cfg` controls guidance. A seed helps reproduce a request with the same model, runtime, and settings.

On Mycroft, the INT8 variant passed two bounded native requests and a private HTTP request, with identical complete PCM output and a sampled GPU allocation peak of 4.39 GB. These checks used a short reference and a four-second generation limit. They do not establish fit for arbitrary reference lengths or the upstream 600-second default. The Mycroft deployment configuration uses a four-second default; that default is not a hard maximum.

The BF16 variant remains available in the catalog but was not admitted on Mycroft: the watchdog stopped loading when available host RAM fell below its 8 GiB reserve. It was not a device-cap rejection. Neither new variant is admitted on WOPR's 4 GiB GPU; even the measured INT8 workload exceeded that device capacity. See [audio availability](../../docs/audio-model-availability.md) for the validation scope and source pins.
