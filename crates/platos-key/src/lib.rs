//! Native, text-only Qwen3.5-0.8B ridge-key projection for H3 conditioning.
//! This is not an H3 consumer, a vision encoder, or a LoRA implementation.
//! Folding follows nextcuda 7475e214 crates/h3/src/standin.rs; metadata/token
//! semantics were checked against official ComfyUI-H3-Text-Encoders f7798051.
mod encoder;
pub use encoder::{encode_text, Encoded};
mod gpu;
pub use gpu::Projector;
use nextrocm_gguf::{safetensors::SafeTensors, Error, Result};
use std::{io::Read, path::Path};

pub const DONOR_WIDTH: usize = 1024;
pub const TARGET_WIDTH: usize = 5120;
pub const MAX_TOKENS: usize = 512;

/// Sink replacement is explicit; no hidden dependency or automatic injection.
pub enum Sink<'a> {
    Disabled,
    /// Replace a weak first row using the caller's separately pinned native sink.
    NativeIfWeak(&'a [f32]),
}

/// Immutable folded map. Input rows are last, post-normalization donor states.
/// Plain donor tokenization, no chat template, at most 512 non-special tokens.
/// `align_mode=token_span` is calibration metadata: official inference only
/// resamples for `alignment=char_overlap_qwen` or `forced_qwen_seg` (unsupported).
pub struct RidgeKey {
    weights: Vec<f32>, // [target, donor]
    bias: Vec<f32>,
}

fn fail(message: impl Into<String>) -> Error {
    Error(message.into())
}

// The generic container reader adds the payload base to relative offsets. Reject
// malformed or overflowing offsets before reaching that parser.
fn validate_header_offsets(header: &[u8], payload_bytes: u64) -> Result<()> {
    let value: serde_json::Value =
        serde_json::from_slice(header).map_err(|e| fail(e.to_string()))?;
    let object = value
        .as_object()
        .ok_or_else(|| fail("key header must be an object"))?;
    for (name, tensor) in object {
        if name == "__metadata__" {
            continue;
        }
        let offsets = tensor
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .filter(|v| v.len() == 2)
            .ok_or_else(|| fail("invalid tensor offsets"))?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| fail("invalid tensor start"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| fail("invalid tensor end"))?;
        if start >= end || end > payload_bytes {
            return Err(fail("key tensor outside payload"));
        }
    }
    Ok(())
}

impl RidgeKey {
    pub fn open(path: &Path) -> Result<Self> {
        // Bound the generic container reader before it allocates the declared header.
        let mut input = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
        let mut prefix = [0u8; 8];
        input
            .read_exact(&mut prefix)
            .map_err(|e| fail(e.to_string()))?;
        let header_bytes = u64::from_le_bytes(prefix);
        let file_bytes = input.metadata().map_err(|e| fail(e.to_string()))?.len();
        if header_bytes > 65536
            || header_bytes.checked_add(8).is_none_or(|n| n > file_bytes)
            || file_bytes > 21_000_000 + 65536
        {
            return Err(fail(
                "ridge container exceeds bounded header/payload limits",
            ));
        }
        let mut header = vec![0u8; header_bytes as usize];
        input
            .read_exact(&mut header)
            .map_err(|e| fail(e.to_string()))?;
        validate_header_offsets(&header, file_bytes - 8 - header_bytes)?;
        let st = SafeTensors::open(path)?;
        let meta = &st.metadata;
        for (name, value) in [
            ("method", "ridge"),
            ("format", "platos_key_v3_streaming_ridge"),
            ("donor_model", "Qwen/Qwen3.5-0.8B"),
            ("donor_num_layers", "24"),
            ("d_donor", "1024"),
            ("d_target", "5120"),
            ("donor_layer", "-1"),
            ("target_layer", "50_unnormalized"),
            ("align_mode", "token_span"),
            (
                "target_model",
                "Qwen/Qwen3-VL-32B-Instruct (MiniMax-H3 native layer 50 unnormalized, 5120-dim)",
            ),
        ] {
            if meta.get(name).map(String::as_str) != Some(value) {
                return Err(fail(format!(
                    "unsupported key metadata {name}; expected {value}"
                )));
            }
        }
        if meta.contains_key("donor_layers")
            || meta.get("alignment").is_some_and(|v| !v.is_empty())
            || meta.get("has_te_lora").is_some_and(|v| v != "false")
        {
            return Err(fail(
                "multi-tap, aligned, LoRA and vision keys are unsupported",
            ));
        }
        if meta.get("tap_layer").is_some_and(|v| v != "-1") {
            return Err(fail("conflicting donor tap metadata"));
        }
        let expected: [(&str, &[u64]); 4] = [
            ("R", &[1024, 5120]),
            ("donor_mean", &[1024]),
            ("target_mean", &[5120]),
            ("scale", &[1]),
        ];
        if st.tensors.len() != expected.len() {
            return Err(fail(
                "unsupported extra tensors (LoRA/vision keys are not ridge-only)",
            ));
        }
        let file_len = std::fs::metadata(path)
            .map_err(|e| fail(e.to_string()))?
            .len();
        let mut ranges = Vec::new();
        for (name, shape) in expected {
            let t = st.need(name)?;
            let bytes = shape.iter().product::<u64>() * 4;
            if t.dtype != "F32"
                || t.shape != shape
                || t.bytes != bytes
                || t.offset.checked_add(bytes).is_none_or(|end| end > file_len)
            {
                return Err(fail(format!("invalid F32 tensor extent: {name}")));
            }
            ranges.push((t.offset, t.offset + bytes));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(fail("overlapping key tensors"));
        }
        let r = st.f32("R")?;
        let mean = st.f32("donor_mean")?;
        let target = st.f32("target_mean")?;
        let scale = st.f32("scale")?[0];
        if !scale.is_finite() || r.iter().chain(&mean).chain(&target).any(|v| !v.is_finite()) {
            return Err(fail("non-finite key"));
        }
        Self::fold(&r, &mean, &target, scale)
    }

    fn fold(r: &[f32], mean: &[f32], target: &[f32], scale: f32) -> Result<Self> {
        let mut weights = vec![0.0; DONOR_WIDTH * TARGET_WIDTH];
        let mut sums = vec![0.0f64; TARGET_WIDTH];
        for k in 0..DONOR_WIDTH {
            for n in 0..TARGET_WIDTH {
                let v = r[k * TARGET_WIDTH + n];
                weights[n * DONOR_WIDTH + k] = scale * v;
                sums[n] += f64::from(mean[k]) * f64::from(v);
            }
        }
        let bias: Vec<f32> = target
            .iter()
            .zip(sums)
            .map(|(t, s)| (f64::from(*t) - f64::from(scale) * s) as f32)
            .collect();
        if weights.iter().chain(&bias).any(|v| !v.is_finite()) {
            return Err(fail("folded key overflow"));
        }
        Ok(Self { weights, bias })
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// Bounded native host projection for diagnostics. GPU fold/reduction parity
    /// and original unfused Python math require separate numerical validation.
    pub fn project(&self, rows: &[f32], sink: Sink<'_>) -> Result<Vec<f32>> {
        if rows.is_empty()
            || rows.len() % DONOR_WIDTH != 0
            || rows.len() / DONOR_WIDTH > MAX_TOKENS
            || rows.iter().any(|v| !v.is_finite())
        {
            return Err(fail("invalid donor rows"));
        }
        if let Sink::NativeIfWeak(s) = &sink {
            if s.len() != TARGET_WIDTH || s.iter().any(|v| !v.is_finite()) {
                return Err(fail("invalid native sink"));
            }
        }
        let mut out = vec![0.0; rows.len() / DONOR_WIDTH * TARGET_WIDTH];
        for (x, y) in rows
            .chunks_exact(DONOR_WIDTH)
            .zip(out.chunks_exact_mut(TARGET_WIDTH))
        {
            for (n, v) in y.iter_mut().enumerate() {
                let w = &self.weights[n * DONOR_WIDTH..(n + 1) * DONOR_WIDTH];
                let sum = x
                    .iter()
                    .zip(w)
                    .fold(0.0f64, |a, (x, w)| a + f64::from(*x) * f64::from(*w));
                *v = (sum + f64::from(self.bias[n])) as f32;
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(fail("projection overflow"));
        }
        if let Sink::NativeIfWeak(s) = sink {
            let rms = (out[..TARGET_WIDTH]
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                / TARGET_WIDTH as f64)
                .sqrt();
            if out.len() >= 2 * TARGET_WIDTH && rms < 50.0 {
                out[..TARGET_WIDTH].copy_from_slice(s);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key() -> RidgeKey {
        let mut r = vec![0.0; DONOR_WIDTH * TARGET_WIDTH];
        r[0] = 2.0;
        r[TARGET_WIDTH + 1] = -3.0;
        let mut mean = vec![0.0; DONOR_WIDTH];
        mean[0] = 1.0;
        RidgeKey::fold(&r, &mean, &vec![5.0; TARGET_WIDTH], 0.5).unwrap()
    }
    #[test]
    fn affine_rows_and_explicit_sink() {
        let key = key();
        let mut x = vec![0.0; 2 * DONOR_WIDTH];
        x[0] = 3.0;
        x[1] = 2.0;
        let y = key.project(&x, Sink::Disabled).unwrap();
        assert_eq!(&y[..3], &[7.0, 2.0, 5.0]);
        assert_eq!(y[TARGET_WIDTH], 4.0);
        let s = vec![224.0; TARGET_WIDTH];
        let with_sink = key.project(&x, Sink::NativeIfWeak(&s)).unwrap();
        assert_eq!(&with_sink[..TARGET_WIDTH], s);
        assert_eq!(&with_sink[TARGET_WIDTH..], &y[TARGET_WIDTH..]);
    }
    #[test]
    fn rejects_bad_rows_and_sink() {
        let k = key();
        for x in [
            vec![],
            vec![0.0; 1023],
            vec![f32::NAN; 1024],
            vec![0.0; 513 * 1024],
        ] {
            assert!(k.project(&x, Sink::Disabled).is_err());
        }
        assert!(k
            .project(&vec![0.0; 1024], Sink::NativeIfWeak(&[0.0]))
            .is_err());
    }
    #[test]
    fn rejects_nonridge_header_before_loading_payload() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        for metadata in [
            serde_json::json!({"method":"lora"}),
            serde_json::json!({"method":"ridge","target_model":"QwenImage"}),
        ] {
            let path = std::env::temp_dir().join(format!(
                "platos-reject-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let h = serde_json::to_vec(&serde_json::json!({"__metadata__":metadata})).unwrap();
            let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
            bytes.extend(h);
            std::fs::write(&path, bytes).unwrap();
            let rejected = RidgeKey::open(&path).is_err();
            std::fs::remove_file(path).unwrap();
            assert!(rejected);
        }
    }
    #[test]
    fn rejects_overflowing_and_malformed_container_offsets() {
        for offsets in [
            serde_json::json!([0, 18446744073709551615u64]),
            serde_json::json!([-1, 4]),
            serde_json::json!([4, 3]),
            serde_json::json!([0, 5]),
            serde_json::json!([0]),
        ] {
            let header =
                serde_json::to_vec(&serde_json::json!({"R":{"data_offsets":offsets}})).unwrap();
            assert!(validate_header_offsets(&header, 4).is_err());
        }
        assert!(validate_header_offsets(br#"{"R":{"data_offsets":[0,4]}}"#, 4).is_ok());
    }
}
