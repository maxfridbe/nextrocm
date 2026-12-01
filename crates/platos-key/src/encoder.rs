//! Bounded plain-text donor encoding, with staged donor/projector residency.
use crate::{Projector, RidgeKey, Sink, DONOR_WIDTH, MAX_TOKENS, TARGET_WIDTH};
use nextrocm_engine_core::{Error, Gpu, Result};
use nextrocm_gguf::Gguf;
use nextrocm_llm::{Engine, LoadOptions};
use std::sync::Arc;
pub struct Encoded {
    pub token_ids: Vec<u32>,
    /// Row-major [token_ids.len(),5120], H3 layer50 conditioning, text tag1.
    pub rows: Vec<f32>,
    pub truncated: bool,
}
/// Plain donor BPE, no chat template/BOS/EOS insertion; at most 512 tokens.
/// Literal special tokens are rejected until their HF mask parity is validated.
/// Cancellation checks occur before/after load, at every donor tap and every projection row.
/// Caller selects the runtime/silo and supplies the pinned donor and key.
pub fn encode_text(
    gpu: &Arc<Gpu>,
    donor: &Gguf,
    key: &RidgeKey,
    text: &str,
    sink: Sink<'_>,
    cancelled: &dyn Fn() -> bool,
    log: &mut dyn FnMut(String),
) -> Result<Encoded> {
    let check = || {
        if cancelled() {
            Err(Error("Plato encoder cancelled".into()))
        } else {
            Ok(())
        }
    };
    check()?;
    if text.is_empty() || text.len() > 65536 {
        return Err(Error("plain text must be 1..65536 UTF-8 bytes".into()));
    }
    if let Sink::NativeIfWeak(v) = &sink {
        if v.len() != TARGET_WIDTH || v.iter().any(|x| !x.is_finite()) {
            return Err(Error("invalid explicit sink".into()));
        }
    }
    let geom = nextrocm_llm_qwen35::Geometry::read(donor)?;
    if geom.arch != "qwen35" || geom.width != DONOR_WIDTH || geom.layers != 24 {
        return Err(Error("key needs Qwen3.5-0.8B dense main decoder".into()));
    }
    let tokenizer = nextrocm_tok::Tokenizer::from_gguf(donor).map_err(Error)?;
    let mut ids = tokenizer.encode(text);
    if ids != tokenizer.encode_ordinary(text) {
        return Err(Error(
            "literal special tokens unsupported by plain-text key encoder".into(),
        ));
    }
    let truncated = ids.len() > MAX_TOKENS;
    ids.truncate(MAX_TOKENS);
    if ids.is_empty() {
        return Err(Error("empty donor token sequence".into()));
    }
    check()?;
    let options = LoadOptions {
        kv: (ids.len(), 1),
        ..Default::default()
    };
    let model = nextrocm_llm_qwen35::load_native(donor, &[gpu.clone()], &options, log)?;
    check()?;
    let mut session = model.session(ids.len())?;
    let mut hidden = Vec::with_capacity(ids.len() * DONOR_WIDTH);
    let encoded = (|| {
        check()?;
        for chunk in ids.chunks(model.prefill_chunk()) {
            model.hidden_rows(&mut session, chunk, &mut |name, buffer| {
                check()?;
                if name == "result_norm" {
                    let row = buffer.to_f32()?;
                    if row.len() != DONOR_WIDTH || row.iter().any(|x| !x.is_finite()) {
                        return Err(Error("invalid normalized donor row".into()));
                    }
                    hidden.extend(row);
                }
                Ok(())
            })?;
        }
        check()?;
        if hidden.len() != ids.len() * DONOR_WIDTH {
            return Err(Error("missing normalized donor rows".into()));
        }
        Ok(())
    })();
    drop(session);
    drop(model);
    let drained = gpu.sync();
    encoded?;
    drained?;
    check()?;
    let mut projector = Projector::new(key, gpu)?;
    let mut rows = projector.project_until(&hidden, cancelled)?;
    drop(projector);
    check()?;
    if let Sink::NativeIfWeak(v) = sink {
        let rms = (rows[..TARGET_WIDTH]
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            / TARGET_WIDTH as f64)
            .sqrt();
        if ids.len() >= 2 && rms < 50.0 {
            rows[..TARGET_WIDTH].copy_from_slice(v);
        }
    }
    Ok(Encoded {
        token_ids: ids,
        rows,
        truncated,
    })
}
