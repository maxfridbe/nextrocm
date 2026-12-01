//! Diagnostic: caller pins model/key/runtime and supplies exact reference token IDs.
//! No prompt template, H3 consumer, vision, LoRA, or implicit sink injection.
use nextrocm_engine_core::{use_kind, Gpu};
use nextrocm_gguf::Gguf;
use nextrocm_llm::{Engine, LoadOptions};
use nextrocm_platos_key::{Projector, RidgeKey, Sink, DONOR_WIDTH, MAX_TOKENS, TARGET_WIDTH};
use std::{collections::BTreeMap, path::Path, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        return Err("usage: encode MODEL KEY IDS_JSON NEW_OUTPUT GPU_INDEX (external watchdog/pins required)".into());
    }
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(&a[3])?)?;
    if ids.is_empty() || ids.len() > MAX_TOKENS {
        return Err("expected 1..512 exact donor IDs".into());
    }
    let key = RidgeKey::open(Path::new(&a[2]))?;
    let file = Gguf::open(Path::new(&a[1]))?;
    let geometry = nextrocm_llm_qwen35::Geometry::read(&file)?;
    if geometry.width != DONOR_WIDTH || geometry.layers != 24 || geometry.arch != "qwen35" {
        return Err("key requires dense Qwen3.5-0.8B main decoder, width1024/layers24".into());
    }
    let output = Path::new(&a[4]);
    std::fs::create_dir(output)?;
    use_kind("llm");
    let gpu = Gpu::open(a[5].parse()?)?;
    let options = LoadOptions {
        kv: (ids.len(), 1),
        ..Default::default()
    };
    let model = nextrocm_llm_qwen35::load_native(&file, &[gpu.clone()], &options, &mut |s| {
        eprintln!("{s}")
    })?;
    let mut session = model.session(ids.len())?;
    let mut rows: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let begin = Instant::now();
    for chunk in ids.chunks(model.prefill_chunk()) {
        model.hidden_rows(&mut session, chunk, &mut |name, b| {
            if name == "inp_embd" || name == "result_norm" || name.starts_with("l_out-") {
                let v = b.to_f32()?;
                if v.len() != DONOR_WIDTH || v.iter().any(|v| !v.is_finite()) {
                    return Err(nextrocm_llm::Error("invalid tap row".into()));
                }
                rows.entry(name.into()).or_default().extend(v);
            }
            Ok(())
        })?;
    }
    let encode_seconds = begin.elapsed().as_secs_f64();
    if rows.len() != 26 || rows.values().any(|v| v.len() != ids.len() * DONOR_WIDTH) {
        return Err("incomplete hidden captures".into());
    }
    // Captures own all rows; release the donor before allocating the projection stage.
    drop(session);
    drop(model);
    gpu.sync()?;
    let begin = Instant::now();
    let projected = key.project(
        rows.get("result_norm").ok_or("missing result_norm")?,
        Sink::Disabled,
    )?;
    let projection_seconds = begin.elapsed().as_secs_f64();
    let mut projector = Projector::new(&key, &gpu)?;
    let begin = Instant::now();
    let gpu_projected = projector.project(rows.get("result_norm").ok_or("missing norm")?)?;
    let gpu_projection_seconds = begin.elapsed().as_secs_f64();
    drop(projector);
    rows.insert("projection_gpu".into(), gpu_projected);
    rows.insert("projection_folded_host_f64".into(), projected);
    for (name, v) in &rows {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(output.join(format!("{name}.f32")), bytes)?;
    }
    let report = serde_json::json!({"status":"CAPTURE_ONLY","numeric_validation_pass":false,"ids":ids,
        "donor_width":DONOR_WIDTH,"target_width":TARGET_WIDTH,"tap":"result_norm","sink":"disabled",
        "encode_seconds":encode_seconds,"host_projection_seconds":projection_seconds,"gpu_projection_seconds":gpu_projection_seconds,
        "projection_scope":"folded F32 weights/bias; host F64 dot; not GPU reduction equivalence",
        "runtime_binding":"external watchdog and source/asset pins required","files":rows.keys().collect::<Vec<_>>()});
    std::fs::write(
        output.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}
