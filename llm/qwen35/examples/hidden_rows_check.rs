//! Hardware-only headless parity/lifecycle and ABBA timing probe. No quality claim.
use nextrocm_engine_core::{api, DevBuf, Gpu};
use nextrocm_gguf::Gguf;
use nextrocm_llm::{Engine, LoadOptions, Session};
use nextrocm_llm_qwen35::{load_native, Qwen35};
use nextrocm_tok::Tokenizer;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
type R<T> = Result<T, Box<dyn Error>>;
type Captures = BTreeMap<String, Vec<u8>>;
fn sha(p: &Path) -> R<String> {
    let o = Command::new("sha256sum").arg("--").arg(p).output()?;
    if !o.status.success() {
        return Err("sha256sum failed".into());
    }
    let s = String::from_utf8(o.stdout)?;
    Ok(s.split_whitespace().next().ok_or("missing hash")?.into())
}
fn pin(v: &Value) -> R<PathBuf> {
    let p = PathBuf::from(v["path"].as_str().ok_or("pin path")?);
    if !p.is_absolute() || sha(&p)? != v["sha256"].as_str().ok_or("pin sha256")? {
        return Err("pin mismatch".into());
    }
    Ok(p)
}
fn bytes(v: &[f32]) -> R<Vec<u8>> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite tensor".into());
    }
    Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
}
fn no_tap(_: &str, _: &DevBuf) -> nextrocm_engine_core::Result<()> {
    Ok(())
}
fn checkpoint(m: &Qwen35, s: &Session) -> R<Vec<u8>> {
    let mut v = Vec::new();
    m.save(s)?.write_to(&mut v)?;
    Ok(v)
}
fn capture(m: &Qwen35, s: &mut Session, ids: &[u32], hidden: bool, chunk: usize) -> R<Captures> {
    let mut out = Captures::new();
    let mut head_calls = 0;
    let mut tap = |name: &str, b: &DevBuf| -> nextrocm_engine_core::Result<()> {
        if name == "result_output" {
            head_calls += 1;
        }
        if name == "inp_embd" || name == "result_norm" || name.starts_with("l_out-") {
            if b.len != m.geometry().width * 4 {
                return Err(nextrocm_engine_core::Error("tap width mismatch".into()));
            }
            let v = b.to_f32()?;
            if v.iter().any(|x| !x.is_finite()) {
                return Err(nextrocm_engine_core::Error("nonfinite hidden".into()));
            }
            out.entry(name.to_owned())
                .or_default()
                .extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        Ok(())
    };
    for c in ids.chunks(chunk) {
        if hidden {
            m.hidden_rows(s, c, &mut tap)?;
        } else {
            m.forward_rows(s, c, 1, &mut tap)?;
        }
    }
    if hidden && head_calls != 0 {
        return Err("headless pass emitted logits".into());
    }
    if !hidden && head_calls != ids.len() {
        return Err("baseline was not scalar".into());
    }
    if s.pos() != ids.len()
        || out.len() != m.geometry().layers + 2
        || out
            .values()
            .any(|v| v.len() != ids.len() * m.geometry().width * 4)
    {
        return Err("incomplete hidden rows".into());
    }
    Ok(out)
}
fn save_captures(out: &Path, tag: &str, c: &Captures) -> R<()> {
    for (k, v) in c {
        fs::write(out.join(format!("{tag}-{k}.f32")), v)?;
    }
    Ok(())
}
fn stats(g: &Gpu) -> R<(u64, u64)> {
    let a = api()?;
    let p = a.symbol("nr_allocation_stats");
    if p.is_null() {
        return Err("missing allocation stats".into());
    }
    type F = unsafe extern "C" fn(*mut std::ffi::c_void, *mut u64, *mut u64) -> i32;
    // SAFETY: exact retained runtime ABI, live context and writable u64 outputs.
    let f: F = unsafe { std::mem::transmute(p) };
    let (mut live, mut peak) = (0, 0);
    if unsafe { f(g.raw(), &mut live, &mut peak) } != 0 {
        return Err(a.error().into());
    }
    Ok((live, peak))
}
fn run() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("hidden_rows_check PINS.json NEW_OUT; pins: model/runtime/silo/executable each {path,sha256}".into());
    }
    let manifest = PathBuf::from(&args[1]);
    let manifest_sha = sha(&manifest)?;
    let pins: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    let model = pin(&pins["model"])?;
    let runtime = pin(&pins["runtime"])?;
    let silo = pin(&pins["silo"])?;
    if fs::canonicalize(pin(&pins["executable"])?)? != fs::canonicalize(std::env::current_exe()?)? {
        return Err("executable path mismatch".into());
    }
    if silo.file_name().and_then(|v| v.to_str()) != Some("libnextrocm-qwen35.so") {
        return Err("expected qwen35 silo basename".into());
    }
    let out = PathBuf::from(&args[2]);
    fs::create_dir(&out)?;
    std::env::set_var("NEXTROCM_LIB", &runtime);
    std::env::set_var("NS_SILO_DIR", silo.parent().ok_or("silo parent")?);
    std::env::set_var("NS_SILO_REQUIRED", "1");
    std::env::set_var("NS_SILO_VARIANT", "none");
    std::env::set_var("NS_SILO_NAME", "qwen35");
    std::env::set_var("NS_Q35_SCALAR", "0");
    std::env::set_var("NS_Q35_HOST_MIB", "0");
    std::env::set_var("NS_Q35_PREFETCH_MIB", "0");
    std::env::remove_var("NS_Q35_EXPERT_PROFILE");
    std::env::remove_var("NS_Q35_RECORD_EXPERTS");
    nextrocm_engine_core::use_kind("llm");
    let g = Gpu::open(0)?;
    let f = Gguf::open(&model)?;
    let tok = Tokenizer::from_gguf(&f)?;
    let mut ids=tok.encode("Explain how sunlight warms the surface of the Earth and how the atmosphere carries this heat across oceans and continents.");
    if ids.len() < 17 {
        return Err("test prompt needs seventeen tokens".into());
    }
    ids.truncate(17);
    let next = tok
        .encode(" Water")
        .into_iter()
        .next()
        .ok_or("next token")?;
    let mut records = Vec::new();
    let mut scalar_ref: Option<Captures> = None;
    for chunk in [1, 8] {
        std::env::set_var("NS_Q35_CHUNK", chunk.to_string());
        let options = LoadOptions {
            kv: (128, 2),
            expert_bytes: Some(0),
            mirror_bytes: Some(0),
            ..Default::default()
        };
        let m = load_native(&f, &[g.clone()], &options, &mut |s| eprintln!("{s}"))?;
        if m.geometry().arch != "qwen35" || m.geometry().layers != 24 || m.geometry().width != 1024
        {
            return Err("probe frozen for dense0.8B geometry".into());
        }
        let mut a = m.session(64)?;
        let mut b = m.session(64)?;
        let base = capture(&m, &mut a, &ids, false, 1)?;
        let headless = capture(&m, &mut b, &ids, true, chunk)?;
        if base != headless {
            return Err("hidden rows differ from scalar forward bits".into());
        }
        if scalar_ref.as_ref().is_some_and(|v| *v != base) {
            return Err("scalar baseline changed across chunk settings".into());
        }
        scalar_ref = Some(base.clone());
        save_captures(&out, &format!("chunk{chunk}-baseline"), &base)?;
        save_captures(&out, &format!("chunk{chunk}-hidden"), &headless)?;
        let ck = checkpoint(&m, &a)?;
        if ck != checkpoint(&m, &b)? {
            return Err("post-hidden checkpoint mismatch".into());
        }
        fs::write(out.join(format!("chunk{chunk}-checkpoint.bin")), &ck)?;
        let logits = bytes(&m.forward(&mut a, &[next], &mut no_tap)?)?;
        if logits != bytes(&m.forward(&mut b, &[next], &mut no_tap)?)? {
            return Err("next-token logits mismatch".into());
        }
        fs::write(out.join(format!("chunk{chunk}-next.f32")), &logits)?;
        // Failure after queued layer work and failure at the final norm must both poison.
        for fail_name in ["l_out-0", "result_norm"] {
            m.reset_session(&mut b)?;
            let mut called = false;
            let mut fail = |name: &str, _: &DevBuf| {
                if name == fail_name {
                    called = true;
                    Err(nextrocm_engine_core::Error("injected tap failure".into()))
                } else {
                    Ok(())
                }
            };
            if m.hidden_rows(&mut b, &ids[..chunk], &mut fail).is_ok() || !called {
                return Err("callback failure not propagated".into());
            }
            if m.save(&b).is_ok() || m.forward(&mut b, &[next], &mut no_tap).is_ok() {
                return Err("poisoned session accepted".into());
            }
            m.reset_session(&mut b)?;
            if capture(&m, &mut b, &ids, true, chunk)? != base {
                return Err("reset recovery mismatch".into());
            }
        }
        drop((a, b));
        let mut legs = Vec::new();
        // Same loaded model, fresh session each leg; both paths consume every
        // result_norm row, including its readback, inside the timed interval.
        // Ordinary forward is scalar to expose every normalized row. Chunk8
        // therefore measures batching plus head skipping, not head skipping alone.
        for hidden in [false, true, true, false] {
            let mut s = m.session(64)?;
            let mut consumed = Vec::with_capacity(ids.len() * m.geometry().width * 4);
            let mut norm_tap = |name: &str, b: &DevBuf| -> nextrocm_engine_core::Result<()> {
                if name == "result_norm" {
                    let row = b.to_f32()?;
                    if row.len() != m.geometry().width || row.iter().any(|v| !v.is_finite()) {
                        return Err(nextrocm_engine_core::Error(
                            "timed normalized row invalid".into(),
                        ));
                    }
                    consumed.extend(row.iter().flat_map(|v| v.to_le_bytes()));
                }
                Ok(())
            };
            g.sync()?;
            let start = Instant::now();
            for c in ids.chunks(if hidden { chunk } else { 1 }) {
                if hidden {
                    m.hidden_rows(&mut s, c, &mut norm_tap)?;
                } else {
                    m.forward_rows(&mut s, c, 1, &mut norm_tap)?;
                }
            }
            g.sync()?;
            let seconds = start.elapsed().as_secs_f64();
            if consumed != base["result_norm"] {
                return Err("timed normalized rows mismatch".into());
            }
            if checkpoint(&m, &s)? != ck {
                return Err("timing leg state mismatch".into());
            }
            if bytes(&m.forward(&mut s, &[next], &mut no_tap)?)? != logits {
                return Err("timing leg next logits mismatch".into());
            }
            legs.push(json!({"hidden":hidden,"seconds":seconds,"tokens":ids.len()}));
        }
        drop(m);
        g.sync()?;
        let (live, peak) = stats(&g)?;
        if live != 0 || peak >= 8_000_000_000 {
            return Err("allocation drop/cap failed".into());
        }
        records.push(json!({"chunk":chunk,"tap_names":base.len(),"ragged_tail":ids.len()%chunk,"callback_failures_checked":2,"all_hidden_bits_equal":true,"checkpoint_equal":true,"next_logits_equal":true,"live":live,"peak":peak,"abba":legs}));
    }
    for name in ["model", "runtime", "silo", "executable"] {
        pin(&pins[name])?;
    }
    if sha(&manifest)? != manifest_sha {
        return Err("manifest changed".into());
    }
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(&out)? {
        let p = entry?.path();
        files.insert(
            p.file_name()
                .ok_or("filename")?
                .to_string_lossy()
                .into_owned(),
            sha(&p)?,
        );
    }
    fs::write(
        out.join("report.json"),
        serde_json::to_vec_pretty(
            &json!({"status":"PASS","scope":"same-native headless parity and lifecycle, not independent donor accuracy or H3 quality; timing is ABBA wall consuming every normalized row in both paths; scalar full-forward vs hidden chunk1 isolates head skip, hidden chunk8 also includes batching; no speed acceptance","manifest_sha256":manifest_sha,"pins":pins,"ids":ids,"next_token":next,"cases":records,"files":files}),
        )?,
    )?;
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("FAIL: {e}");
        std::process::exit(1);
    }
}
