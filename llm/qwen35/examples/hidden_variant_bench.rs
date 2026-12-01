//! One immutable-binding leg of an externally orchestrated donor benchmark.
//! No cross-runtime accuracy or speed claim is made by this executable.
use nextrocm_engine_core::{api, DevBuf, Gpu};
use nextrocm_gguf::Gguf;
use nextrocm_llm::{Engine, LoadOptions};
use nextrocm_llm_qwen35::load_native;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
type R<T> = Result<T, Box<dyn Error>>;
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
fn symbol_origin(p: *mut std::ffi::c_void) -> R<PathBuf> {
    if p.is_null() {
        return Err("missing required symbol".into());
    }
    // SAFETY: dladdr inspects a symbol address owned by the process-lived library;
    // the zeroed output is writable and dli_fname is checked before CStr access.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(p, &mut info) == 0 || info.dli_fname.is_null() {
            return Err("symbol origin unavailable".into());
        }
        use std::os::unix::ffi::OsStrExt;
        let name = std::ffi::CStr::from_ptr(info.dli_fname).to_bytes();
        Ok(fs::canonicalize(Path::new(std::ffi::OsStr::from_bytes(
            name,
        )))?)
    }
}
fn epoch() -> R<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}
fn run() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err(
            "hidden_variant_bench PINS.json NEW_OUT MODE(default|0|1|2|3) CHUNK(1|8) LENGTH(17|33)"
                .into(),
        );
    }
    let mode = args[3].as_str();
    if !["default", "0", "1", "2", "3"].contains(&mode) {
        return Err("unsupported mode".into());
    }
    let chunk: usize = args[4].parse()?;
    let count: usize = args[5].parse()?;
    if ![1, 8].contains(&chunk) || ![17, 33].contains(&count) {
        return Err("unsupported geometry".into());
    }
    let manifest = PathBuf::from(&args[1]);
    let manifest_sha = sha(&manifest)?;
    let pins: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    let model = pin(&pins["model"])?;
    let runtime = pin(&pins["runtime"])?;
    let silo = pin(&pins["silo"])?;
    if fs::canonicalize(pin(&pins["executable"])?)? != fs::canonicalize(std::env::current_exe()?)? {
        return Err("executable mismatch".into());
    }
    if silo.file_name().and_then(|s| s.to_str()) != Some("libnextrocm-qwen35.so") {
        return Err("silo basename".into());
    }
    let variant = if pins.get("variant").is_some() {
        let v = pin(&pins["variant"])?;
        let name = pins["variant"]["name"].as_str().ok_or("variant name")?;
        if name.is_empty()
            || name == "none"
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err("invalid variant name".into());
        }
        if v.parent() != silo.parent()
            || v.file_name().and_then(|v| v.to_str())
                != Some(format!("libnextrocm-qwen35@{name}.so").as_str())
        {
            return Err("variant location mismatch".into());
        }
        let mf = pin(&pins["variant_manifest"])?;
        if mf != v.with_extension("yml") {
            return Err("variant manifest location".into());
        }
        Some((name.to_owned(), v))
    } else {
        if pins.get("variant_manifest").is_some() {
            return Err("manifest without variant".into());
        }
        None
    };
    let out = PathBuf::from(&args[2]);
    fs::create_dir(&out)?;
    std::env::set_var("NEXTROCM_LIB", &runtime);
    std::env::set_var("NS_SILO", "1");
    std::env::set_var("NS_SILO_DIR", silo.parent().ok_or("silo parent")?);
    std::env::set_var("NS_SILO_REQUIRED", "1");
    std::env::set_var(
        "NS_SILO_VARIANT",
        variant.as_ref().map_or("none", |v| v.0.as_str()),
    );
    std::env::set_var("NS_SILO_NAME", "qwen35");
    if mode == "default" {
        std::env::remove_var("NS_Q35_SCALAR");
    } else {
        std::env::set_var("NS_Q35_SCALAR", mode);
    }
    std::env::set_var("NS_Q35_CHUNK", chunk.to_string());
    std::env::set_var("NS_Q35_HOST_MIB", "0");
    std::env::set_var("NS_Q35_PREFETCH_MIB", "0");
    for name in ["NS_Q35_EXPERT_PROFILE", "NS_Q35_RECORD_EXPERTS"] {
        std::env::remove_var(name);
    }
    nextrocm_engine_core::use_kind("llm");
    let g = Gpu::open(0)?;
    // Resolve through the identical immutable Library path used by Kernels::load.
    let library = nextrocm_engine_core::bindings::Library::new("qwen35", &g)?;
    let mut origins = BTreeMap::new();
    let selected = if mode == "default" || mode == "0" {
        "nq35_mv"
    } else {
        "nq35_mv_fast"
    };
    for name in ["nq35_mv", "nq35_mv_fast", "nq35_mv_batch"] {
        let address = library.symbol(name);
        if address.is_null() && name != selected && !(chunk > 1 && name == "nq35_mv_batch") {
            continue;
        }
        let origin = symbol_origin(address)?;
        let allowed = [Some(&runtime), Some(&silo), variant.as_ref().map(|v| &v.1)];
        if !allowed
            .into_iter()
            .flatten()
            .any(|p| fs::canonicalize(p).ok().as_ref() == Some(&origin))
        {
            return Err("symbol resolved outside pinned libraries".into());
        }
        if name == selected {
            let expected = variant.as_ref().map_or(&silo, |v| &v.1);
            if origin != fs::canonicalize(expected)? {
                return Err("selected scalar symbol bypassed requested library".into());
            }
        }
        origins.insert(name, origin);
    }
    let f = Gguf::open(&model)?;
    let options = LoadOptions {
        kv: (128, 2),
        expert_bytes: Some(0),
        mirror_bytes: Some(0),
        ..Default::default()
    };
    let load_start = Instant::now();
    let m = load_native(&f, &[g.clone()], &options, &mut |s| eprintln!("{s}"))?;
    g.sync()?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    if m.geometry().arch != "qwen35"
        || m.geometry().layers != 24
        || m.geometry().width != 1024
        || m.prefill_chunk() != chunk
    {
        return Err("frozen donor/chunk geometry mismatch".into());
    }
    let ids: Vec<u32> = (0..count)
        .map(|i| 1 + ((i * 7919) % 100000) as u32)
        .collect();
    let mut session = m.session(64)?;
    let mut reference = None;
    let mut state_reference = None;
    let mut passes = Vec::new();
    let mut files = BTreeMap::new();
    for pass in 0..8 {
        m.reset_session(&mut session)?;
        g.sync()?;
        let mut rows = Vec::with_capacity(count * 1024 * 4);
        let mut tap = |name: &str, b: &DevBuf| -> nextrocm_engine_core::Result<()> {
            if name == "result_output" {
                return Err(nextrocm_engine_core::Error(
                    "unexpected vocabulary projection".into(),
                ));
            }
            if name == "result_norm" {
                if b.len != 1024 * 4 {
                    return Err(nextrocm_engine_core::Error("norm width mismatch".into()));
                }
                let row = b.to_f32()?;
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(nextrocm_engine_core::Error("nonfinite norm".into()));
                }
                rows.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            }
            Ok(())
        };
        let started_unix = epoch()?;
        let start = Instant::now();
        for c in ids.chunks(chunk) {
            m.hidden_rows(&mut session, c, &mut tap)?;
        }
        g.sync()?;
        let seconds = start.elapsed().as_secs_f64();
        let ended_unix = epoch()?;
        if session.pos() != count || rows.len() != count * 1024 * 4 {
            return Err("incomplete rows/cursor".into());
        }
        if reference.as_ref().is_some_and(|v| v != &rows) {
            return Err("repeat normalized rows differ".into());
        }
        if reference.is_none() {
            reference = Some(rows.clone());
        }
        let mut checkpoint = Vec::new();
        m.save(&session)?.write_to(&mut checkpoint)?;
        if state_reference.as_ref().is_some_and(|v| v != &checkpoint) {
            return Err("repeat state differs".into());
        }
        if state_reference.is_none() {
            state_reference = Some(checkpoint);
        }
        let name = format!("pass{pass}-result_norm.f32");
        fs::write(out.join(&name), &rows)?;
        files.insert(name.clone(), sha(&out.join(&name))?);
        passes.push(json!({"pass":pass,"warmup":pass<3,"tokens":count,"seconds":seconds,"started_unix":started_unix,"ended_unix":ended_unix,"file":name}));
    }
    let state_name = "checkpoint.bin";
    fs::write(
        out.join(state_name),
        state_reference.ok_or("missing state")?,
    )?;
    files.insert(state_name.into(), sha(&out.join(state_name))?);
    drop(session);
    drop(m);
    g.sync()?;
    let (live, peak) = stats(&g)?;
    if live != 0 || peak >= 8_000_000_000 {
        return Err("allocation cleanup/cap".into());
    }
    for name in ["model", "runtime", "silo", "executable"] {
        pin(&pins[name])?;
    }
    if variant.is_some() {
        pin(&pins["variant"])?;
        pin(&pins["variant_manifest"])?;
    }
    if sha(&manifest)? != manifest_sha {
        return Err("manifest changed".into());
    }
    fs::write(
        out.join("report.json"),
        serde_json::to_vec_pretty(
            &json!({"status":"PASS","scope":"one process immutable binding; 3 warmups and 5 timed headless passes with full norm readback; reset/load/checkpoint/files outside timing; external ABBA, cross-runtime full-byte/CPU comparisons and device-cap watch required; no independent numeric or performance acceptance", "pins":pins,"symbol_origins":origins,"selected_scalar_symbol":selected,"manifest_sha256":manifest_sha,"mode":mode,"source_default_mode":0,"resolved_mode":if mode=="default" {0} else {mode.parse::<u32>()?},"chunk":chunk,"ids":ids,"load_seconds":load_seconds,"passes":passes,"repeat_bits_equal":true,"repeat_state_equal":true,"live":live,"peak":peak,"files":files}),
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
