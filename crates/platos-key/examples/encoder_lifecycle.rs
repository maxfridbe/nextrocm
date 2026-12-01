//! Actual API cancellation/retry probe. External pinned-input watchdog required.
use nextrocm_engine_core::{use_kind, Gpu};
use nextrocm_gguf::Gguf;
use nextrocm_platos_key::{encode_text, Encoded, RidgeKey, Sink};
use std::{cell::Cell, io::Read, path::Path};
fn same(a: &Encoded, b: &Encoded) -> bool {
    a.token_ids == b.token_ids
        && a.truncated == b.truncated
        && a.rows.len() == b.rows.len()
        && a.rows
            .iter()
            .zip(&b.rows)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}
fn clean_stats(gpu: &Gpu) -> Result<(u64, u64), Box<dyn std::error::Error>> {
    gpu.sync()?;
    let api = nextrocm_engine_core::api()?;
    let ptr = api.symbol("nr_allocation_stats");
    if ptr.is_null() {
        return Err("missing allocation stats".into());
    }
    type Stats = unsafe extern "C" fn(*mut std::ffi::c_void, *mut u64, *mut u64) -> i32;
    // SAFETY: retained native ABI, live GPU, distinct writable u64 outputs.
    let stats: Stats = unsafe { std::mem::transmute(ptr) };
    let (mut live, mut peak) = (0, 0);
    if unsafe { stats(gpu.raw(), &mut live, &mut peak) } != 0 {
        return Err(api.error().into());
    }
    if live != 0 || peak >= 8_000_000_000 {
        return Err(format!("allocation cleanup/cap failed live={live} peak={peak}").into());
    }
    Ok((live, peak))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 6 {
        return Err("encoder_lifecycle MODEL KEY PROMPT_FILE NEW_OUT GPU".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&a[3])?
        .take(65537)
        .read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() > 65536 {
        return Err("bounded nonempty prompt required".into());
    }
    let text = String::from_utf8(bytes)?;
    let donor = Gguf::open(Path::new(&a[1]))?;
    let key = RidgeKey::open(Path::new(&a[2]))?;
    let out = Path::new(&a[4]);
    std::fs::create_dir(out)?;
    use_kind("llm");
    let gpu = Gpu::open(a[5].parse()?)?;
    let initial_stats = clean_stats(&gpu)?;
    let checks = Cell::new(0usize);
    let baseline = encode_text(
        &gpu,
        &donor,
        &key,
        &text,
        Sink::Disabled,
        &|| {
            checks.set(checks.get() + 1);
            false
        },
        &mut |_| {},
    )?;
    let baseline_stats = clean_stats(&gpu)?;
    let total_checks = checks.get();
    let n = baseline.token_ids.len();
    // project_until checks before/after every row; encode_text checks once after it.
    // Hence this point is after the first projection readback, not a guessed tap count.
    let project_check = total_checks
        .checked_sub(2 * n)
        .and_then(|v| v.checked_add(1))
        .ok_or("invalid callback accounting")?;
    if project_check <= 6 {
        return Err("missing donor/projection checkpoints".into());
    }
    let mut cases = Vec::new();
    for (name, at) in [
        ("before_load", 1),
        ("after_load_before_session", 3),
        ("during_donor_taps", 6),
        ("after_first_projection_row", project_check),
    ] {
        let seen = Cell::new(0usize);
        let failed = encode_text(
            &gpu,
            &donor,
            &key,
            &text,
            Sink::Disabled,
            &|| {
                seen.set(seen.get() + 1);
                seen.get() >= at
            },
            &mut |_| {},
        );
        let error = match failed {
            Ok(_) => return Err(format!("{name}: cancellation accepted").into()),
            Err(e) => e.to_string(),
        };
        if !error.contains("cancelled") || seen.get() != at {
            return Err(format!("{name}: wrong failure/checkpoint {error}").into());
        }
        let cancelled_stats = clean_stats(&gpu)?;
        let retry = encode_text(
            &gpu,
            &donor,
            &key,
            &text,
            Sink::Disabled,
            &|| false,
            &mut |_| {},
        )?;
        if !same(&baseline, &retry) {
            return Err(format!("{name}: retry differs from full baseline").into());
        }
        let retry_stats = clean_stats(&gpu)?;
        cases.push(serde_json::json!({"cancelled_stats":cancelled_stats,"retry_stats":retry_stats,"name":name,"cancel_check":at,"error":error,"retry_all_bits_equal":true}));
    }
    let final_stats = clean_stats(&gpu)?;
    let bytes: Vec<u8> = baseline.rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.join("conditioning.f32"), bytes)?;
    let report = serde_json::json!({"status":"LIFECYCLE_PASS","initial_stats":initial_stats,"baseline_stats":baseline_stats,"final_stats":final_stats,"ids":baseline.token_ids,"shape":[n,5120],"baseline_cancel_checks":total_checks,"cases":cases,"scope":"actual API callback cancellation and same-GPU full retry equality; zero tracked native device allocations after every call; no forced HIP error/in-flight or pinned-host allocation proof; external watchdog and pins required"});
    std::fs::write(out.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
