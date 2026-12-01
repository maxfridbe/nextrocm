//! `nextrocm image depth`: native Depth Anything V2 Small for individual pictures.
//! Retains the network input/output arrays for comparison with the original CPU oracle
//! and writes a normalized grayscale PNG. Video control is not part of this port.
//!
//! nextrocm image depth PICTURE... [--model ID | --file MODEL] [--out DIR] [--runs N] [--gpu N]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextrocm_image::{ImageEngine, Picture};
use nextrocm_image_depthanything::DepthAnything;
use nextrocm_models::{config::Config, registry as models};
// Same upstream depth_byte mapping, without importing the unported video stack.
fn depth_byte(v:f32,lo:f32,hi:f32)->u8 { if hi<=lo {0} else {((v-lo)/(hi-lo)*255.0).round().clamp(0.0,255.0) as u8} }

use crate::image::opt;

/// The positional arguments (each --flag takes one value)
fn positional(args: &[String]) -> Vec<&String> {
    let mut v = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a.starts_with("--") {
            it.next();
        } else {
            v.push(a);
        }
    }
    v
}

/// The engine: --file (a safetensors file), else the registered model (--model, default depth-anything-v2-small)
fn engine(cfg: &Config, args: &[String]) -> Result<(DepthAnything, Arc<nextrocm_engine_core::Gpu>), String> {
    nextrocm_engine_core::use_kind("image");
    let path = match opt(args, "--file") {
        Some(f) => PathBuf::from(f),
        None => {
            let id = opt(args, "--model").unwrap_or("depth-anything-v2-small");
            let m = models::all(cfg)?.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextrocm models pull depth-anything-v2-small)"))?;
            PathBuf::from(m["files"]["model"].as_str().ok_or_else(|| format!("{id}: no model file"))?)
        }
    };
    let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    let gpu = nextrocm_engine_core::Gpu::open(i).map_err(|e| e.0)?;
    let free0 = gpu.memory().ok().and_then(|m| m.1);
    let e = DepthAnything::load(&path, &gpu).map_err(|e| e.0)?;
    let free1 = gpu.memory().ok().and_then(|m| m.1);
    eprintln!("loaded {} in {:.2} s on {} ({})", path.display(), e.load_secs, gpu.name, mem(free0, free1));
    Ok((e, gpu))
}

fn mem(before: Option<u64>, after: Option<u64>) -> String {
    match (before, after) {
        (Some(a), Some(b)) => format!("the card's free memory {:.0} MiB less", (a as f64 - b as f64) / 1048576.0),
        _ => "memory unknown".into(),
    }
}

/// `nextrocm image depth`
pub fn depth_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let pics = positional(args);
    if pics.is_empty() {
        return Err("nextrocm image depth PICTURE... [--model ID | --file model.safetensors] [--out DIR] [--runs N] [--gpu N]".into());
    }
    let (e, gpu) = engine(cfg, args)?;
    let out = PathBuf::from(opt(args, "--out").unwrap_or("."));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let runs: usize = opt(args, "--runs").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let free0 = gpu.memory().ok().and_then(|m| m.1);
    for p in pics {
        let pic = Picture::decode(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?)?.rgb();
        let stem = Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or("picture").to_string();
        // the network's input and its own output, at its input size: the reference's pixel_values and predicted_depth
        let (raw, w, h, t) = e.raw(&pic).map_err(|e| e.0)?;
        let (px, iw, ih) = nextrocm_image_depthanything::prep::prepare(&pic);
        let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{stem}.input.{iw}x{ih}.f32")), bytes).map_err(|e| e.to_string())?;
        let bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{stem}.{w}x{h}.f32")), bytes).map_err(|e| e.to_string())?;
        let (d, _) = e.timed(&pic).map_err(|e| e.0)?;
        let (lo, hi) = d.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let grey = Picture { width: pic.width, height: pic.height, channels: 1, data: d.iter().map(|&v| depth_byte(v, lo, hi)).collect() };
        grey.write_png(&out.join(format!("{stem}-depth.png")), &[("model", "depth-anything-v2-small".into())])?;
        println!("{stem}: {}x{} -> input {w}x{h}, depth {lo:.4}..{hi:.4}; first: prepare {:.1} ms, network {:.1} ms", pic.width, pic.height,
                 t.prepare * 1e3, t.network * 1e3);
        if runs > 1 {
            let mut sum = nextrocm_image_depthanything::Times::default();
            let t0 = Instant::now();
            for _ in 0..runs {
                let (_, t) = e.timed(&pic).map_err(|e| e.0)?;
                sum.prepare += t.prepare;
                sum.network += t.network;
                sum.resize += t.resize;
            }
            let n = runs as f64;
            println!("  {runs} runs: {:.1} ms a picture (prepare {:.1}, network {:.1}, resize {:.1})", t0.elapsed().as_secs_f64() / n * 1e3,
                     sum.prepare / n * 1e3, sum.network / n * 1e3, sum.resize / n * 1e3);
        }
    }
    println!("{}; {}", mem(free0, gpu.memory().ok().and_then(|m| m.1)), e.report().join(", "));
    Ok(())
}
