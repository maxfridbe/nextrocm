//! Explicit text-conditioning artifact command; no H3 generation or registration.
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
const USAGE:&str="nextrocm platos-key encode --donor FILE --key FILE --text-file FILE --out NEWDIR [--gpu N]\nWrites native H3-target conditioning artifacts only; no H3 generation, vision or LoRA. Sink injection is disabled.";
#[derive(Debug)]
struct Args {
    donor: PathBuf,
    key: PathBuf,
    text: PathBuf,
    out: PathBuf,
    gpu: usize,
}
fn parse(args: &[String]) -> Result<Args, String> {
    if args.first().map(String::as_str) != Some("encode") {
        return Err(USAGE.into());
    }
    let mut values = BTreeMap::new();
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if !["--donor", "--key", "--text-file", "--out", "--gpu"].contains(&flag) {
            return Err(format!("unknown option {flag}\n{USAGE}"));
        }
        let value = args
            .get(i + 1)
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| format!("missing value for {flag}"))?;
        if values.insert(flag, value.as_str()).is_some() {
            return Err(format!("duplicate {flag}"));
        }
        i += 2;
    }
    let need = |k| {
        values
            .get(k)
            .map(PathBuf::from)
            .ok_or_else(|| format!("missing {k}\n{USAGE}"))
    };
    let gpu = values.get("--gpu").map_or(Ok(0), |s| {
        s.parse::<usize>()
            .map_err(|_| "invalid GPU index".to_owned())
    })?;
    Ok(Args {
        donor: need("--donor")?,
        key: need("--key")?,
        text: need("--text-file")?,
        out: need("--out")?,
        gpu,
    })
}
fn hash(path: &Path) -> Result<String, String> {
    let output = Command::new("sha256sum")
        .arg("--")
        .arg(path)
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!("cannot hash {}", path.display()));
    }
    let text = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
    // GNU sha256sum prefixes a backslash when escaping a filename.
    let h = text
        .trim_start_matches('\\')
        .split_whitespace()
        .next()
        .ok_or("missing SHA256")?;
    if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid SHA256 result".into());
    }
    Ok(h.to_owned())
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_all(bytes).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}
pub fn cmd(args: &[String]) -> Result<(), String> {
    if args == ["--help"] || args == ["encode", "--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    let a = parse(args)?;
    let mut bytes = Vec::new();
    File::open(&a.text)
        .map_err(|e| e.to_string())?
        .take(65537)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.is_empty() || bytes.len() > 65536 {
        return Err("text file must contain 1..65536 UTF-8 bytes".into());
    }
    let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
    let donor_sha = hash(&a.donor)?;
    let key_sha = hash(&a.key)?;
    let key = nextrocm_platos_key::RidgeKey::open(&a.key).map_err(|e| e.0)?;
    let donor = nextrocm_gguf::Gguf::open(&a.donor).map_err(|e| e.0)?;
    std::fs::create_dir(&a.out).map_err(|e| format!("new output directory: {e}"))?;
    nextrocm_engine_core::use_kind("llm");
    let gpu = nextrocm_engine_core::Gpu::open(a.gpu).map_err(|e| e.0)?;
    let start = Instant::now();
    let encoded = nextrocm_platos_key::encode_text(
        &gpu,
        &donor,
        &key,
        &text,
        nextrocm_platos_key::Sink::Disabled,
        &|| false,
        &mut |s| eprintln!("{s}"),
    )
    .map_err(|e| e.0)?;
    let seconds = start.elapsed().as_secs_f64();
    gpu.sync().map_err(|e| e.0)?;
    if hash(&a.donor)? != donor_sha || hash(&a.key)? != key_sha {
        return Err("donor/key changed during encoding".into());
    }
    if encoded.rows.len() != encoded.token_ids.len() * 5120
        || encoded.rows.iter().any(|x| !x.is_finite())
    {
        return Err("invalid conditioning output".into());
    }
    let raw: Vec<u8> = encoded.rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_new(&a.out.join("conditioning.f32"), &raw)?;
    write_new(
        &a.out.join("tokens.json"),
        &serde_json::to_vec(&encoded.token_ids).map_err(|e| e.to_string())?,
    )?;
    let report = serde_json::json!({"status":"ENCODED","scope":"H3-target conditioning artifact; not H3 generation or quality validation","shape":[encoded.token_ids.len(),5120],"dtype":"F32_LE","sink":"disabled","truncated":encoded.truncated,"seconds":seconds,"donor_sha256":donor_sha,"key_sha256":key_sha,"conditioning_sha256":hash(&a.out.join("conditioning.f32"))?});
    write_new(
        &a.out.join("report.json"),
        &serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
    )?;
    println!(
        "Encoded {} token rows in {:.3}s to {}",
        encoded.token_ids.len(),
        seconds,
        a.out.display()
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args() -> Vec<String> {
        [
            "encode",
            "--donor",
            "m",
            "--key",
            "k",
            "--text-file",
            "t",
            "--out",
            "o",
        ]
        .map(str::to_owned)
        .to_vec()
    }
    #[test]
    fn strict_arguments() {
        let a = args();
        assert_eq!(parse(&a).unwrap().gpu, 0);
        for extra in [
            vec!["--gpu", "-1"],
            vec!["--gpu", "x"],
            vec!["--key", "other"],
            vec!["--unknown", "v"],
            vec!["--gpu"],
        ] {
            let mut b = a.clone();
            b.extend(extra.into_iter().map(str::to_owned));
            assert!(parse(&b).is_err());
        }
        assert!(parse(&a[..7]).is_err());
    }
    #[test]
    fn never_overwrites_existing_output() {
        let p = std::env::temp_dir().join(format!("platos-create-new-{}", std::process::id()));
        std::fs::write(&p, b"keep").unwrap();
        assert!(write_new(&p, b"replace").is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"keep");
        std::fs::remove_file(p).unwrap();
    }
}
