//! The files the servers make, as the API reports them: size, SHA-256 (to check a download against), modified time.

use std::io::Read;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// A file's name, bytes, sha256 (hex) and mtime (unix seconds)
pub fn stat(p: &Path) -> Result<Value, String> {
    let meta = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a file", p.display()));
    }
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let sha: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64());
    Ok(
        json!({"name": p.file_name().map(|n| n.to_string_lossy().into_owned()), "bytes": meta.len(), "sha256": sha, "mtime": mtime.round()}),
    )
}

/// A plain file name (no directory, not hidden): what a delete or stat may name
pub fn plain(name: &str) -> Option<&str> {
    (!name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.starts_with('.')
        && name != "..")
        .then_some(name)
}

/// Maximum binary payload in one system.files.get answer (before base64).
pub const CHUNK: u64 = 16 << 20;

/// Read a bounded chunk; the first response carries the whole file's hash.
pub(crate) fn chunk(path: &Path, kind: &str, name: &str, content_type: &str, offset: u64, length: u64) -> Result<Value, (u16, String)> {
    use std::io::{Seek, SeekFrom};
    if !(1..=CHUNK).contains(&length) {
        return Err((400, "length: 1 through 16777216 bytes".into()));
    }
    let mut file = std::fs::File::open(path).map_err(|e| (404, e.to_string()))?;
    let meta = file.metadata().map_err(|e| (404, e.to_string()))?;
    if !meta.is_file() { return Err((404, "not a regular file".into())); }
    let size = meta.len();
    if offset > size { return Err((400, format!("offset {offset}: past the end ({size} bytes)"))); }
    let digest = if offset == 0 {
        let mut hash = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buffer).map_err(|e| (500, e.to_string()))?;
            if n == 0 { break; }
            hash.update(&buffer[..n]);
        }
        Some(format!("{:x}", hash.finalize()))
    } else { None };
    file.seek(SeekFrom::Start(offset)).map_err(|e| (500, e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(length).read_to_end(&mut bytes).map_err(|e| (500, e.to_string()))?;
    let len = bytes.len() as u64;
    Ok(json!({"kind":kind,"name":name,"size":size,"sha256":digest,"content_type":content_type,
        "offset":offset,"length":len,"data_base64":crate::http::base64(&bytes),"done":len >= size-offset}))
}
