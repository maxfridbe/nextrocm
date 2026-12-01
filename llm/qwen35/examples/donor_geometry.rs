//! CPU-only validation of all required donor tensor shapes and fused packed views.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let p = std::env::args().nth(1).ok_or("donor_geometry MODEL")?;
    let f = nextrocm_gguf::Gguf::open(std::path::Path::new(&p))?;
    let g = nextrocm_llm_qwen35::Geometry::read(&f)?;
    println!("geometry={g:?}\ncache512_bytes={}", g.cache_bytes(512)?);
    Ok(())
}
