//! CPU-only strict key loading/folding; no donor inference or GPU access.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 2 {
        return Err("usage: inspect KEY".into());
    }
    let key = nextrocm_platos_key::RidgeKey::open(std::path::Path::new(&a[1]))?;
    println!("ridge donor=Qwen3.5-0.8B tap=result_norm width=1024 target=H3-layer50-unnormalized/5120 weights={} bias={}",key.weights().len(),key.bias().len());
    Ok(())
}
