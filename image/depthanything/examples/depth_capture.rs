use std::{path::PathBuf,fs,io::Read};
use sha2::{Digest,Sha256};
use nextrocm_engine_core::Gpu;
use nextrocm_image::Picture;
use nextrocm_image_depthanything::{DepthAnything,prep};
fn sha(p:&std::path::Path)->Result<String,Box<dyn std::error::Error>>{let mut f=fs::File::open(p)?;let mut h=Sha256::new();let mut b=[0u8;65536];loop{let n=f.read(&mut b)?;if n==0{break}h.update(&b[..n]);}Ok(format!("{:x}",h.finalize()))}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=std::env::args().skip(1).collect();if a.len()<3{return Err("MODEL NEW_OUT PICTURE...".into());}
 let model=PathBuf::from(&a[0]);let out=PathBuf::from(&a[1]);
 if sha(&model)?!="3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"{return Err("wrong Small checkpoint".into());}
 let exe=std::env::current_exe()?;let runtime=PathBuf::from(std::env::var("NEXTROCM_LIB")?);
 let mut pins=std::collections::BTreeMap::new();
 for p in [&model,&exe,&runtime].into_iter().cloned().chain(a[2..].iter().map(PathBuf::from)){pins.insert(p.clone(),sha(&p)?);}
 fs::create_dir(&out)?;
 nextrocm_engine_core::use_kind("image");let gpu=Gpu::open(0)?;let net=DepthAnything::load(&model,&gpu)?;
 let mut cases=Vec::new();let mut files=std::collections::BTreeMap::new();let mut stems=std::collections::BTreeSet::new();
 for input in &a[2..]{let path=PathBuf::from(input);let stem=path.file_stem().and_then(|s|s.to_str()).ok_or("invalid filename")?;
 if !stems.insert(stem.to_string()){return Err("duplicate stems".into());}
 let picture=Picture::decode(&fs::read(&path)?)?.rgb();let (data,w,h,t)=net.raw(&picture)?;
 let (repeat,rw,rh,_)=net.raw(&picture)?;
 if (w,h)!=(rw,rh)||data.len()!=repeat.len()||!data.iter().zip(&repeat).all(|(x,y)|x.to_bits()==y.to_bits()){return Err("repeat mismatch".into());}
 let (px,iw,ih)=prep::prepare(&picture);if (w,h)!=(iw,ih){return Err("input shape changed".into());}
 for (name,v) in [(format!("{stem}.input.{w}x{h}.f32"),px),(format!("{stem}.{w}x{h}.f32"),data)]{if !v.iter().all(|x|x.is_finite()){return Err("nonfinite output".into());}let bytes:Vec<u8>=v.iter().flat_map(|x|x.to_le_bytes()).collect();fs::write(out.join(&name),bytes)?;files.insert(name.clone(),sha(&out.join(name))?);}
 cases.push(serde_json::json!({"stem":stem,"width":w,"height":h,"network_seconds":t.network,"prepare_seconds":t.prepare,"repeat_bits":true}));
 }
 drop(net);gpu.sync()?;
 let lib=nextrocm_engine_core::api()?;let p=lib.symbol("nr_allocation_stats");if p.is_null(){return Err("missing allocation stats".into());}
 let stats:unsafe extern "C" fn(*mut std::ffi::c_void,*mut u64,*mut u64)->i32=unsafe{std::mem::transmute(p)};
 let(mut live,mut peak)=(0,0);if unsafe{stats(gpu.raw(),&mut live,&mut peak)}!=0||live!=0||peak>=8_000_000_000{return Err("allocation/drop gate".into());}
 for(p,h) in &pins{if &sha(p)?!=h{return Err("input changed".into());}}
 fs::write(out.join("report.json"),serde_json::to_vec_pretty(&serde_json::json!({"status":"CAPTURE_COMPLETE","numeric_pass":false,"cases":cases,"files":files,"inputs":pins,"tracked_live":live,"tracked_peak":peak}))?)?;Ok(())
}
