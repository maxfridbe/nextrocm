//! Admission for the fixed Small graph; all temporaries remain live in its monotonic arena.
use nextrocm_engine_core::{Error,Result};
use nextrocm_gguf::safetensors::SafeTensors;
pub const RESERVE:usize=1<<30;
pub const LIMIT:usize=8_000_000_000;
pub fn workspace(w:usize,h:usize)->Result<usize>{
 if w==0||h==0||w%14!=0||h%14!=0{return Err(Error("depth dimensions must be positive multiples of 14".into()));}
 let np=(w/14).checked_mul(h/14).filter(|&n|n<4096).ok_or_else(||Error("depth attention exceeds 4096 tokens".into()))?;
 let mut total=0usize;
 let mut add=|n:usize|{ total+= (n*4).next_multiple_of(256); };
 let (gh,gw)=(h/14,w/14);let s=np+1;
 add(w*h*3);add(s*384);add(np*588);
 for c in [384,1152,384,384,1536,384,384,384,384]{add(s*c);}
 let mut levels=Vec::new();
 for (i,c) in [48,96,192,384].into_iter().enumerate(){
 add(np*c);
 let (lh,lw)=match i {0|1=>{let f=if i==0{4}else{2};add(np*c*f*f);add(np*c);add(np*c*f*f);(gh*f,gw*f)},2=>(gh,gw),_=>{let z=((gh+1)/2,(gw+1)/2);add(z.0*z.1*c);z}};
 add(lh*lw*64);levels.push((lh,lw));
 }
 for j in 0..4 {let (lh,lw)=levels[3-j];let rcus=if j==0{1}else{2};for _ in 0..rcus*3{add(lh*lw*64);}
 let (th,tw)=if j<3{levels[2-j]}else{(lh*2,lw*2)};add(th*tw*64);add(th*tw*64);}
 add(gh*8*gw*8*32);add(w*h*32);add(w*h*32);add(w*h);
 Ok(total)
}
/// Validate every graph-read weight before any GPU allocation; unreferenced checkpoint tensors stay on disk.
pub fn checkpoint(st:&SafeTensors)->Result<usize>{
 let mut used=std::collections::BTreeSet::new();let mut bytes=0usize;
 let mut need=|name:String,shape:Vec<u64>|->Result<()>{
 let t=st.need(&name).map_err(|e|Error(e.0))?;
 if t.shape!=shape||t.dtype!="F32"||t.bytes!=shape.iter().product::<u64>()*4{return Err(Error(format!("depth checkpoint shape/dtype mismatch: {name}")));}
 if used.insert(name){bytes+=t.bytes as usize;} Ok(())};
 need("backbone.embeddings.patch_embeddings.projection.weight".into(),vec![384,3,14,14])?;
 need("backbone.embeddings.patch_embeddings.projection.bias".into(),vec![384])?;
 need("backbone.embeddings.cls_token".into(),vec![1,1,384])?;
 need("backbone.embeddings.position_embeddings".into(),vec![1,1370,384])?;
 for i in 0..12 {let p=format!("backbone.encoder.layer.{i}");
 for n in ["norm1.weight","norm1.bias","norm2.weight","norm2.bias","layer_scale1.lambda1","layer_scale2.lambda1"]{need(format!("{p}.{n}"),vec![384])?;}
 for n in ["attention.attention.query","attention.attention.key","attention.attention.value","attention.output.dense"]{need(format!("{p}.{n}.weight"),vec![384,384])?;need(format!("{p}.{n}.bias"),vec![384])?;}
 for (n,o,k) in [("mlp.fc1",1536,384),("mlp.fc2",384,1536)] {need(format!("{p}.{n}.weight"),vec![o,k])?;need(format!("{p}.{n}.bias"),vec![o])?;}}
 for n in ["weight","bias"]{need(format!("backbone.layernorm.{n}"),vec![384])?;}
 for (i,c) in [48,96,192,384].into_iter().enumerate(){let p=format!("neck.reassemble_stage.layers.{i}");
 need(format!("{p}.projection.weight"),vec![c,384,1,1])?;need(format!("{p}.projection.bias"),vec![c])?;
 if i!=2 {let f=if i==0{4}else if i==1{2}else{3};need(format!("{p}.resize.weight"),vec![c,c,f,f])?;need(format!("{p}.resize.bias"),vec![c])?;}
 need(format!("neck.convs.{i}.weight"),vec![64,c,3,3])?;
 for r in 1..=2{for conv in 1..=2{let p=format!("neck.fusion_stage.layers.{i}.residual_layer{r}.convolution{conv}");need(format!("{p}.weight"),vec![64,64,3,3])?;need(format!("{p}.bias"),vec![64])?;}}
 need(format!("neck.fusion_stage.layers.{i}.projection.weight"),vec![64,64,1,1])?;need(format!("neck.fusion_stage.layers.{i}.projection.bias"),vec![64])?;
 }
 for (name,o,k,s) in [("conv1",32,64,3),("conv2",32,32,3),("conv3",1,32,1)] {need(format!("head.{name}.weight"),vec![o,k,s,s])?;need(format!("head.{name}.bias"),vec![o])?;}
 // Optional upstream loader branches must not admit unvalidated bias/resize tensors.
 for name in (0..4).map(|i|format!("neck.convs.{i}.bias")).chain(["neck.reassemble_stage.layers.2.resize.weight".into(),"neck.reassemble_stage.layers.2.resize.bias".into()]) {
 if st.tensor(&name).is_some(){return Err(Error(format!("unexpected Small tensor: {name}")));}
 }
 if st.tensor("backbone.encoder.layer.12.norm1.weight").is_some(){return Err(Error("only Small's 12 layers supported".into()));}
 Ok(bytes)
}
#[cfg(test)]mod tests{use super::*;#[test]fn shapes_and_bound(){assert!(workspace(0,518).is_err());assert!(workspace(518,517).is_err());assert!(workspace(14*4096,14).is_err());for (w,h) in [(518,518),(686,518),(924,518),(518,924),(14,14),(14*4095,14)]{let n=workspace(w,h).unwrap();assert!(n>0&&n<2_000_000_000);}}}
