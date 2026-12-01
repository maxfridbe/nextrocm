#[path="../src/plan.rs"]mod plan;
fn main()->Result<(),Box<dyn std::error::Error>>{
 let p=std::env::args().nth(1).ok_or("MODEL")?;
 let st=nextrocm_gguf::safetensors::SafeTensors::open(std::path::Path::new(&p))?;
 let bytes=plan::checkpoint(&st)?;
 let mut negatives=0;
 for name in ["neck.convs.0.bias","neck.convs.3.bias","neck.reassemble_stage.layers.2.resize.weight","neck.reassemble_stage.layers.2.resize.bias"] {
 let mut ts=st.tensors.clone();ts.push(nextrocm_gguf::safetensors::StTensor{name:name.into(),dtype:"F32".into(),shape:vec![1],offset:0,bytes:4});
 let bad=nextrocm_gguf::safetensors::SafeTensors::from_tensors(std::path::Path::new(&p),ts)?;
 if plan::checkpoint(&bad).is_ok(){return Err("unexpected optional tensor accepted".into());}negatives+=1;
 }
 for (name,dtype,shape) in [("backbone.encoder.layer.0.attention.attention.query.weight","F16",vec![384,384]),("head.conv3.bias","F32",vec![2])] {
 let mut ts=st.tensors.clone();let t=ts.iter_mut().find(|t|t.name==name).ok_or("missing test tensor")?;t.dtype=dtype.into();t.shape=shape;
 let bad=nextrocm_gguf::safetensors::SafeTensors::from_tensors(std::path::Path::new(&p),ts)?;
 if plan::checkpoint(&bad).is_ok(){return Err("bad shape/dtype accepted".into());}negatives+=1;
 }

 let sizes:Vec<_>=[(518,518),(686,518),(924,518),(518,924)].into_iter().map(|(w,h)|{
 let arena=plan::workspace(w,h).unwrap();serde_json::json!({"width":w,"height":h,"arena_bytes":arena,"conservative_admission":bytes+(64<<20)+arena+((w/14*h/14+1)*384*4)*2+4096*4+plan::RESERVE})}).collect();
 println!("{}",serde_json::json!({"status":"CPU_SHAPE_VALID","negative_cases":negatives,"tensor_count":st.tensors.len(),"validated_payload_bytes":bytes,"sizes":sizes,"device_limit":plan::LIMIT}));Ok(())
}
