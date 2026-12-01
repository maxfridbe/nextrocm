//! Depth's F32 subset of the existing HIP speech ABI; no unused diffusion exports.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]
use std::{ffi::{c_void,c_int},sync::Arc};
use nextrocm_engine_core::{Gpu,Result,Error};
type P=*const c_void; type M=*mut c_void;
#[derive(Clone,Copy)] #[repr(i32)] pub enum Dt { F32=0 }
struct Api {
    linear: unsafe extern "C" fn(M, P, c_int, i64, i64, P, i64, *const f32, M, c_int) -> c_int,
    layer_norm: unsafe extern "C" fn(M, P, c_int, i64, i64, *const f32, *const f32, f32, M, c_int) -> c_int,
    gelu: unsafe extern "C" fn(M, M, c_int, i64, c_int) -> c_int,
    gate_add: unsafe extern "C" fn(M, M, c_int, i64, i64, P, c_int, *const i32, *const f32) -> c_int,
    attention: unsafe extern "C" fn(M, P, P, P, c_int, i64, i64, i64, i64, M, c_int) -> c_int,
}
// SAFETY: pointers name immutable functions in process-lifetime native libraries.
unsafe impl Send for Api {} unsafe impl Sync for Api {}
pub struct Nsd { gpu:Arc<Gpu>, k:&'static Api, ctx:M }
// SAFETY: the parent Net mutex serializes all uses of this GPU stream context.
unsafe impl Send for Nsd {}
impl Nsd {
pub fn new(gpu:&Arc<Gpu>)->Result<Self>{
 static API:nextrocm_engine_core::bindings::PerGpu<Api>=nextrocm_engine_core::bindings::PerGpu::new();
 let k=API.get_or_init(gpu.index,||{
 let lib=nextrocm_engine_core::bindings::Library::new("depth-anything-v2",gpu).map_err(|e|e.0)?;
 macro_rules! sym { ($name:literal)=>{{let p=lib.symbol($name);if p.is_null(){return Err(format!("missing {}",$name));}
 // SAFETY: signatures are those of the existing speech.hip exports.
 unsafe { std::mem::transmute::<*mut c_void,_>(p) } }}; }
 Ok(Api{linear:sym!("nsd_linear"),layer_norm:sym!("nsd_layer_norm"),gelu:sym!("nsd_gelu"),gate_add:sym!("nsd_gate_add"),attention:sym!("nsd_attention")})
 }).as_ref().map_err(|e|Error(e.clone()))?;
 Ok(Self{gpu:gpu.clone(),k,ctx:gpu.raw()})
}
fn ok(&self,rc:c_int,what:&str)->Result<()> {if rc==0{Ok(())}else{Err(Error(format!("{what}: {}",nextrocm_engine_core::api()?.error())))}}
pub fn raw(&self)->M{self.gpu.raw()}
    pub fn linear(&self, x: P, dt: Dt, m: usize, k: usize, w: P, n: usize, bias: P, out: M, out_dt: Dt) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        self.ok(unsafe { (self.k.linear)(self.ctx, x, dt as c_int, m as i64, k as i64, w, n as i64, bias.cast(), out, out_dt as c_int) }, "linear")
    }
    pub fn layer_norm(&self, x: P, x_dt: Dt, m: usize, c: usize, weight: P, bias: P, eps: f32, out: M, out_dt: Dt) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        self.ok(unsafe { (self.k.layer_norm)(self.ctx, x, x_dt as c_int, m as i64, c as i64, weight.cast(), bias.cast(), eps, out, out_dt as c_int) }, "layer norm")
    }
    pub fn gelu(&self, x: M, dt: Dt, n: usize, tanh: bool) -> Result<()> {
        // SAFETY: x holds n values.
        self.ok(unsafe { (self.k.gelu)(self.ctx, x, dt as c_int, n as i64, tanh as c_int) }, "gelu")
    }
    pub fn gate_add(&self, x: M, x_dt: Dt, m: usize, c: usize, other: P, other_dt: Dt, rows: P, gate: P) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        self.ok(unsafe { (self.k.gate_add)(self.ctx, x, x_dt as c_int, m as i64, c as i64, other, other_dt as c_int, rows.cast(), gate.cast()) }, "gated add")
    }
    pub fn attention(&self, q: P, k: P, v: P, dt: Dt, s: usize, h: usize, d: usize, stride: usize, out: M, out_dt: Dt) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        self.ok(unsafe { (self.k.attention)(self.ctx, q, k, v, dt as c_int, s as i64, h as i64, d as i64, stride as i64, out, out_dt as c_int) }, "attention")
    }
}
