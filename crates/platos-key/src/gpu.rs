//! Existing Qwen35 F32 matvec and axpy; no new kernels or library selection policy.
use crate::{RidgeKey, DONOR_WIDTH, MAX_TOKENS, TARGET_WIDTH};
use nextrocm_engine_core::{bindings::Library, DevBuf, Error, Gpu, Result};
use std::{ffi::c_void, sync::Arc};
type Mv = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32, i32, *mut f32, *mut f32) -> i32;
type Axpy = unsafe extern "C" fn(*mut c_void, *mut f32, *mut f32, i32, f32) -> i32;
/// Owned immutable weights and exclusive reusable scratch on one GPU.
pub struct Projector {
    gpu: Arc<Gpu>,
    w: DevBuf,
    bias: DevBuf,
    x: DevBuf,
    y: DevBuf,
    mv: Mv,
    axpy: Axpy,
}
impl Projector {
    pub const DEVICE_BYTES: usize =
        (DONOR_WIDTH * TARGET_WIDTH + DONOR_WIDTH + 2 * TARGET_WIDTH) * 4;
    pub fn new(key: &RidgeKey, gpu: &Arc<Gpu>) -> Result<Self> {
        let library = Library::new("qwen35", gpu)?;
        let mv = library.symbol("nq35_mv");
        let axpy = library.symbol("nq35_axpy");
        if mv.is_null() || axpy.is_null() {
            return Err(Error("missing Qwen35 projection symbols".into()));
        }
        let (_, free) = gpu.memory()?;
        if free.is_none_or(|f| f < Self::DEVICE_BYTES as u64 + 256 * 1024 * 1024) {
            return Err(Error(
                "insufficient known free memory for key projection plus 256MiB reserve".into(),
            ));
        }
        // SAFETY: named symbols use the existing Qwen35 ABI; Library handles live for the process.
        let (mv, axpy) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Mv>(mv),
                std::mem::transmute::<*mut c_void, Axpy>(axpy),
            )
        };
        let w = DevBuf::new(gpu, key.weights.len() * 4)?;
        let bias = DevBuf::new(gpu, TARGET_WIDTH * 4)?;
        let x = DevBuf::new(gpu, DONOR_WIDTH * 4)?;
        let y = DevBuf::new(gpu, TARGET_WIDTH * 4)?;
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        w.write(0, &bytes(&key.weights))?;
        bias.write(0, &bytes(&key.bias))?;
        Ok(Self {
            gpu: gpu.clone(),
            w,
            bias,
            x,
            y,
            mv,
            axpy,
        })
    }
    /// One F32 matvec then original axpy bias per row; sink injection is not implicit.
    pub fn project(&mut self, rows: &[f32]) -> Result<Vec<f32>> {
        self.project_until(rows, &|| false)
    }
    /// Cancellation is checked between bounded row launches and after readback.
    pub fn project_until(
        &mut self,
        rows: &[f32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        if rows.is_empty()
            || rows.len() % DONOR_WIDTH != 0
            || rows.len() / DONOR_WIDTH > MAX_TOKENS
            || rows.iter().any(|v| !v.is_finite())
        {
            return Err(Error("invalid projection rows".into()));
        }
        let result = (|| {
            let mut out = Vec::with_capacity(rows.len() / DONOR_WIDTH * TARGET_WIDTH);
            for row in rows.chunks_exact(DONOR_WIDTH) {
                if cancelled() {
                    return Err(Error("projection cancelled".into()));
                }
                let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
                self.x.write(0, &bytes)?;
                // SAFETY: all fixed checked extents are owned on the same GPU, input/output disjoint;
                // mutable receiver prevents scratch reuse until synchronized readback completes.
                let mv = unsafe {
                    (self.mv)(
                        self.gpu.raw(),
                        self.w.ptr(),
                        0,
                        TARGET_WIDTH as i32,
                        DONOR_WIDTH as i32,
                        self.x.ptr().cast(),
                        self.y.ptr().cast(),
                    )
                };
                if mv != 0 {
                    return Err(Error(format!("Qwen35 key matvec failed: {mv}")));
                }
                // SAFETY: bias/y each TARGET_WIDTH F32 values on the same GPU and same ordered queue.
                let add = unsafe {
                    (self.axpy)(
                        self.gpu.raw(),
                        self.y.ptr().cast(),
                        self.bias.ptr().cast(),
                        TARGET_WIDTH as i32,
                        1.0,
                    )
                };
                if add != 0 {
                    return Err(Error(format!("Qwen35 key bias failed: {add}")));
                }
                self.gpu.sync()?;
                let row = self.y.to_f32()?;
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(Error("non-finite projected row".into()));
                }
                if cancelled() {
                    return Err(Error("projection cancelled".into()));
                }
                out.extend(row);
            }
            Ok(out)
        })();
        if result.is_err() {
            let _ = self.gpu.sync();
        }
        result
    }
}
impl Drop for Projector {
    fn drop(&mut self) {
        let _ = self.gpu.sync();
    }
}
