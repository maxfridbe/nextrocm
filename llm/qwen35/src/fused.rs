//! Checked packed-row views of llama.cpp's Qwen3.5 shared-input concatenations.
//! Authority: ggml-org/llama.cpp 94524527648367390024e2b48d29cd7b1dd417db,
//! conversion/qwen.py _SHARED_INPUT_MERGES/_merge_shared_input, and
//! src/models/qwen35.cpp build_qkvz + beta_alpha views. These concatenate
//! [QKV, Z] and [beta, alpha] along output rows, after any V-head reordering.
//! No dequantization, row permutation or arithmetic occurs here.
use super::{error, geometry::validate_tensor, Geometry, Result};
use nextrocm_gguf::{Gguf, Tensor};

pub(super) fn resolve(f: &Gguf, g: &Geometry, name: &str, shape: &[u64]) -> Result<Tensor> {
    let group = name
        .strip_prefix("blk.")
        .and_then(|n| n.split_once('.'))
        .and_then(|(l, suffix)| l.parse::<usize>().ok().map(|l| (l, suffix)))
        .filter(|(l, _)| *l < g.layers && !g.full(*l))
        .and_then(|(l, suffix)| {
            let (fused, parts, first_rows, second_rows, second) = match suffix {
                "attn_qkv.weight" => (
                    "attn_qkv_gate.weight",
                    ["attn_qkv.weight", "attn_gate.weight"],
                    g.channels(),
                    g.inner(),
                    false,
                ),
                "attn_gate.weight" => (
                    "attn_qkv_gate.weight",
                    ["attn_qkv.weight", "attn_gate.weight"],
                    g.channels(),
                    g.inner(),
                    true,
                ),
                "ssm_beta.weight" => (
                    "ssm_beta_alpha.weight",
                    ["ssm_beta.weight", "ssm_alpha.weight"],
                    g.v_heads,
                    g.v_heads,
                    false,
                ),
                "ssm_alpha.weight" => (
                    "ssm_beta_alpha.weight",
                    ["ssm_beta.weight", "ssm_alpha.weight"],
                    g.v_heads,
                    g.v_heads,
                    true,
                ),
                _ => return None,
            };
            Some((l, fused, parts, first_rows, second_rows, second))
        });
    if let Some((l, fused, parts, first_rows, second_rows, second)) = group {
        if let Some(parent) = f.tensor(&format!("blk.{l}.{fused}")) {
            if parts
                .iter()
                .any(|p| f.tensor(&format!("blk.{l}.{p}")).is_some())
            {
                return Err(error(format!(
                    "ambiguous fused and separate tensors in blk.{l}.{fused}"
                )));
            }
            let total = first_rows
                .checked_add(second_rows)
                .ok_or_else(|| error("fused row overflow"))?;
            validate_tensor(parent, &[total as u64, g.width as u64])?;
            let row_bytes = parent
                .ty
                .bytes(g.width as u64)
                .ok_or_else(|| error("unaligned fused row"))?;
            let start = if second { first_rows } else { 0 } as u64;
            let rows = if second { second_rows } else { first_rows } as u64;
            let skip = start
                .checked_mul(row_bytes)
                .ok_or_else(|| error("fused offset overflow"))?;
            let bytes = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| error("fused extent overflow"))?;
            if skip.checked_add(bytes).is_none_or(|v| v > parent.bytes) {
                return Err(error("fused view outside parent"));
            }
            let parent_end = parent
                .offset
                .checked_add(parent.bytes)
                .ok_or_else(|| error("fused file extent overflow"))?;
            let offset = parent
                .offset
                .checked_add(skip)
                .ok_or_else(|| error("fused file offset overflow"))?;
            if offset.checked_add(bytes).is_none_or(|end| end > parent_end) {
                return Err(error("fused absolute extent overflow"));
            }
            let mut view = parent.clone();
            view.name = name.into();
            view.shape = vec![rows, g.width as u64];
            view.offset = offset;
            view.bytes = bytes;
            validate_tensor(&view, shape)?;
            return Ok(view);
        }
    }
    let t = f
        .tensor(name)
        .ok_or_else(|| error(format!("missing {name}")))?;
    validate_tensor(t, shape)?;
    Ok(t.clone())
}
