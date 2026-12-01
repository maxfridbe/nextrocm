use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TokenOutput {
    None,
    Hidden,
    Logits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassOutput {
    Logits(usize),
    Hidden,
}
impl PassOutput {
    pub(super) fn valid(self, tokens: usize, max_verify: usize) -> bool {
        match self {
            Self::Hidden => tokens > 0,
            Self::Logits(n) => n <= tokens && n <= max_verify,
        }
    }
    pub(super) fn logit_rows(self) -> usize {
        match self {
            Self::Hidden => 0,
            Self::Logits(n) => n,
        }
    }
    pub(super) fn row(self, index: usize, tokens: usize) -> TokenOutput {
        match self {
            Self::Hidden => TokenOutput::Hidden,
            Self::Logits(n) if index >= tokens - n => TokenOutput::Logits,
            Self::Logits(_) => TokenOutput::None,
        }
    }
}

impl Qwen35 {
    pub fn geometry(&self) -> &Geometry {
        &self.geom
    }

    /// Encode at most `Engine::prefill_chunk()` tokens without the vocabulary head.
    /// Taps emit one width-sized row per callback: `inp_embd`, `l_out-N`, and
    /// `result_norm` for every token. Rows of each named tap are in token order;
    /// scalar and layer-major passes need not interleave different tap names alike.
    /// Buffers are borrowed scratch and must be consumed/copied within the callback.
    /// Callback errors poison the session, as in ordinary forward passes; reset or
    /// restore before reuse. No hidden rows are retained by the model itself.
    pub fn hidden_rows(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<()> {
        self.pass_rows(s, tokens, PassOutput::Hidden, tap)
            .map(|_| ())
    }

    pub(super) fn pass_rows(
        &self,
        s: &mut Session,
        tokens: &[u32],
        output: PassOutput,
        tap: Tap,
    ) -> Result<Vec<Vec<f32>>> {
        self.validate_pass(s, tokens)?;
        if tokens.len() > self.chunk || !output.valid(tokens.len(), self.max_verify()) {
            return Err(error("invalid Qwen35 pass/row count"));
        }
        if tokens.len() > 1 {
            return self.batch_pass(s, tokens, output, tap);
        }
        let a = self
            .scratch
            .lock()
            .map_err(|_| error("Qwen35 scratch lock poisoned"))?;
        let s = self.sess_mut(s)?;
        let start = s.pos;
        s.last = None;
        s.poisoned = true;
        s.snapshot()?;
        let mut out = Vec::with_capacity(output.logit_rows());
        for (i, t) in tokens.iter().enumerate() {
            match self
                .token(s, *t, &a, tap, output.row(i, tokens.len()))
                .and_then(|row| {
                    if output == hidden::PassOutput::Hidden {
                        self.gpu.sync()?;
                    }
                    Ok(row)
                }) {
                Ok(row) => {
                    if output.row(i, tokens.len()) == hidden::TokenOutput::Logits {
                        out.push(row);
                    }
                }
                Err(e) => {
                    let _ = self.gpu.sync();
                    s.pos = start;
                    s.poisoned = true;
                    return Err(e);
                }
            }
        }
        s.poisoned = false;
        s.last = Some(start);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{PassOutput, TokenOutput};

    #[test]
    fn headless_rows_do_not_inherit_single_logit_limit() {
        for n in [1, 2, 8, 31, 32, 63, 64] {
            assert!(PassOutput::Hidden.valid(n, 1));
            assert_eq!(PassOutput::Hidden.logit_rows(), 0);
            assert_eq!(
                (0..n)
                    .map(|i| PassOutput::Hidden.row(i, n))
                    .collect::<Vec<_>>(),
                vec![TokenOutput::Hidden; n]
            );
        }
        assert!(!PassOutput::Hidden.valid(0, 1));
    }

    #[test]
    fn ordinary_forward_keeps_last_row_only_and_rejects_extra_logits() {
        for n in [1, 2, 8, 32, 64] {
            for requested in [0, 1] {
                let mode = PassOutput::Logits(requested);
                assert!(mode.valid(n, 1));
                let rows: Vec<_> = (0..n).map(|i| mode.row(i, n)).collect();
                let mut expected = vec![TokenOutput::None; n];
                if requested == 1 {
                    expected[n - 1] = TokenOutput::Logits;
                }
                assert_eq!(rows, expected);
                assert_eq!(mode.logit_rows(), requested);
            }
            assert!(!PassOutput::Logits(2).valid(n, 1));
            assert!(!PassOutput::Logits(usize::MAX).valid(n, 1));
        }
    }
}
