#[allow(
    dead_code,
    reason = "retained as general-purpose box-constrained global optimizer"
)]
pub mod adc_direct;
#[allow(
    dead_code,
    reason = "retained as general-purpose box-constrained global optimizer"
)]
pub mod direct;
pub mod frank_wolfe;

/// Controls how the sufficient-improvement parameter `epsilon` is scaled.
#[allow(
    dead_code,
    reason = "used by direct and adc_direct global optimizers"
)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EpsilonScaling {
    /// Original DIRECT scaling: `fmin - epsilon * |fmin|` (Jones et al. 1993, Eq. 4).
    #[default]
    FMin,
    /// Strongly homogeneous scaling: `fmin - epsilon * (fmedian - fmin)` (Finkel & Kelley 2006, Eq. 5).
    /// Invariant to additive and positive multiplicative scaling of the objective, and avoids
    /// vanishing when `fmin` is near zero.
    Median,
}

impl EpsilonScaling {
    /// Computes the scale factor for the sufficient-improvement term `epsilon * scale`.
    fn scale(self, fmin: f64, sampled_values: &mut [f64]) -> f64 {
        match self {
            Self::FMin => fmin.abs(),
            Self::Median => {
                let len = sampled_values.len();
                let (lower, &mut hi, _) =
                    sampled_values.select_nth_unstable_by(len / 2, f64::total_cmp);
                let median = if len % 2 == 1 {
                    hi
                } else {
                    let lo = lower
                        .iter()
                        .copied()
                        .max_by(f64::total_cmp)
                        .expect("even non-zero length implies non-empty lower half");
                    let m = f64::midpoint(lo, hi);
                    if m.is_nan() { f64::INFINITY } else { m }
                };
                if median.is_finite() {
                    (median - fmin).max(0.)
                } else {
                    fmin.abs()
                }
            }
        }
    }
}
