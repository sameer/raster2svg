use ndarray::{Array1, ArrayView1};

/// Optimal forward finite-difference step `sqrt(f64::EPSILON) = 2^-26`,
/// balancing O(h) truncation error against O(eps / h) cancellation error.
pub const DEFAULT_STEP: f64 = 1. / (1_u64 << ((f64::MANTISSA_DIGITS - 1) / 2)) as f64;
/// Default Frank-Wolfe duality gap tolerance.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;
/// Default maximum number of Frank-Wolfe iterations.
pub const DEFAULT_MAX_ITERATIONS: usize = 100;

/// A vertex of the sub-simplex `{ w in R^N : w_i >= 0, sum(w) <= 1 }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Vertex {
    /// The origin `0`, representing the slack `1 - sum(w)`.
    Origin,
    /// Standard basis vector `e_i`.
    Basis(usize),
}

impl Vertex {
    fn all(dimensions: usize) -> impl Iterator<Item = Self> {
        std::iter::once(Self::Origin).chain((0..dimensions).map(Self::Basis))
    }

    fn weight_in(self, weights: &Array1<f64>, slack: f64) -> f64 {
        match self {
            Self::Origin => slack,
            Self::Basis(i) => weights[i],
        }
    }
}

/// A feasible Away-Step Frank-Wolfe direction from the current iterate `w`.
#[derive(Debug, Clone, Copy)]
enum Step {
    /// Forward step toward `vertex`: `(1 - gamma) * w + gamma * vertex`, `gamma in [0, 1]`.
    Forward(Vertex),
    /// Away step from an active `vertex`: `(1 + gamma) * w - gamma * vertex`,
    /// `gamma in [0, max_gamma]` where `max_gamma = alpha / (1 - alpha)`.
    Away { vertex: Vertex, max_gamma: f64 },
}

impl Step {
    fn max_gamma(self) -> f64 {
        match self {
            Self::Forward(_) => 1.,
            Self::Away { max_gamma, .. } => max_gamma,
        }
    }

    /// Writes the candidate point at `gamma` into `out` without allocating.
    fn write_at(self, weights: &Array1<f64>, gamma: f64, out: &mut Array1<f64>) {
        match self {
            Self::Forward(vertex) => {
                let keep = 1. - gamma;
                for (o, &w) in out.iter_mut().zip(weights.iter()) {
                    *o = keep * w;
                }
                if let Vertex::Basis(i) = vertex {
                    out[i] += gamma;
                }
            }
            Self::Away { vertex, .. } => {
                let scale = 1. + gamma;
                for (o, &w) in out.iter_mut().zip(weights.iter()) {
                    *o = scale * w;
                }
                if let Vertex::Basis(i) = vertex {
                    out[i] = (out[i] - gamma).max(0.);
                }
            }
        }
    }

    /// Updates `weights` in place, enforcing exact boundary zeros on full/drop steps.
    fn commit(self, weights: &mut Array1<f64>, gamma: f64, at_boundary: bool) {
        match self {
            Self::Forward(vertex) if at_boundary => {
                weights.fill(0.);
                if let Vertex::Basis(i) = vertex {
                    weights[i] = 1.;
                }
            }
            Self::Forward(vertex) => {
                weights.mapv_inplace(|w| (1. - gamma) * w);
                if let Vertex::Basis(i) = vertex {
                    weights[i] += gamma;
                }
            }
            Self::Away { vertex, .. } => {
                weights.mapv_inplace(|w| (1. + gamma) * w);
                if let Vertex::Basis(i) = vertex {
                    weights[i] = if at_boundary {
                        0.
                    } else {
                        (weights[i] - gamma).max(0.)
                    };
                } else if at_boundary {
                    let sum = weights.sum();
                    if sum > 0. {
                        weights.mapv_inplace(|w| w / sum);
                    }
                }
            }
        }
    }
}

struct LineSearchResult {
    gamma: f64,
    value: f64,
    at_boundary: bool,
}

/// Away-Step Frank-Wolfe optimizer over the sub-simplex
/// `{ w in R^N : w_i >= 0, sum(w) <= 1 }`.
///
/// The slack `1 - sum(w)` corresponds to the origin vertex `0`, so the feasible
/// region is the convex hull of `{0, e_0, ..., e_{N-1}}`. Starting from the best
/// single-vertex ray and adding or dropping one vertex per iteration naturally
/// produces sparse solutions.
pub struct FrankWolfe<F> {
    pub function: F,
    pub dimensions: usize,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub step: f64,
}

impl<F> FrankWolfe<F>
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    fn eval(&self, weights: ArrayView1<f64>) -> f64 {
        let value = (self.function)(weights);
        if value.is_nan() { f64::INFINITY } else { value }
    }

    fn eval_step(
        &self,
        weights: &Array1<f64>,
        step: Step,
        gamma: f64,
        scratch: &mut Array1<f64>,
    ) -> f64 {
        step.write_at(weights, gamma, scratch);
        self.eval(scratch.view())
    }

    pub fn run(&self) -> (Array1<f64>, f64) {
        assert!(self.dimensions > 0, "dimensions must be positive");

        let mut scratch = Array1::zeros(self.dimensions);
        let (mut weights, mut f_cur) = self.initialize(&mut scratch);

        for _ in 0..self.max_iterations {
            let Some(step) = self.select_step(&weights, f_cur, &mut scratch) else {
                break;
            };
            let result = self.line_search(&weights, f_cur, step, &mut scratch);
            if result.value >= f_cur {
                break;
            }
            step.commit(&mut weights, result.gamma, result.at_boundary);
            f_cur = result.value;
        }

        (weights, f_cur)
    }

    /// Initializes at the best point along any single-vertex ray `t * e_i` (`t in [0, 1]`).
    /// This tests `0`, every `e_i`, and every 1-vertex + slack mix, avoiding boundary
    /// singularities at `0` while favoring clean 1-vertex solutions.
    fn initialize(&self, scratch: &mut Array1<f64>) -> (Array1<f64>, f64) {
        let origin = Array1::zeros(self.dimensions);
        let f_origin = self.eval(origin.view());
        let mut best_weights = origin.clone();
        let mut best_f = f_origin;

        for i in 0..self.dimensions {
            let result =
                self.line_search(&origin, f_origin, Step::Forward(Vertex::Basis(i)), scratch);
            if result.value < best_f {
                best_f = result.value;
                best_weights.fill(0.);
                if let Some(slot) = best_weights.get_mut(i) {
                    *slot = result.gamma;
                }
            }
        }

        (best_weights, best_f)
    }

    /// Evaluates feasible one-sided directional derivatives toward every vertex and
    /// returns the steepest forward or away step, or `None` if within `self.tolerance`.
    fn select_step(
        &self,
        weights: &Array1<f64>,
        f_cur: f64,
        scratch: &mut Array1<f64>,
    ) -> Option<Step> {
        let active_eps = (self.dimensions as f64) * f64::EPSILON;
        let slack = (1. - weights.sum()).max(0.);
        let mut best_fw: Option<(Vertex, f64)> = None;
        let mut best_away: Option<(Vertex, f64, f64)> = None;

        for vertex in Vertex::all(self.dimensions) {
            let alpha = vertex.weight_in(weights, slack);
            let dir_deriv = if alpha >= 1. - active_eps {
                0.
            } else {
                let f_step = self.eval_step(weights, Step::Forward(vertex), self.step, scratch);
                (f_step - f_cur) / self.step
            };

            let fw_gap = -dir_deriv;
            if best_fw.is_none_or(|(_, g)| fw_gap > g) {
                best_fw = Some((vertex, fw_gap));
            }

            if alpha > active_eps
                && alpha < 1. - active_eps
                && best_away.is_none_or(|(_, g, _)| dir_deriv > g)
            {
                best_away = Some((vertex, dir_deriv, alpha));
            }
        }

        let (fw_vertex, fw_gap) = best_fw?;
        let away_gap = best_away.map_or(f64::NEG_INFINITY, |(_, g, _)| g);

        if fw_gap <= self.tolerance && away_gap <= self.tolerance {
            return None;
        }

        if fw_gap >= away_gap {
            Some(Step::Forward(fw_vertex))
        } else {
            let (vertex, _, alpha) = best_away?;
            Some(Step::Away {
                vertex,
                max_gamma: alpha / (1. - alpha),
            })
        }
    }

    /// Golden-section line search over `[0, step.max_gamma()]`, also testing the exact
    /// endpoint so full forward and away drop steps are exact.
    fn line_search(
        &self,
        weights: &Array1<f64>,
        f_zero: f64,
        step: Step,
        scratch: &mut Array1<f64>,
    ) -> LineSearchResult {
        let max_gamma = step.max_gamma();
        let mut best = LineSearchResult {
            gamma: 0.,
            value: f_zero,
            at_boundary: false,
        };

        let f_end = self.eval_step(weights, step, max_gamma, scratch);
        if f_end < best.value {
            best = LineSearchResult {
                gamma: max_gamma,
                value: f_end,
                at_boundary: true,
            };
        }

        let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.);
        let bracket_tol = self.step * max_gamma;
        let mut lo = 0.;
        let mut hi = max_gamma;
        let mut x1 = hi - inv_phi * (hi - lo);
        let mut x2 = lo + inv_phi * (hi - lo);
        let mut f1 = self.eval_step(weights, step, x1, scratch);
        let mut f2 = self.eval_step(weights, step, x2, scratch);

        while hi - lo > bracket_tol {
            if f1 < f2 {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - inv_phi * (hi - lo);
                f1 = self.eval_step(weights, step, x1, scratch);
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + inv_phi * (hi - lo);
                f2 = self.eval_step(weights, step, x2, scratch);
            }
        }

        for (gamma, value) in [(x1, f1), (x2, f2)] {
            if value < best.value {
                best = LineSearchResult {
                    gamma,
                    value,
                    at_boundary: false,
                };
            }
        }

        best
    }
}
