//! DIRECT algorithm implementation, with added improvements.
//!
//! <http://www2.peq.coppe.ufrj.br/Pessoal/Professores/Arge/COQ897/Naturais/DirectUserGuide.pdf>
//! <https://public.websites.umich.edu/~mdolaboratory/pdf/Jones2020a.pdf>

use std::collections::BinaryHeap;

use ndarray::{Array1, Array2, ArrayView1, Axis, azip, s, stack};
use num_rational::Rational64;
use num_traits::ToPrimitive;

use super::EpsilonScaling;

pub struct Direct<F>
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    pub function: F,
    pub bounds: Array1<[f64; 2]>,
    pub max_evaluations: Option<usize>,
    pub max_iterations: Option<usize>,
    /// Enables DIRECT-restart.
    pub adapt_epsilon: bool,
    /// Controls how `epsilon` is scaled (`|fmin|` vs `fmedian - fmin`).
    pub epsilon_scaling: EpsilonScaling,
    /// Enables recommended DIRECT revisions that reduce global drag.
    pub reduce_global_drag: bool,
    /// Controls how DIRECT groups rectangles
    pub size_metric: SizeMetric,
}

#[derive(Debug)]
struct DirectState {
    epsilon: AdaptiveEpsilon,
    sampled_values: Vec<f64>,
    iterations: usize,
    evaluations: usize,
    rectangles_by_size: Vec<Group>,
    dimension_split_counters: Vec<usize>,
    xmin: Array1<Rational64>,
    fmin: f64,
}

pub enum SizeMetric {
    /// Taxicab
    L1,
    /// Euclidean
    L2,
    /// Largest dimension
    Linf,
}

/// Hyper-rectangle as defined by the DIRECT algorithm.
#[derive(Debug, PartialEq)]
struct Rectangle {
    /// Bounds are represented as their length, rather than the endpoints, which can be derived from the center.
    bound_lengths: Array1<Rational64>,
    size: Rational64,
    center: Array1<Rational64>,
    fmin: f64,
}

impl Eq for Rectangle {}

impl PartialOrd for Rectangle {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// For ergonomics, the order is reversed here instead of with a [std::cmp::Reverse] wrapper.
impl Ord for Rectangle {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.fmin.total_cmp(&other.fmin).reverse()
    }
}

/// A set of [Rectangles](Rectangle) with the same size, or area.
#[derive(Debug)]
struct Group {
    size: Rational64,
    rectangles: BinaryHeap<Rectangle>,
}

impl Group {
    fn fmin(&self) -> f64 {
        self.rectangles.peek().expect("non empty").fmin
    }
}

impl<F> Direct<F>
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    /// Minimum splittable bound length per dimension, derived from `i64::MAX` so neither
    /// coordinates (`center +/- bound/3`) nor summed `size` values can overflow `Rational64`.
    fn min_bound_length(&self) -> Rational64 {
        let dims = self.bounds.len() as i64;
        let max_splits = match self.size_metric {
            // Each L2 term is (len / 2)^2 = 1 / (4 * 9^k); summing `dims` terms needs max(4, dims) * 9^k <= i64::MAX.
            SizeMetric::L2 => (i64::MAX / dims.max(4)).ilog(9),
            // Coordinates have denom <= 2 * 3^k and L1 size has numer <= dims * 3^k.
            SizeMetric::L1 | SizeMetric::Linf => (i64::MAX / dims.max(2)).ilog(3),
        };
        Rational64::new_raw(1, 3i64.pow(max_splits))
    }

    pub fn run(&self) -> (Array1<f64>, f64) {
        assert!(!self.bounds.is_empty(), "bounds must be non-empty");

        let mut state = DirectState {
            epsilon: AdaptiveEpsilon::new(self.adapt_epsilon),
            sampled_values: vec![],
            iterations: 0,
            evaluations: 0,
            rectangles_by_size: vec![],
            dimension_split_counters: vec![0; self.bounds.len()],
            xmin: Array1::zeros(self.bounds.len()),
            fmin: 0.,
        };
        self.initialize(&mut state);

        loop {
            if let Some(max_evaluations) = self.max_evaluations
                && state.evaluations >= max_evaluations
            {
                break;
            }
            if let Some(max_iterations) = self.max_iterations
                && state.iterations >= max_iterations
            {
                break;
            }

            let potentially_optimal = self.extract_potentially_optimal(&mut state);
            if potentially_optimal.is_empty() {
                break;
            }
            let prev_fmin = state.fmin;
            for rectangle in potentially_optimal {
                let (split_xmin, split_fmin) = self.split(rectangle, &mut state);
                if split_fmin < state.fmin {
                    state.xmin = split_xmin;
                    state.fmin = split_fmin;
                }
            }
            let improved = match self.epsilon_scaling {
                EpsilonScaling::FMin => state.fmin < prev_fmin,
                // Jones & Martins (2020), Eq. 6: require non-trivial improvement relative to median spread.
                EpsilonScaling::Median => {
                    let spread = self
                        .epsilon_scaling
                        .scale(prev_fmin, &mut state.sampled_values);
                    state.fmin < prev_fmin
                        && (!spread.is_finite() || prev_fmin - state.fmin >= 1e-4 * spread)
                }
            };
            if improved {
                state.epsilon.improved(state.iterations);
            } else {
                state.epsilon.no_improvement(state.iterations);
            }
            state.iterations += 1;
        }
        (self.denormalize_point(state.xmin.view()), state.fmin)
    }

    /// Initialize data structures following Section 3.2
    fn initialize(&self, state: &mut DirectState) {
        let dimensions = self.bounds.len();
        let center = Array1::from_elem(dimensions, Rational64::new_raw(1, 2));
        let bound_lengths = Array1::ones(dimensions);

        let center_eval = self.evaluate(center.view());
        state.evaluations += 1;
        if self.epsilon_scaling == EpsilonScaling::Median {
            state.sampled_values.push(center_eval);
        }
        let rectangle = Rectangle {
            center,
            bound_lengths,
            size: match self.size_metric {
                SizeMetric::L1 => Rational64::new_raw(dimensions as i64, 1),
                SizeMetric::L2 => Rational64::new_raw(1, 2).pow(2) * dimensions as i64,
                SizeMetric::Linf => Rational64::ONE,
            },
            fmin: center_eval,
        };

        let (xmin, fmin) = self.split(rectangle, state);
        state.xmin = xmin;
        state.fmin = fmin;
    }

    /// Identify and extract potentially optimal rectangles.
    fn extract_potentially_optimal(
        &self,
        DirectState {
            epsilon,
            sampled_values,
            rectangles_by_size,
            fmin,
            ..
        }: &mut DirectState,
    ) -> Vec<Rectangle> {
        let scale = self.epsilon_scaling.scale(*fmin, sampled_values);
        let target = if fmin.is_finite() && scale.is_finite() {
            *fmin - epsilon.value() * scale
        } else {
            *fmin
        };

        let slope = |f_hi: f64, f_lo: f64, d_diff: f64| -> f64 {
            if f_hi.total_cmp(&f_lo).is_eq() {
                0.
            } else {
                (f_hi - f_lo) / d_diff
            }
        };

        let mut potentially_optimal_group_indices = vec![];

        for (j, group) in rectangles_by_size.iter().enumerate() {
            let group_size = self.size_to_f64(group.size);
            // Lemma 3.3 (7) values
            let maximum_smaller_diff = rectangles_by_size[..j]
                .iter()
                .map(|smaller_group| {
                    slope(
                        group.fmin(),
                        smaller_group.fmin(),
                        group_size - self.size_to_f64(smaller_group.size),
                    )
                })
                .max_by(f64::total_cmp);
            let minimum_larger_diff = rectangles_by_size[j + 1..]
                .iter()
                .map(|larger_group| {
                    slope(
                        larger_group.fmin(),
                        group.fmin(),
                        self.size_to_f64(larger_group.size) - group_size,
                    )
                })
                .min_by(f64::total_cmp);

            let is_potentially_optimal = if let Some(minimum_larger_diff) = minimum_larger_diff {
                // Lemma 3.3 (7)
                let lemma_7_satisfied = minimum_larger_diff > 0.
                    && maximum_smaller_diff
                        .is_none_or(|max_smaller| max_smaller <= minimum_larger_diff);
                // Lemma 3.3 (8)/(9) unified: f(c_j) - d_j * K <= fmin - epsilon * scale
                let lemma_8_or_9_satisfied = group.fmin().is_finite()
                    && fmin.is_finite()
                    && group.fmin() - group_size * minimum_larger_diff <= target;

                lemma_7_satisfied && lemma_8_or_9_satisfied
            } else {
                true
            };

            if is_potentially_optimal {
                // dbg!(group.size, minimum_larger_diff, maximum_smaller_diff);
                // Lemma 3.3 (6)
                potentially_optimal_group_indices.push(j);
            }
        }

        let mut potentially_optimal = vec![];
        for i in potentially_optimal_group_indices {
            let group = &mut rectangles_by_size[i];
            let group_fmin = group.fmin();
            while let Some(rectangle) = group.rectangles.peek() {
                if (rectangle.fmin - group_fmin).abs() < f64::EPSILON {
                    potentially_optimal.push(group.rectangles.pop().unwrap());
                } else {
                    break;
                }

                if self.reduce_global_drag {
                    break;
                }
            }
        }

        // Update data structures after extracting rectangles.
        rectangles_by_size.retain(|g| !g.rectangles.is_empty());

        potentially_optimal
    }

    /// Split the given [Rectangle].
    fn split(
        &self,
        rectangle: Rectangle,
        DirectState {
            sampled_values,
            evaluations,
            rectangles_by_size,
            dimension_split_counters,
            ..
        }: &mut DirectState,
    ) -> (Array1<Rational64>, f64) {
        let dimensions = rectangle.bound_lengths.len();

        let indices = if self.reduce_global_drag {
            // Pick a single longest bound, using split counts for tie-breaking.
            let bound = rectangle
                .bound_lengths
                .iter()
                .copied()
                .enumerate()
                .max_by(|(i, a), (j, b)| {
                    a.cmp(b).then(
                        dimension_split_counters[*i]
                            .cmp(&dimension_split_counters[*j])
                            .reverse(),
                    )
                })
                .map(|(i, _)| i)
                .unwrap();
            vec![bound]
        } else {
            // Find the longest bound.
            let longest_bound_length = rectangle.bound_lengths.iter().copied().max().unwrap();

            // Split along all bounds that are the same length as the longest bound.
            rectangle
                .bound_lengths
                .indexed_iter()
                .filter(|(_, len)| **len == longest_bound_length)
                .map(|(i, _)| i)
                .collect::<Vec<_>>()
        };

        // Update split counters for tie-breaking in reduced global drag.
        for i in &indices {
            dimension_split_counters[*i] += 1;
        }

        // Difference vector for each dimension being split (indices x dimensions)
        let mut δ_e = Array2::zeros((indices.len(), dimensions));
        for (i, dim) in indices.iter().enumerate() {
            δ_e[[i, *dim]] = rectangle.bound_lengths[*dim] / 3;
        }

        // function inputs (indices x 2 x dimensions)
        let c_δ_e = stack![Axis(1), &rectangle.center - &δ_e, &rectangle.center + &δ_e];

        // evaluate function for each c +/- δ_e (indices x 2)
        let f_c_δ_e = c_δ_e.map_axis(Axis(2), |x| self.evaluate(x));
        *evaluations += f_c_δ_e.len();
        if self.epsilon_scaling == EpsilonScaling::Median {
            sampled_values.extend(f_c_δ_e.iter().copied());
        }

        let (f_c_δ_e_min_index, f_c_δ_e_min_value) = f_c_δ_e
            .indexed_iter()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        // The minimum function evaluation found during this split
        let (split_xmin, split_fmin) = if *f_c_δ_e_min_value < rectangle.fmin {
            (
                c_δ_e
                    .slice(s![f_c_δ_e_min_index.0, f_c_δ_e_min_index.1, ..])
                    .to_owned(),
                *f_c_δ_e_min_value,
            )
        } else {
            (rectangle.center.clone(), rectangle.fmin)
        };

        // for each j, find wj = min(c - δ_ej, c + δ_ej)
        // indices
        let w_values = f_c_δ_e.map_axis(Axis(1), |x| {
            *x.iter().min_by(|a, b| a.total_cmp(b)).unwrap()
        });

        // Divide starting with the dimension with the smallest (best) wj
        let mut indices_that_sort_w = (0..w_values.len()).collect::<Vec<_>>();
        indices_that_sort_w.sort_unstable_by(|i, j| w_values[*i].total_cmp(&w_values[*j]));

        // Each split divides into 3 rectangles.
        // Because we may have multiple splits, we keep prev_rectangle for splitting along subsequent wj.
        let mut prev_rectangle = rectangle;
        let min_bound_length = self.min_bound_length();
        // The size shrinks after each iteration so we only need to search below a previously found size.
        let mut binary_search_upper_bound = rectangles_by_size.len();

        for wj_index in indices_that_sort_w {
            let dim = indices[wj_index];
            let mut bound_lengths = prev_rectangle.bound_lengths;
            bound_lengths[dim] /= 3;
            // For L2, store squared distance for exact `Rational64` grouping; sqrt is applied in `size_to_f64`.
            let mut size = Rational64::ZERO;
            for len in &bound_lengths {
                match self.size_metric {
                    SizeMetric::L2 => size += (len / 2).pow(2),
                    SizeMetric::L1 => size += len,
                    SizeMetric::Linf => size = size.max(*len),
                }
            }

            // Only re-insert rectangles that can still be split without overflowing `Rational64`.
            if bound_lengths.iter().any(|&len| len > min_bound_length) {
                // Insert left, right
                let left_and_right = (0..=1).map(|k| Rectangle {
                    bound_lengths: bound_lengths.clone(),
                    size,
                    center: c_δ_e.slice(s![wj_index, k, ..]).to_owned(),
                    fmin: f_c_δ_e[[wj_index, k]],
                });
                match rectangles_by_size[..binary_search_upper_bound]
                    .binary_search_by(|g| g.size.cmp(&size))
                {
                    Ok(i) => {
                        rectangles_by_size[i].rectangles.extend(left_and_right);
                        binary_search_upper_bound = i + 1;
                    }
                    Err(i) => {
                        rectangles_by_size.insert(
                            i,
                            Group {
                                size,
                                rectangles: left_and_right.collect(),
                            },
                        );
                        binary_search_upper_bound = i + 1;
                    }
                }
            }

            // Keep track of center for further splitting and re-insertion.
            prev_rectangle = Rectangle {
                bound_lengths,
                size,
                center: prev_rectangle.center,
                fmin: prev_rectangle.fmin,
            };
        }

        // Put the center rectangle back in if it is still splittable.
        if prev_rectangle
            .bound_lengths
            .iter()
            .any(|&len| len > min_bound_length)
        {
            match rectangles_by_size[..binary_search_upper_bound]
                .binary_search_by(|g| g.size.cmp(&prev_rectangle.size))
            {
                Ok(i) => {
                    rectangles_by_size[i].rectangles.push(prev_rectangle);
                }
                Err(i) => {
                    rectangles_by_size.insert(
                        i,
                        Group {
                            size: prev_rectangle.size,
                            rectangles: BinaryHeap::from([prev_rectangle]),
                        },
                    );
                }
            }
        }

        (split_xmin, split_fmin)
    }

    /// Convert a group's exact `Rational64` size to `f64` for Lemma 3.3 slope calculations.
    fn size_to_f64(&self, size: Rational64) -> f64 {
        let value = size.to_f64().unwrap();
        match self.size_metric {
            SizeMetric::L2 => value.sqrt(),
            SizeMetric::L1 | SizeMetric::Linf => value,
        }
    }

    /// Evaluate the objective function at a hypercube point, normalizing `NaN` to `+inf`
    /// so invalid evaluations are treated as worst-case under `f64::total_cmp`.
    fn evaluate(&self, hypercube_point: ArrayView1<Rational64>) -> f64 {
        let val = (self.function)(self.denormalize_point(hypercube_point).view());
        if val.is_nan() { f64::INFINITY } else { val }
    }

    /// Convert a point from the hypercube range back into user range.
    fn denormalize_point(&self, hypercube_point: ArrayView1<Rational64>) -> Array1<f64> {
        let mut denormalized = hypercube_point.mapv(|x| x.to_f64().unwrap());
        azip!(
            (x in &mut denormalized, bound in &self.bounds) *x = *x * (bound[1] - bound[0]) + bound[0]
        );
        denormalized
    }
}

/// DIRECT-restart
#[derive(Debug)]
struct AdaptiveEpsilon {
    enabled: bool,
    prefer_locality: bool,
    last_change_iteration: usize,
}

impl AdaptiveEpsilon {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            prefer_locality: true,
            last_change_iteration: 0,
        }
    }

    fn value(&self) -> f64 {
        if !self.enabled {
            1E-4
        } else {
            match self.prefer_locality {
                true => 0.,
                false => 1E-2,
            }
        }
    }

    fn improved(&mut self, iteration: usize) {
        self.last_change_iteration = iteration;
        self.prefer_locality = true;
    }

    fn no_improvement(&mut self, iteration: usize) {
        let num_consecutive_before_action = match self.prefer_locality {
            true => 5,
            false => 50,
        };

        if iteration - self.last_change_iteration >= num_consecutive_before_action {
            self.prefer_locality = !self.prefer_locality;
            self.last_change_iteration = iteration;
        }
    }
}

#[cfg(test)]
mod test {
    use lyon_geom::euclid::default::Vector3D;
    use ndarray::Array;

    use super::Direct;
    use crate::{
        ColorModel,
        optimize::{EpsilonScaling, direct::SizeMetric},
    };

    #[test]
    fn test_direct() {
        let direct = Direct {
            function: |val| val[0].powi(2) + val[1].powi(2),
            bounds: Array::from_elem(2, [-10., 10.]),
            max_evaluations: Some(1000),
            max_iterations: None,
            adapt_epsilon: false,
            epsilon_scaling: EpsilonScaling::default(),
            reduce_global_drag: false,
            size_metric: SizeMetric::L1,
        };
        assert_eq!(direct.run().1, 0.);
    }

    #[test]
    fn test_direct_real() {
        // abL
        let implements: Vec<Vector3D<f64>> = vec![
            Vector3D::from((-12.33001605954215, -45.54515542156117, 44.2098529479848)),
            Vector3D::from((27.880276413952384, -45.45097702564241, 79.59139231597462)),
            Vector3D::from((0.0, 0.0, 100.0)),
            Vector3D::from((25.872063973881424, -58.18583421858581, 77.27752311788944)),
            Vector3D::from((-26.443894809510233, 42.307075530106964, 52.73969688418173)),
            Vector3D::from((66.72215124694603, 8.94553594498204, 50.895965946274)),
            Vector3D::from((86.860821880907, -69.34347889122935, 46.303948069777704)),
            Vector3D::from((21.03625782707445, -63.798798964168235, 67.01735205659284)),
            Vector3D::from((-35.98529688090144, 11.606079999533165, 51.30132332650257)),
            Vector3D::from((62.596792812655295, 33.336563699816914, 55.46042775958594)),
        ];
        let model = ColorModel::Cielab;
        // hue, chroma, darkness
        let desired = [1.4826900028611403, 5.177699004088122, 0.27727267822882595];
        let direct = Direct {
            function: model.objective_function(desired, &implements),
            bounds: Array::from_elem(implements.len(), [0., 1.]),
            max_evaluations: Some(40_000),
            max_iterations: None,
            adapt_epsilon: false,
            epsilon_scaling: EpsilonScaling::default(),
            reduce_global_drag: false,
            size_metric: SizeMetric::L1,
        };
        let (res, cost) = direct.run();
        let weighted_vector = implements
            .iter()
            .zip(res.iter())
            .map(|(p, x)| *p * *x)
            .sum::<Vector3D<f64>>();
        // Convert back to cylindrical model (hue, chroma, darkness)
        let actual = [
            weighted_vector.y.atan2(weighted_vector.x),
            weighted_vector.to_2d().length(),
            weighted_vector.z,
        ];
        dbg!(cost, &res, &actual, model.cylindrical_diff(desired, actual));
        assert!(cost <= 3.0, "ciede2000 less than 3");
    }
}
