use lyon_geom::euclid::default::Vector3D;
use ndarray::{Array1, Array3, ArrayView1, ArrayView2, s};
use rustc_hash::FxHashMap;
use tracing::debug;

use super::{
    Color,
    transform::{
        D50_WHITE_XYZ, cielab_to_ciehcl_single, ciexyz_to_cielab_single, srgb_to_ciexyz_single,
        srgb_to_linear_rgb_single,
    },
};
use crate::{
    ColorModel, kbn_summation,
    optimize::frank_wolfe::{DEFAULT_MAX_ITERATIONS, DEFAULT_STEP, DEFAULT_TOLERANCE, FrankWolfe},
};

impl ColorModel {
    pub fn approximate(self, image: ArrayView2<[f64; 3]>, palette: &[Color]) -> Array3<f64> {
        let (width, height) = image.dim();

        let white = match self {
            ColorModel::Cielab => Vector3D::from(D50_WHITE_XYZ),
            ColorModel::Rgb => Vector3D::from([1.; 3]),
        };
        let implement_deltas = palette
            .iter()
            .map(|c| {
                let linear = match self {
                    ColorModel::Cielab => srgb_to_ciexyz_single(*c.as_ref()),
                    ColorModel::Rgb => srgb_to_linear_rgb_single(*c.as_ref()),
                };
                Vector3D::from(linear) - white
            })
            .collect::<Vec<_>>();

        let mut image_in_implements = Array3::<f64>::zeros((palette.len(), width, height));
        let mut cached_colors: FxHashMap<[u16; 3], Array1<f64>> = FxHashMap::default();
        for ((x, y), &pixel) in image.indexed_iter() {
            if y == 0 {
                debug!(x);
            }
            let key = pixel.map(|c| (c.clamp(0., 1.) * u16::MAX as f64).round() as u16);
            let weights = cached_colors.entry(key).or_insert_with(|| {
                let desired = match self {
                    ColorModel::Cielab => cielab_to_ciehcl_single(ciexyz_to_cielab_single(
                        srgb_to_ciexyz_single(pixel),
                    )),
                    ColorModel::Rgb => srgb_to_linear_rgb_single(pixel),
                };

                let solver = FrankWolfe {
                    function: self.objective_function(desired, &implement_deltas),
                    dimensions: implement_deltas.len(),
                    max_iterations: DEFAULT_MAX_ITERATIONS,
                    tolerance: DEFAULT_TOLERANCE,
                    step: DEFAULT_STEP,
                };

                let (weights, _best_cost) = solver.run();
                weights
            });

            image_in_implements
                .slice_mut(s![.., x, y])
                .assign(&weights.view());
        }

        image_in_implements
    }

    /// Evaluates color error between `desired` and the linear halftone mix
    /// `W + sum(weights[i] * implement_deltas[i])` on white paper, for simplex weights
    /// (`weights[i] >= 0, sum(weights) <= 1`).
    ///
    /// - `ColorModel::Cielab`: mixes in linear CIEXYZ (from `D50_WHITE_XYZ`), scores in CIEDE2000
    ///   against `desired` in CIEHCL.
    /// - `ColorModel::Rgb`: mixes in linear RGB (from `[1, 1, 1]`), scores via Euclidean distance
    ///   against `desired` in linear RGB.
    pub fn objective_function(
        self,
        desired: [f64; 3],
        implement_deltas: &'_ [Vector3D<f64>],
    ) -> impl Fn(ArrayView1<f64>) -> f64 + '_ {
        let white = match self {
            ColorModel::Cielab => D50_WHITE_XYZ,
            ColorModel::Rgb => [1.; 3],
        };
        move |weights| {
            kbn_summation! {
                for (delta, &w) in implement_deltas.iter().zip(weights.iter()) => {
                    dx += delta.x * w;
                    dy += delta.y * w;
                    dz += delta.z * w;
                }
            }
            let actual_linear = [
                (white[0] + dx).max(0.),
                (white[1] + dy).max(0.),
                (white[2] + dz).max(0.),
            ];
            match self {
                ColorModel::Cielab => {
                    let actual = cielab_to_ciehcl_single(ciexyz_to_cielab_single(actual_linear));
                    ColorModel::Cielab.cylindrical_diff(desired, actual)
                }
                ColorModel::Rgb => ((actual_linear[0] - desired[0]).powi(2)
                    + (actual_linear[1] - desired[1]).powi(2)
                    + (actual_linear[2] - desired[2]).powi(2))
                .sqrt(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use lyon_geom::euclid::default::Vector3D;

    use crate::{
        ColorModel,
        color::{
            Color,
            transform::{
                D50_WHITE_XYZ, cielab_to_ciehcl_single, ciexyz_to_cielab_single,
                srgb_to_ciexyz_single,
            },
        },
        optimize::frank_wolfe::{
            DEFAULT_MAX_ITERATIONS, DEFAULT_STEP, DEFAULT_TOLERANCE, FrankWolfe,
        },
    };

    fn test_palette_deltas() -> Vec<Vector3D<f64>> {
        let white_xyz = Vector3D::from(D50_WHITE_XYZ);
        [
            "#158fd4", "#382375", "#000000", "#222c8f", "#517b23", "#d62e69", "#dc12fa", "#2547b4",
            "#20835f", "#c72537",
        ]
        .into_iter()
        .map(|hex| {
            let c = Color::from_str(hex).ok().unwrap();
            Vector3D::from(srgb_to_ciexyz_single(*c.as_ref())) - white_xyz
        })
        .collect()
    }

    #[test]
    fn test_color_approx_frank_wolfe() {
        let implements = test_palette_deltas();
        let model = ColorModel::Cielab;

        // Pure red pen (#c72537, index 9) and 50% red + 50% white
        let red_xyz = srgb_to_ciexyz_single(*Color::from_str("#c72537").ok().unwrap().as_ref());
        let pure_red = cielab_to_ciehcl_single(ciexyz_to_cielab_single(red_xyz));
        let half_red = cielab_to_ciehcl_single(ciexyz_to_cielab_single([
            0.5 * D50_WHITE_XYZ[0] + 0.5 * red_xyz[0],
            0.5 * D50_WHITE_XYZ[1] + 0.5 * red_xyz[1],
            0.5 * D50_WHITE_XYZ[2] + 0.5 * red_xyz[2],
        ]));

        let (w_pure, cost_pure) = FrankWolfe {
            function: model.objective_function(pure_red, &implements),
            dimensions: implements.len(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE,
            step: DEFAULT_STEP,
        }
        .run();
        dbg!(cost_pure, &w_pure);
        assert!(cost_pure < 1e-6);
        assert!((w_pure.get(9).copied().unwrap() - 1.).abs() < 1e-6);

        let (w_half, cost_half) = FrankWolfe {
            function: model.objective_function(half_red, &implements),
            dimensions: implements.len(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE,
            step: DEFAULT_STEP,
        }
        .run();
        dbg!(cost_half, &w_half);
        assert!(cost_half < 1e-4);
        assert!((w_half.get(9).copied().unwrap() - 0.5).abs() < 1e-4);
    }
}
