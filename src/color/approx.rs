use lyon_geom::euclid::default::Vector3D;
use ndarray::{Array3, ArrayView1, ArrayView3, s};
use tracing::debug;

use super::{
    Color,
    transform::{
        D50_WHITE_XYZ, cielab_to_ciehcl_single, ciexyz_to_cielab_single, srgb_to_ciexyz_single,
    },
};
use crate::{
    ColorModel, kbn_summation,
    optimize::frank_wolfe::{DEFAULT_MAX_ITERATIONS, DEFAULT_STEP, DEFAULT_TOLERANCE, FrankWolfe},
};

impl ColorModel {
    pub fn approximate(self, image: ArrayView3<f64>, palette: &[Color]) -> Array3<f64> {
        let (_, width, height) = image.dim();

        let image_in_cylindrical_color_model = {
            let image_in_color_model = self.convert(image);
            self.cylindrical(image_in_color_model.view())
        };

        let white_xyz = Vector3D::from(D50_WHITE_XYZ);
        let implement_xyz_deltas = palette
            .iter()
            .map(|c| Vector3D::from(srgb_to_ciexyz_single(*c.as_ref())) - white_xyz)
            .collect::<Vec<_>>();

        let mut image_in_implements = Array3::<f64>::zeros((palette.len(), width, height));
        // let mut cached_colors = FxHashMap::default();
        for y in 0..height {
            debug!(y);
            for x in 0..width {
                let desired: [f64; 3] = image_in_cylindrical_color_model
                    .slice(s![.., x, y])
                    .to_vec()
                    .try_into()
                    .expect("image slice is a pixel");

                let solver = FrankWolfe {
                    function: self.objective_function(desired, &implement_xyz_deltas),
                    dimensions: implement_xyz_deltas.len(),
                    max_iterations: DEFAULT_MAX_ITERATIONS,
                    tolerance: DEFAULT_TOLERANCE,
                    step: DEFAULT_STEP,
                };

                let (weights, _best_cost) = solver.run();

                image_in_implements
                    .slice_mut(s![.., x, y])
                    .assign(&weights.view());
            }
        }

        image_in_implements
    }

    /// Evaluates CIEDE2000 error between `desired` (CIEHCL) and the linear CIEXYZ halftone mix
    /// `W + sum(weights[i] * implement_xyz_deltas[i])` on white paper, for simplex weights
    /// (`weights[i] >= 0, sum(weights) <= 1`).
    pub fn objective_function(
        self,
        desired: [f64; 3],
        implement_xyz_deltas: &'_ [Vector3D<f64>],
    ) -> impl Fn(ArrayView1<f64>) -> f64 + '_ {
        move |weights| {
            kbn_summation! {
                for i in 0..implement_xyz_deltas.len() => {
                    dx += implement_xyz_deltas[i].x * weights[i];
                    dy += implement_xyz_deltas[i].y * weights[i];
                    dz += implement_xyz_deltas[i].z * weights[i];
                }
            }
            let actual_xyz = [
                (D50_WHITE_XYZ[0] + dx).max(0.),
                (D50_WHITE_XYZ[1] + dy).max(0.),
                (D50_WHITE_XYZ[2] + dz).max(0.),
            ];
            let actual = cielab_to_ciehcl_single(ciexyz_to_cielab_single(actual_xyz));
            ColorModel::Cielab.cylindrical_diff(desired, actual)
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
        assert!((w_pure[9] - 1.).abs() < 1e-6);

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
        assert!((w_half[9] - 0.5).abs() < 1e-4);
    }
}
