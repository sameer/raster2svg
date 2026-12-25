use lyon_geom::euclid::default::Vector3D;
use ndarray::{Array, Array3, ArrayView1, ArrayView3, s};
use tracing::debug;

use super::{
    Color,
    transform::{
        D50_WHITE_XYZ, cielab_to_ciehcl_single, ciexyz_to_cielab_single, srgb_to_ciexyz_single,
    },
};
use crate::{
    ColorModel, kbn_summation,
    optimize::{
        EpsilonScaling,
        adc_direct::{AdcDirect, DEFAULT_EPSILON},
    },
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

                let direct = AdcDirect {
                    function: self.objective_function(desired, &implement_xyz_deltas),
                    bounds: Array::from_elem(implement_xyz_deltas.len(), [0., 1.]),
                    // max_evaluations: None,
                    // max_iterations: Some(100),
                    max_evaluations: Some(10_000),
                    max_iterations: None,
                    epsilon: DEFAULT_EPSILON,
                    epsilon_scaling: EpsilonScaling::Median,
                    reduce_global_drag: true,
                };

                let (best, _best_cost) = direct.run();

                image_in_implements
                    .slice_mut(s![.., x, y])
                    .assign(&best.view());
            }
        }

        image_in_implements
    }

    /// Evaluates CIEDE2000 error between `desired` (CIEHCL) and the linear CIEXYZ halftone mix
    /// `W + sum(param[i] * implement_xyz_deltas[i])` on white paper.
    pub fn objective_function(
        self,
        desired: [f64; 3],
        implement_xyz_deltas: &'_ [Vector3D<f64>],
    ) -> impl Fn(ArrayView1<f64>) -> f64 + '_ {
        move |param| {
            kbn_summation! {
                for i in 0..implement_xyz_deltas.len() => {
                    dx += implement_xyz_deltas[i].x * param[i];
                    dy += implement_xyz_deltas[i].y * param[i];
                    dz += implement_xyz_deltas[i].z * param[i];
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
    use ndarray::Array;

    use crate::{
        ColorModel,
        color::{
            Color,
            transform::{D50_WHITE_XYZ, srgb_to_ciexyz_single},
        },
        optimize::{
            EpsilonScaling,
            adc_direct::{AdcDirect, DEFAULT_EPSILON},
            direct::{Direct, SizeMetric},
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
    fn test_color_approx_direct() {
        let implements = test_palette_deltas();
        let model = ColorModel::Cielab;
        // hue, chroma, lightness (warm off-white)
        let desired = [1.4826900028611403, 5.177699004088122, 99.72272732177117];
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
        dbg!(cost, &res);
        assert!(cost <= 3.0, "ciede2000 less than 3");
    }

    #[test]
    fn test_color_approx_adc_direct() {
        let implements = test_palette_deltas();
        let model = ColorModel::Cielab;
        // hue, chroma, lightness (warm off-white)
        let desired = [1.4826900028611403, 5.177699004088122, 99.72272732177117];
        let direct = AdcDirect {
            function: model.objective_function(desired, &implements),
            bounds: Array::from_elem(implements.len(), [0., 1.]),
            max_evaluations: Some(10_000),
            max_iterations: None,
            epsilon: DEFAULT_EPSILON,
            epsilon_scaling: EpsilonScaling::default(),
            reduce_global_drag: false,
        };
        let (res, cost) = direct.run();
        dbg!(cost, &res);
        assert!(cost <= 4.0, "ciede2000 less than 4");
    }
}
