#![allow(dead_code, reason = "retained for future EdgesPlusHatching style")]

use cairo::{Context, Matrix};
use ndarray::prelude::*;

use crate::{
    Style,
    filter::{edge_tangent_flow, flow_based_difference_of_gaussians},
};

pub fn render_fdog_based(
    image: ArrayView2<f64>,
    _super_sample: usize,
    _instrument_diameter_in_pixels: f64,
    _style: Style,
    ctx: &Context,
    matrix: Matrix,
) -> Result<(), cairo::Error> {
    let mut image = image.to_owned();
    // Need to invert image for the sake of fdog
    image.par_mapv_inplace(|x| 1.0 - x);
    let etf = edge_tangent_flow(image.view());
    let fdog = flow_based_difference_of_gaussians(image.view(), etf.view());
    for (pos, value) in fdog.indexed_iter() {
        if *value < 1.0 {
            ctx.set_source_rgb(*value, *value, *value);
            ctx.set_matrix(matrix);
            ctx.move_to(pos.0 as f64, pos.1 as f64);
            ctx.rectangle(pos.0 as f64, pos.1 as f64, 1.0, 1.0);
            ctx.set_matrix(Matrix::identity());
            ctx.fill()?;
        }
    }
    Ok(())
}
