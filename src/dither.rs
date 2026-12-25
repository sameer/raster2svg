use ndarray::{Array2, ArrayView2};

pub trait Dither {
    fn dither<const N: usize>(
        &self,
        image: ArrayView2<[f64; N]>,
        palette: &[[f64; N]],
    ) -> Array2<usize>;

    fn find_closest_palette_color<const N: usize>(
        &self,
        palette: &[[f64; N]],
        color: [f64; N],
    ) -> Option<usize> {
        palette
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let dist_a: f64 = color
                    .iter()
                    .zip(a.iter())
                    .map(|(c, p)| (c - p).powi(2))
                    .sum();
                let dist_b: f64 = color
                    .iter()
                    .zip(b.iter())
                    .map(|(c, p)| (c - p).powi(2))
                    .sum();
                dist_a.total_cmp(&dist_b)
            })
            .map(|(i, _)| i)
    }
}

pub struct FloydSteinberg;

impl FloydSteinberg {}

impl Dither for FloydSteinberg {
    fn dither<const N: usize>(
        &self,
        image: ArrayView2<[f64; N]>,
        palette: &[[f64; N]],
    ) -> Array2<usize> {
        let (width, height) = image.dim();

        let mut dithered = Array2::zeros((width, height));
        let mut compensated_image = image.to_owned();
        for y in 0..height {
            for x in 0..width {
                let Some(&old) = compensated_image.get((x, y)) else {
                    continue;
                };
                let new = self.find_closest_palette_color(palette, old).unwrap_or(0);
                if let Some(cell) = dithered.get_mut((x, y)) {
                    *cell = new;
                }
                let Some(&new_color) = palette.get(new) else {
                    continue;
                };
                let mut quantization_error = [0.; N];
                for ((err, &o), &n) in quantization_error.iter_mut().zip(&old).zip(&new_color) {
                    *err = o - n;
                }
                for ([i, j], error_fraction) in [
                    ([1, 0], 7. / 16.),
                    ([-1isize, 1], 3. / 16.),
                    ([0, 1], 5. / 16.),
                    ([1, 1], 1. / 16.),
                ] {
                    let Some(x_i) = x.checked_add_signed(i) else {
                        continue;
                    };
                    let Some(y_j) = y.checked_add_signed(j) else {
                        continue;
                    };
                    if let Some(pixel) = compensated_image.get_mut((x_i, y_j)) {
                        for (p, q) in pixel.iter_mut().zip(quantization_error.iter()) {
                            *p += q * error_fraction;
                        }
                    }
                }
            }
        }
        dithered
    }
}
