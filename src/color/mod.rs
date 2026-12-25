use std::{fmt, fmt::Display, num::ParseIntError, ops::Index, str::FromStr};

use ndarray::{Array2, ArrayView2};

use self::transform::{
    cielab_to_ciehcl, cielab_to_ciehcl_single, ciexyz_to_cielab, ciexyz_to_cielab_single,
    srgb_to_ciexyz, srgb_to_ciexyz_single, srgb_to_hsl, srgb_to_hsl_single,
};
use crate::ColorModel;

/// Approximate an image with a fixed palette.
mod approx;

/// Color space transformations.
pub mod transform;

impl ColorModel {
    pub fn convert(&self, rgb: ArrayView2<[f64; 3]>) -> Array2<[f64; 3]> {
        match self {
            ColorModel::Cielab => ciexyz_to_cielab(srgb_to_ciexyz(rgb).view()),
            ColorModel::Rgb => rgb.to_owned(),
        }
    }

    pub fn convert_single(&self, color: &Color) -> [f64; 3] {
        let rgb = *color.as_ref();
        match self {
            ColorModel::Cielab => ciexyz_to_cielab_single(srgb_to_ciexyz_single(rgb)),
            ColorModel::Rgb => rgb,
        }
    }

    pub fn cylindrical(&self, image: ArrayView2<[f64; 3]>) -> Array2<[f64; 3]> {
        match self {
            ColorModel::Cielab => cielab_to_ciehcl(image),
            ColorModel::Rgb => srgb_to_hsl(image),
        }
    }

    pub fn cylindrical_single(&self, color: [f64; 3]) -> [f64; 3] {
        match self {
            ColorModel::Cielab => cielab_to_ciehcl_single(color),
            ColorModel::Rgb => srgb_to_hsl_single(color),
        }
    }

    /// CIEDE2000 Perceptual color distance metric.
    ///
    /// CIEHCL: based on CIEDE2000
    ///
    /// <https://en.wikipedia.org/wiki/Color_difference#CIEDE2000>
    pub fn cylindrical_diff(&self, reference: [f64; 3], actual: [f64; 3]) -> f64 {
        match self {
            ColorModel::Cielab => {
                fn g(cmid: f64) -> f64 {
                    0.5 * (1. - (cmid.powi(7) / (cmid.powi(7) + 25.0_f64.powi(7))).sqrt())
                }
                let [h1, c1, l1] = reference;
                let (b1, a1) = {
                    let (a, b) = h1.sin_cos();
                    (a * c1, b * c1)
                };
                let [h2, c2, l2] = actual;
                let (b2, a2) = {
                    let (a, b) = h2.sin_cos();
                    (a * c2, b * c2)
                };

                let δ_lprime = l2 - l1;
                let lmid = f64::midpoint(l1, l2);
                let cmid = f64::midpoint(c1, c2);

                let a1_prime = a1 * (1. + g(cmid));
                let a2_prime = a2 * (1. + g(cmid));
                let c1_prime = (a1_prime.powi(2) + b1.powi(2)).sqrt();
                let c2_prime = (a2_prime.powi(2) + b2.powi(2)).sqrt();
                let cmid_prime = f64::midpoint(c1_prime, c2_prime);
                let δ_cprime = c2_prime - c1_prime;

                let h1_prime = (b1.atan2(a1_prime).to_degrees() + 360.) % 360.;
                let h2_prime = (b2.atan2(a2_prime).to_degrees() + 360.) % 360.;
                let raw_δ_hprime = (h1_prime - h2_prime).abs();
                let δ_hprime_precursor = if c1_prime * c2_prime == 0. {
                    0.
                } else if raw_δ_hprime <= 180. {
                    h2_prime - h1_prime
                } else if h2_prime <= h1_prime {
                    h2_prime - h1_prime + 360.
                } else {
                    h2_prime - h1_prime - 360.
                };
                let δ_hprime = 2.0
                    * (c1_prime * c2_prime).sqrt()
                    * (δ_hprime_precursor / 2.).to_radians().sin();
                let hmid_prime = if c1_prime * c2_prime == 0. {
                    h1_prime + h2_prime
                } else if raw_δ_hprime <= 180. {
                    f64::midpoint(h1_prime, h2_prime)
                } else if h1_prime + h2_prime < 360. {
                    (h1_prime + h2_prime + 360.) / 2.
                } else {
                    (h1_prime + h2_prime - 360.) / 2.
                };

                let t = 1. - 0.17 * (hmid_prime - 30.).to_radians().cos()
                    + 0.24 * (2. * hmid_prime).to_radians().cos()
                    + 0.32 * (3. * hmid_prime + 6.).to_radians().cos()
                    - 0.20 * (4. * hmid_prime - 63.).to_radians().cos();
                let sl = 1. + (0.015 * (lmid - 50.).powi(2)) / (20. + (lmid - 50.).powi(2)).sqrt();
                let sc = 1. + 0.045 * cmid_prime;
                let sh = 1. + 0.015 * cmid_prime * t;

                let dtheta = 30. * (-((hmid_prime - 275.) / 25.).powi(2)).exp();
                let rc = 2. * (cmid_prime.powi(7) / (cmid_prime.powi(7) + 25.0_f64.powi(7))).sqrt();
                let rt = -(2.0 * dtheta).to_radians().sin() * rc;

                let kl = 1.;
                let kc = 1.;
                let kh = 1.;

                ((δ_lprime / (kl * sl)).powi(2)
                    + (δ_cprime / (kc * sc)).powi(2)
                    + (δ_hprime / (kh * sh)).powi(2)
                    + rt * δ_cprime / (kc * sc) * δ_hprime / (kh * sh))
                    .sqrt()
            }
            ColorModel::Rgb => {
                let [x1, y1, z1] = hsl_to_bicone(reference);
                let [x2, y2, z2] = hsl_to_bicone(actual);
                ((x2 - x1).powi(2) + (y2 - y1).powi(2) + (z2 - z1).powi(2)).sqrt()
            }
        }
    }
}

/// Converts HSL `[h (rad), s, l]` to Cartesian coordinates on the HSL bicone
/// (continuous at black `l = 0` and white `l = 1`).
fn hsl_to_bicone([h, s, l]: [f64; 3]) -> [f64; 3] {
    let radius = s * l.min(1. - l);
    let (sin_h, cos_h) = h.sin_cos();
    [radius * cos_h, radius * sin_h, l]
}

#[derive(Clone, Copy, Debug)]
pub struct Color([f64; 3]);

impl Index<usize> for Color {
    type Output = f64;
    fn index(&'_ self, i: usize) -> &'_ Self::Output {
        &self.0[i]
    }
}

impl From<[f64; 3]> for Color {
    fn from(color: [f64; 3]) -> Self {
        Self(color)
    }
}

impl AsRef<[f64; 3]> for Color {
    fn as_ref(&self) -> &[f64; 3] {
        &self.0
    }
}

impl From<Color> for [u8; 3] {
    fn from(c: Color) -> Self {
        [
            (c[0] * 255.).round() as u8,
            (c[1] * 255.).round() as u8,
            (c[2] * 255.).round() as u8,
        ]
    }
}

impl Display for Color {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "#{:02x}{:02x}{:02x}",
            (self[0] * 255.).round() as u8,
            (self[1] * 255.).round() as u8,
            (self[2] * 255.).round() as u8
        )
    }
}

pub enum ColorParseError {
    Int(ParseIntError),
    Length(usize),
    MissingPound,
}

impl fmt::Display for ColorParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(e) => write!(f, "{e}"),
            Self::Length(l) => write!(f, "Unexpected length {l} should be 3 or 6"),
            Self::MissingPound => write!(f, "Color should be preceded by a pound symbol"),
        }
    }
}

impl From<ParseIntError> for ColorParseError {
    fn from(e: ParseIntError) -> Self {
        Self::Int(e)
    }
}

impl FromStr for Color {
    type Err = ColorParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        if let Some(hex) = input.strip_prefix('#') {
            let parsed = u32::from_str_radix(hex, 16)?;
            let mut res = [0.; 3];
            match hex.len() {
                3 => {
                    for (i, res_i) in res.iter_mut().enumerate() {
                        // Hex shorthand: convert 0xFFF into 1.0, 1.0, 1.0
                        let digit = (parsed >> (8 - 4 * i) & 0xF) as u8;
                        *res_i = (digit << 4 | digit) as f64 / 255.;
                    }
                }
                6 => {
                    for (i, res_i) in res.iter_mut().enumerate() {
                        *res_i = ((parsed >> (16 - 8 * i) & 0xFF) as u8) as f64 / 255.;
                    }
                }
                other => return Err(ColorParseError::Length(other)),
            }
            Ok(Self(res))
        } else {
            Err(ColorParseError::MissingPound)
        }
    }
}
