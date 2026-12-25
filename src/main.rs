#![warn(
    clippy::from_iter_instead_of_collect,
    clippy::manual_midpoint,
    clippy::unnecessary_semicolon,
    clippy::uninlined_format_args,
    clippy::semicolon_if_nothing_returned,
    clippy::redundant_closure_for_method_calls,
    clippy::needless_for_each,
    clippy::map_unwrap_or,
    clippy::float_cmp,
    clippy::index_refutable_slice
)]
#![deny(clippy::indexing_slicing)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use std::{
    env,
    fmt::Debug,
    fs::File,
    io::{self, Read},
    path::PathBuf,
    str::FromStr,
    vec,
};

use cairo::{Context, SvgUnit};
use clap::{Parser, ValueEnum};
use dither::{Dither, FloydSteinberg};
use image::ImageReader;
#[cfg(debug_assertions)]
use image::{Rgb, RgbImage};
use ndarray::{SliceInfo, SliceInfoElem, prelude::*};
use serde::{Deserialize, Serialize};
use tracing::{info, level_filters::LevelFilter, warn};
use uom::si::{
    f64::Length,
    length::{inch, millimeter},
};

use crate::{color::Color, render::render_stipple_based};

/// Adjust image color
mod color;
/// Dither an image given a predefined set of colors
mod dither;
/// Image filter algorithms (i.e. Sobel operator, FDoG, ETF)
mod filter;
/// Graph algorithms
mod graph;
/// Pure math routines
mod math;
/// Constrained global optimization algorithms
mod optimize;
/// Routines for creating the final SVG using [Cairo](cairographics.org)
mod render;
/// Construct the [Voronoi diagram](https://en.wikipedia.org/wiki/Voronoi_diagram) and calculate related properties
mod voronoi;

#[derive(Parser, Debug, Deserialize, Serialize)]
#[command(author, about)]
struct Opt {
    /// A path to an image, else reads from stdin
    file: Option<PathBuf>,

    #[arg(long)]
    config: Option<PathBuf>,

    /// Determines the scaling of the output SVG
    #[arg(long, alias = "dpi", default_value = "96.")]
    dots_per_inch: f64,

    /// Color model to use for additive coloring
    #[arg(long, default_value = "cielab", ignore_case = true)]
    color_model: ColorModel,

    /// Coloring method to use
    #[arg(long, default_value = "vector", ignore_case = true)]
    color_method: ColorMethod,

    /// SVG drawing style
    #[arg(long, default_value = "mst", ignore_case = true)]
    style: Style,

    /// The drawing implement(s) used by your plotter
    #[arg(long = "implement", ignore_case = true)]
    implements: Vec<Implement>,

    /// Super-sampling factor for finer detail control
    #[arg(long, default_value = "1")]
    super_sample: usize,

    /// Output file path (overwrites old files), else writes to stdout
    #[arg(short, long)]
    out: Option<PathBuf>,
}

#[derive(ValueEnum, Deserialize, Serialize, Debug, Clone, Copy)]
#[value(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum ColorModel {
    Cielab,
    Rgb,
}

#[derive(ValueEnum, Deserialize, Serialize, Debug, Clone, Copy)]
#[value(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum ColorMethod {
    Dither,
    Vector,
}

#[derive(ValueEnum, Deserialize, Serialize, Debug, Clone, Copy)]
#[value(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Stipple,
    EdgesPlusHatching,
    Tsp,
    Mst,
    Triangulation,
    Voronoi,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub enum Implement {
    Pen {
        diameter: Length,
        #[serde(with = "serde_with::rust::display_fromstr")]
        color: Color,
    },
    Pencil,
    Marker,
}

impl FromStr for Implement {
    type Err = serde_json::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        serde_json::from_str(s)
    }
}

fn main() -> io::Result<()> {
    if env::var("RUST_LOG").is_err() {
        // SAFETY: no multi-threading at this invocation point.
        unsafe { env::set_var("RUST_LOG", "raster2svg=info") }
    }
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(LevelFilter::DEBUG)
            .compact()
            .finish(),
    )
    .expect("global tracing subscriber should not already be set");

    let opt = parse_opts()?;
    let image = load_image(&opt.file)?;
    let palette = palette_from_implements(&opt.implements);
    let mut image_in_implements =
        apply_color_method(image.view(), opt.color_method, opt.color_model, &palette);
    linearize(&mut image_in_implements, opt.style);
    draw(image_in_implements.view(), &opt);
    Ok(())
}

fn parse_opts() -> io::Result<Opt> {
    let mut opt = Opt::parse();
    if let Some(config) = opt.config {
        let mut config = serde_json::from_reader::<_, Opt>(File::open(&config)?)?;
        config.file = opt.file.or(config.file);
        config.out = opt.out.or(config.out);
        config.implements.append(&mut opt.implements);
        Ok(config)
    } else {
        Ok(opt)
    }
}

fn load_image(file: &Option<PathBuf>) -> io::Result<Array2<[f64; 3]>> {
    let image = match file {
        Some(filepath) => ImageReader::open(filepath)?.decode(),
        None => {
            info!("Reading from stdin");
            let mut bytes = vec![];
            io::stdin().read_to_end(&mut bytes)?;
            let cursor = io::Cursor::new(bytes);
            ImageReader::new(cursor).decode()
        }
    }
    .expect("not an image")
    .to_rgb16();

    Ok(Array2::from_shape_fn(
        (image.width() as usize, image.height() as usize),
        |(x, y)| {
            image
                .get_pixel(x as u32, y as u32)
                .0
                .map(|p| p as f64 / u16::MAX as f64)
        },
    ))
}

fn palette_from_implements(implements: &[Implement]) -> Vec<Color> {
    implements
        .iter()
        .map(|implement| {
            if let Implement::Pen { color, .. } = implement {
                *color
            } else {
                unimplemented!()
            }
        })
        .collect()
}

fn apply_color_method(
    image: ArrayView2<[f64; 3]>,
    color_method: ColorMethod,
    color_model: ColorModel,
    palette: &[Color],
) -> Array3<f64> {
    match color_method {
        ColorMethod::Dither => {
            let (width, height) = image.dim();
            let image_in_color_model = color_model.convert(image);
            let implements_in_color_model = palette
                .iter()
                .map(|c| color_model.convert_single(c))
                .collect::<Vec<_>>();
            let mut image_in_implements = Array3::<f64>::zeros((palette.len(), width, height));
            if !matches!(color_model, ColorModel::Rgb) {
                warn!("Non-rgb color model + dither doesn't work well");
            }
            // Add white for background
            let colors_float = implements_in_color_model
                .into_iter()
                .chain(std::iter::once(
                    color_model.convert_single(&Color::from([1.; 3])),
                ))
                .collect::<Vec<_>>();
            let dithered = FloydSteinberg.dither(image_in_color_model.view(), &colors_float);
            #[cfg(debug_assertions)]
            let mut buf = RgbImage::new(width as u32, height as u32);
            for ((x, y), &k) in dithered.indexed_iter() {
                if let Some(&color) = palette.get(k) {
                    #[cfg(debug_assertions)]
                    buf.put_pixel(x as u32, y as u32, Rgb(color.into()));
                    if let Some(slot) = image_in_implements.get_mut((k, x, y)) {
                        *slot = 1.0;
                    }
                } else {
                    #[cfg(debug_assertions)]
                    buf.put_pixel(x as u32, y as u32, Rgb([255; 3]));
                }
            }
            #[cfg(debug_assertions)]
            buf.save("x.png")
                .expect("failed to save debug dither image");
            image_in_implements
        }
        ColorMethod::Vector => color_model.approximate(image, palette),
    }
}

/// Linearize color mapping for line drawings
fn linearize(image: &mut Array3<f64>, style: Style) {
    if matches!(style, Style::Tsp | Style::Mst) {
        image.mapv_inplace(|v| v.powi(2));
    } else if matches!(style, Style::Triangulation | Style::Voronoi) {
        image.mapv_inplace(|v| v.powi(3));
    }
}

fn draw(image_in_implements: ArrayView3<f64>, opt: &Opt) {
    let mm_per_inch = Length::new::<inch>(1.).get::<millimeter>();
    let dots_per_mm = opt.dots_per_inch / mm_per_inch;

    let width =
        (image_in_implements.raw_dim()[1] as f64 / dots_per_mm / opt.super_sample as f64).round();
    let height =
        (image_in_implements.raw_dim()[2] as f64 / dots_per_mm / opt.super_sample as f64).round();

    let mut surf = match &opt.out {
        Some(_) => cairo::SvgSurface::new(width, height, opt.out.as_ref())
            .expect("failed to create SVG surface"),
        None => cairo::SvgSurface::for_stream(width, height, std::io::stdout())
            .expect("failed to create stdout SVG surface"),
    };
    surf.set_document_unit(SvgUnit::Mm);
    let ctx = Context::new(&surf).expect("failed to create Cairo context");

    ctx.set_source_rgb(1., 1., 1.);
    ctx.rectangle(0., 0., width, height);
    ctx.fill().expect("failed to fill SVG background");

    match opt.style {
        Style::Stipple | Style::Tsp | Style::Mst | Style::Triangulation | Style::Voronoi => {
            render_stipple_based(
                image_in_implements.view(),
                &opt.implements
                    .iter()
                    .map(|implement| {
                        if let Implement::Pen { diameter, .. } = implement {
                            *diameter
                        } else {
                            todo!()
                        }
                    })
                    .collect::<Vec<_>>(),
                opt.dots_per_inch,
                &opt.implements
                    .iter()
                    .map(|implement| {
                        if let Implement::Pen { color, .. } = implement {
                            *color
                        } else {
                            todo!()
                        }
                    })
                    .collect::<Vec<_>>(),
                opt.super_sample,
                opt.style,
                &ctx,
            );
        }
        Style::EdgesPlusHatching => {
            todo!()
            //             render_fdog_based(
            //                 image_in_implements.slice(s![k, .., ..]),
            //                 opt.super_sample,
            //                 implement_diameter_in_pixels,
            //                 opt.style,
            //                 &ctx,
            //                 {
            //                     let mut mat = Matrix::identity();
            //                     mat.scale(
            //                         1.0 / dots_per_mm / opt.super_sample as f64,
            //                         1.0 / dots_per_mm / opt.super_sample as f64,
            //                     );
            //                     mat
            //                 },
            //             )
        }
    }
}

/// Utility function for applying windowed offset functions like convolution on a 2D ndarray array
#[inline]
pub(crate) fn get_slice_info_for_offset(
    x: i32,
    y: i32,
) -> SliceInfo<[SliceInfoElem; 2], Dim<[usize; 2]>, Dim<[usize; 2]>> {
    match (x.signum(), y.signum()) {
        (-1, -1) => s![..x, ..y],
        (0, -1) => s![.., ..y],
        (-1, 0) => s![..x, ..],
        (0, 0) => s![.., ..],
        (1, 0) => s![x.., ..],
        (0, 1) => s![.., y..],
        (-1, 1) => s![..x, y..],
        (1, -1) => s![x.., ..y],
        (1, 1) => s![x.., y..],
        _ => unreachable!(),
    }
}
