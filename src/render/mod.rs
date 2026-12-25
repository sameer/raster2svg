use std::{num::NonZeroUsize, sync::Once};

use cairo::{Context, LineCap, LineJoin, Matrix};
use lyon_geom::{Point, point};
use ndarray::prelude::*;
use rand::{RngExt, rng};
use spade::delaunay::IntDelaunayTriangulation;
use tracing::{debug, info, warn};
use uom::si::{
    f64::Length,
    length::{inch, millimeter},
};

use crate::{
    Style,
    color::Color,
    graph::{mst, tsp},
    voronoi::{
        AnnotatedSite, CellProperties, calculate_centroid, calculate_density,
        colors_to_assignments, jump_flooding_voronoi,
    },
};

pub mod fdog;

/// Run an algorithm to produce a stippling and customize the output according to the desired style.
///
/// TODO: implement is assumed to be circular, can this support non-circular implements?
pub fn render_stipple_based(
    class_images: ArrayView3<f64>,
    pens: &[(Length, Color)],
    dots_per_inch: f64,
    super_sample: usize,
    style: Style,
    max_tsp_edge_length: Option<Length>,
    ctx: &Context,
) -> Result<(), cairo::Error> {
    let (_, width, height) = class_images.dim();
    let (Some(width), Some(height)) = (NonZeroUsize::new(width), NonZeroUsize::new(height)) else {
        warn!("Image has zero width or height, skipping");
        return Ok(());
    };
    let dots_per_mm = dots_per_inch / Length::new::<inch>(1.).get::<millimeter>();
    let mut matrix = Matrix::identity();
    matrix.scale(
        1.0 / dots_per_mm / super_sample as f64,
        1.0 / dots_per_mm / super_sample as f64,
    );
    let implement_diameters_in_pixels = pens
        .iter()
        .map(|&(d, _)| d.get::<inch>() * dots_per_inch)
        .collect::<Vec<_>>();
    let class_to_sites =
        run_mlbg_stippling(class_images, &implement_diameters_in_pixels, super_sample);

    for ((image, &(implement_diameter, color)), mut voronoi_sites) in class_images
        .axis_iter(Axis(0))
        .zip(pens.iter())
        .zip(class_to_sites)
    {
        // On the off chance 2 sites end up being the same...
        voronoi_sites.sort_unstable();
        voronoi_sites.dedup();

        if voronoi_sites.len() < 3 {
            warn!(
                "Channel has too few vertices ({}) to draw, skipping",
                voronoi_sites.len()
            );
            continue;
        }
        info!("Visualizing {}", color);

        ctx.set_line_cap(LineCap::Round);
        ctx.set_line_join(LineJoin::Round);
        let [r, g, b] = *color.as_ref();
        ctx.set_source_rgb(r, g, b);
        ctx.set_line_width(implement_diameter.get::<millimeter>());

        match style {
            Style::Stipple => {
                debug!("Draw to svg");
                let radius_in_ss_pixels =
                    implement_diameter.get::<inch>() * dots_per_inch * super_sample as f64 / 2.0;
                ctx.set_matrix(matrix);
                for site in voronoi_sites {
                    ctx.new_sub_path();
                    ctx.arc(
                        site[0] as f64,
                        site[1] as f64,
                        radius_in_ss_pixels,
                        0.,
                        std::f64::consts::TAU,
                    );
                }
                ctx.set_matrix(Matrix::identity());
                ctx.fill()?;
            }
            Style::Voronoi => {
                debug!("Draw to svg");
                let sites_to_points = colors_to_assignments(
                    &voronoi_sites,
                    jump_flooding_voronoi(&voronoi_sites, [width, height]).view(),
                );
                for points in sites_to_points {
                    let properties = CellProperties::calculate(image, &points);
                    if let Some(hull) = properties.hull {
                        ctx.set_matrix(matrix);
                        if let Some(first) = hull.first() {
                            ctx.move_to(first[0] as f64, first[1] as f64);
                        }
                        for point in hull.iter().skip(1) {
                            ctx.line_to(point[0] as f64, point[1] as f64);
                        }
                        ctx.close_path();
                        ctx.set_matrix(Matrix::identity());
                        ctx.stroke()?;
                    }
                }
            }
            Style::Tsp => {
                let tsp = tsp::approximate_tsp(&voronoi_sites);
                let max_edge_len_sq_px = max_tsp_edge_length.map(|len| {
                    let px = len.get::<millimeter>() * dots_per_mm * super_sample as f64;
                    px * px
                });
                debug!("Draw to svg");
                ctx.set_matrix(matrix);
                if let Some(first) = tsp.first() {
                    ctx.move_to(first[0] as f64, first[1] as f64);
                }
                for edge in tsp.windows(2) {
                    if let [prev, next] = edge {
                        let lift = max_edge_len_sq_px.is_some_and(|max_sq| {
                            let dx = (next[0] - prev[0]) as f64;
                            let dy = (next[1] - prev[1]) as f64;
                            dx * dx + dy * dy > max_sq
                        });
                        if lift {
                            ctx.move_to(next[0] as f64, next[1] as f64);
                        } else {
                            ctx.line_to(next[0] as f64, next[1] as f64);
                        }
                    }
                }
                ctx.set_matrix(Matrix::identity());
                ctx.stroke()?;
            }
            Style::Triangulation | Style::Mst => {
                let mut delaunay = IntDelaunayTriangulation::with_tree_locate();
                for vertex in &voronoi_sites {
                    delaunay.insert([vertex[0], vertex[1]]);
                }

                if let Style::Triangulation = style {
                    debug!("Draw to svg");
                    ctx.set_matrix(matrix);
                    for edge in delaunay.edges() {
                        let from: &[i64; 2] = &edge.from();
                        let to: &[i64; 2] = &edge.to();
                        ctx.move_to(from[0] as f64, from[1] as f64);
                        ctx.line_to(to[0] as f64, to[1] as f64);
                    }
                    ctx.set_matrix(Matrix::identity());
                    ctx.stroke()?;
                } else {
                    let tree = mst::compute_mst(&delaunay);
                    debug!("Draw to svg");
                    ctx.set_matrix(matrix);
                    for edge in &tree {
                        ctx.move_to(edge[0][0] as f64, edge[0][1] as f64);
                        ctx.line_to(edge[1][0] as f64, edge[1][1] as f64);
                    }
                    ctx.set_matrix(Matrix::identity());
                    ctx.stroke()?;
                }
            }
            Style::EdgesPlusHatching => unreachable!(),
        }
    }
    Ok(())
}

/// Run Weighted Multi-Class Linde-Buzo-Gray Stippling and returns the per class stipples
///
/// TODO: implement is assumed to be circular, can this support non-circular implements?
///
/// <http://graphics.uni-konstanz.de/publikationen/Deussen2017LindeBuzoGray/WeightedLindeBuzoGrayStippling_authorversion.pdf>
/// <https://kops.uni-konstanz.de/bitstream/handle/123456789/55976/Schulz_2-3pieljazuoer1.pdf?sequence=1&isAllowed=y>
fn run_mlbg_stippling(
    class_images: ArrayView3<f64>,
    implement_diameters_in_pixels: &[f64],
    super_sample: usize,
) -> Vec<Vec<[i64; 2]>> {
    const INITIAL_HYSTERESIS: f64 = 0.6;
    const HYSTERESIS_DELTA: f64 = 0.01;
    const ZERO: Point<f64> = Point::new(0., 0.);

    let implement_areas = implement_diameters_in_pixels
        .iter()
        .copied()
        .map(|diameter| (diameter / 2.).powi(2) * std::f64::consts::PI)
        .collect::<Vec<_>>();
    let (classes, width, height) = class_images.dim();
    let (Some(width_nz), Some(height_nz)) = (NonZeroUsize::new(width), NonZeroUsize::new(height))
    else {
        return vec![vec![]; classes];
    };
    let dimensions = [width_nz, height_nz];
    let upper_bound = point((width - 1) as f64, (height - 1) as f64);
    let global_density_image = (classes > 1).then(|| class_images.sum_axis(Axis(0)));
    let mut rng = rng();
    let mut class_to_sites = (0..classes)
        .map(|_| {
            vec![[
                rng.random_range(0..(width as i64)),
                rng.random_range(0..height as i64),
            ]]
        })
        .collect::<Vec<_>>();

    for iteration in 0..140 {
        let current_hysteresis = INITIAL_HYSTERESIS + iteration as f64 * HYSTERESIS_DELTA;
        let remove_threshold = 1. - current_hysteresis / 2.;
        let split_threshold = 1. + current_hysteresis / 2.;

        let class_to_site_to_global_centroids = if let Some(global_density) = &global_density_image
        {
            debug!("Computing global cell centroids of all sites");
            let mut acc = class_to_sites
                .iter()
                .map(|voronoi_sites| vec![None; voronoi_sites.len()])
                .collect::<Vec<_>>();
            let global_sites = class_to_sites
                .iter()
                .enumerate()
                .flat_map(|(i, voronoi_sites)| {
                    voronoi_sites
                        .iter()
                        .copied()
                        .enumerate()
                        .map(move |(j, site)| AnnotatedSite {
                            site,
                            annotation: (i, j),
                        })
                })
                .collect::<Vec<_>>();
            let global_colored_pixels = jump_flooding_voronoi(&global_sites, dimensions);
            let global_sites_to_points =
                colors_to_assignments(&global_sites, global_colored_pixels.view());
            for (points, annotated_site) in global_sites_to_points.into_iter().zip(&global_sites) {
                if let Some(slot) = acc
                    .get_mut(annotated_site.annotation.0)
                    .and_then(|row| row.get_mut(annotated_site.annotation.1))
                {
                    *slot = calculate_centroid(global_density.view(), &points);
                }
            }
            acc
        } else {
            class_to_sites
                .iter()
                .map(|voronoi_sites| vec![None; voronoi_sites.len()])
                .collect()
        };

        let changed = Once::new();
        class_to_sites = (0..classes)
            // .into_par_iter()
            .map(|k| (k, class_images.slice(s![k, .., ..])))
            .zip(implement_areas.iter())
            .zip(class_to_sites.iter())
            .zip(class_to_site_to_global_centroids.iter())
            // .zip(implement_areas.par_iter())
            // .zip(class_to_sites.par_iter())
            // .zip(class_to_site_to_global_centroids.par_iter())
            .map(
                |((((k, class_image), implement_area), sites), site_to_global_centroid)| {
                    if sites.is_empty() {
                        return vec![];
                    }
                    debug!("JFA class {k}");
                    let colored_pixels = jump_flooding_voronoi(sites, dimensions);
                    let site_to_points = colors_to_assignments(sites, colored_pixels.view());
                    debug!("Assign class {k}");

                    let mut rng = rand::rng();
                    sites
                        // .par_iter()
                        // .zip(site_to_points.par_iter())
                        // .zip(site_to_global_centroid.par_iter())
                        .iter()
                        .zip(site_to_points.iter())
                        .zip(site_to_global_centroid.iter())
                        .flat_map(|((site, points), global_centroid)| {
                            let cell_properties = CellProperties::calculate(class_image.view(), points);
                            let moments = &cell_properties.moments;

                            // Density is very low, remove this point early
                            if moments.m00 <= f64::EPSILON {
                                changed.call_once(|| {});
                                return vec![];
                            }
                            // Schulz et al. (2021) Section 3.2: P = clamp(D - d_l, 0, 1) is the
                            // probability of moving toward the within-class centroid C_l (so sparse
                            // layers keep within-class blue noise while dense layers move toward
                            // the cross-class centroid C_G to avoid overlapping them).
                            let centroid = global_centroid
                                .filter(|_| {
                                    global_density_image.as_ref().is_some_and(|global_density| {
                                        let sum_class_densities =
                                            calculate_density(global_density.view(), points);
                                        let average_density =
                                            cell_properties.moments.m00 / points.len() as f64;
                                        let within_class_prob =
                                            (sum_class_densities - average_density).clamp(0., 1.);
                                        !rng.random_bool(within_class_prob)
                                    })
                                })
                                .or(cell_properties.centroid)
                                .expect("cell with positive mass has a centroid");
                            let scaled_density = moments.m00 / super_sample.pow(2) as f64;
                            let stipple_area = implement_area;

                            match (
                                scaled_density < remove_threshold * stipple_area,
                                scaled_density < split_threshold * stipple_area,
                                cell_properties.phi_oriented_segment_through_centroid,
                            ) {
                                // Below remove threshold, remove point
                                (true, _, _) => {
                                    changed.call_once(|| {});
                                    vec![]
                                }
                                // Below split threshold, keep as centroid
                                (false, true, _) | (_, _, None) => {
                                    let new_site = centroid
                                        .clamp(ZERO, upper_bound)
                                        .round()
                                        .cast::<i64>()
                                        .to_array();
                                    if *site != new_site {
                                        changed.call_once(|| {});
                                    }
                                    vec![new_site]
                                }
                                // Above split threshold, split along phi from the centroid
                                (false, false, Some(line_segment)) => {
                                    if line_segment.length() < f64::EPSILON {
                                        warn!("It shouldn't be possible to have a phi segment of 0 length here: {:?}", &cell_properties.centroid);
                                    }
                                    let left = line_segment
                                        .sample(1. / 3.)
                                        .clamp(ZERO, upper_bound)
                                        .round()
                                        .cast::<i64>()
                                        .to_array();
                                    let right = line_segment
                                        .sample(2. / 3.)
                                        .clamp(ZERO, upper_bound)
                                        .round()
                                        .cast::<i64>()
                                        .to_array();

                                    changed.call_once(|| {});
                                    if left == right {
                                        warn!(
                                            "Splitting a point produced the same point: {:?}",
                                            &cell_properties.centroid
                                        );
                                        vec![left]
                                    } else {
                                        vec![left, right]
                                    }
                                }
                            }
                        })
                        .collect()
                },
            )
            .collect();
        debug!(
            "Check stopping condition (iteration = {}, sites: {})",
            iteration,
            class_to_sites.iter().map(std::vec::Vec::len).sum::<usize>()
        );
        if !changed.is_completed() {
            break;
        }
    }

    class_to_sites
}
