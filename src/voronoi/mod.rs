use std::{fmt::Debug, hash::Hash, iter::once, num::NonZeroUsize};

use lyon_geom::{Angle, Line, LineSegment, Point, Vector, euclid::Vector2D, point};
use ndarray::{IxDyn, par_azip, prelude::*};
use num_traits::{FromPrimitive, PrimInt, Signed};
use rustc_hash::FxHashSet as HashSet;

use crate::{get_slice_info_for_offset, kbn_summation, math::abs_distance_squared};

/// Convex Hull
pub mod hull;

/// An arbitrary Voronoi site with up to N dimensions.
pub trait Site<const N: usize, T: PrimInt + FromPrimitive + Debug> {
    fn dist(&self, point: [T; N]) -> f64;
    fn seeds(&self, dimensions: &[NonZeroUsize; N]) -> Vec<[T; N]>;
}

/// 0D site (point)
impl<const N: usize, T> Site<N, T> for [T; N]
where
    T: PrimInt + Signed + FromPrimitive + Debug,
{
    fn dist(&self, point: [T; N]) -> f64 {
        abs_distance_squared(*self, point)
            .to_f64()
            .expect("distance fits in f64")
    }
    fn seeds(&self, _dimensions: &[NonZeroUsize; N]) -> Vec<[T; N]> {
        vec![*self]
    }
}

pub struct AnnotatedSite<const N: usize, T, U> {
    pub site: [T; N],
    pub annotation: U,
}

impl<const N: usize, T, U> Site<N, T> for AnnotatedSite<N, T, U>
where
    T: PrimInt + Signed + FromPrimitive + Debug,
{
    fn dist(&self, point: [T; N]) -> f64 {
        abs_distance_squared(self.site, point)
            .to_f64()
            .expect("distance fits in f64")
    }
    fn seeds(&self, _dimensions: &[NonZeroUsize; N]) -> Vec<[T; N]> {
        vec![self.site]
    }
}

/// 1D site (line segment)
impl<T> Site<2, T> for LineSegment<f64>
where
    T: PrimInt + FromPrimitive + Debug + Hash,
{
    /// Straight line distance from p to the closest point on the line
    fn dist(&self, p: [T; 2]) -> f64 {
        let p = vertex_to_point(&p);
        let square_length = self.to_vector().square_length();
        if square_length.abs() <= f64::EPSILON {
            return (p - self.from).square_length();
        }

        let t = ((p - self.from).dot(self.to - self.from) / square_length).clamp(0., 1.);

        (p - self.sample(t)).square_length()
    }

    /// All integer points close to the line
    fn seeds(&self, &[width, height]: &[NonZeroUsize; 2]) -> Vec<[T; 2]> {
        let mut seeds = HashSet::default();

        let max_x = (width.get() - 1) as f64;
        let max_y = (height.get() - 1) as f64;

        seeds.extend([self.from, self.to].into_iter().map(|endpoint| {
            [
                T::from_f64(endpoint.x.round().clamp(0., max_x)).expect("clamped x fits in T"),
                T::from_f64(endpoint.y.round().clamp(0., max_y)).expect("clamped y fits in T"),
            ]
        }));

        let dx = self.to.x - self.from.x;
        if dx.abs() > f64::EPSILON {
            let start_x = self.from.x.min(self.to.x).ceil().clamp(0., max_x) as usize;
            let end_x = self.from.x.max(self.to.x).floor().clamp(0., max_x) as usize;
            seeds.extend((start_x..=end_x).map(|x| {
                let t = ((x as f64 - self.from.x) / dx).clamp(0., 1.);
                let y = self.sample(t).y.round().clamp(0., max_y);
                [
                    T::from_usize(x).expect("x fits in T"),
                    T::from_f64(y).expect("clamped y fits in T"),
                ]
            }));
        }

        let dy = self.to.y - self.from.y;
        if dy.abs() > f64::EPSILON {
            let start_y = self.from.y.min(self.to.y).ceil().clamp(0., max_y) as usize;
            let end_y = self.from.y.max(self.to.y).floor().clamp(0., max_y) as usize;
            seeds.extend((start_y..=end_y).map(|y| {
                let t = ((y as f64 - self.from.y) / dy).clamp(0., 1.);
                let x = self.sample(t).x.round().clamp(0., max_x);
                [
                    T::from_f64(x).expect("clamped x fits in T"),
                    T::from_usize(y).expect("y fits in T"),
                ]
            }));
        }

        seeds.into_iter().collect()
    }
}

/// Given a set of sites in a bounding box from (0, 0) to (width, height),
/// return the assignment of coordinates in that box to their nearest neighbor
/// using the Jump Flooding Algorithm.
///
/// Colorless cells will be usize::MAX
///
/// Specifically, this is described in <https://www.comp.nus.edu.sg/~tants/jfa/i3d06.pdf>
pub fn jump_flooding_voronoi<
    S: Site<2, T> + Send + Sync,
    T: PrimInt + FromPrimitive + Debug + Send + Sync,
>(
    sites: &[S],
    dimensions: [NonZeroUsize; 2],
) -> Array<usize, IxDyn> {
    const N: usize = 2;
    if N != 2 {
        unimplemented!();
    }
    let dims = dimensions.map(NonZeroUsize::get);
    // use usize::MAX to represent colorless cells
    let mut grid = Array::from_elem(IxDyn(&dims), usize::MAX);

    if sites.is_empty() {
        return grid;
    }

    // Prime JFA with seeds
    for (color, site) in sites.iter().enumerate() {
        for seed in site.seeds(&dimensions) {
            let mut index = [0usize; N];
            let mut in_bounds = true;
            for ((dst, coord), dim) in index.iter_mut().zip(seed).zip(dims) {
                match coord.to_usize() {
                    Some(c) if c < dim => *dst = c,
                    _ => {
                        in_bounds = false;
                        break;
                    }
                }
            }
            if !in_bounds {
                continue;
            }
            if let Some(cell) = grid.get_mut(index.as_slice())
                && sites
                    .get(*cell)
                    .is_none_or(|existing| site.dist(seed) < existing.dist(seed))
            {
                *cell = color;
            }
        }
    }

    // Needed to parallelize JFA
    let [width, height] = dims;
    let positions = Array2::from_shape_fn((width, height), |(x, y)| {
        [
            T::from_usize(x).expect("x fits in T"),
            T::from_usize(y).expect("y fits in T"),
        ]
    });

    let mut scratchpad = grid.clone();

    // 1, n/2, n/4, ..., 2, 1, 1
    //
    // The pre 1-step at the beginning reduces occlusion.
    // The post 1-step  cleans up boundary and island artifacts.
    let max_dim = width.max(height);
    let initial_step = max_dim
        .checked_next_power_of_two()
        .map_or_else(|| (max_dim / 2).next_power_of_two(), |x| x / 2);
    let round_steps = once(1)
        .chain(std::iter::successors(
            (initial_step != 0).then_some(initial_step),
            |&step| (step > 1).then_some(step / 2),
        ))
        .chain(once(1));

    for round_step in round_steps {
        // Each grid point passes its contents on to (x+i, y+j) where i,j in {-round_step, 0, round_step}

        // This might look a bit weird... but it's JFA in parallel.
        // For each i,j it runs the jump on the entire image at once
        //
        // This works because JFA is linear:
        // If x,y will propagate to x+k,y+k, then x+1,y+1 will propagate to x+1+k,y+1+k
        for [x_dir, y_dir] in [
            [-1, -1],
            [0, -1],
            [1, -1],
            [-1, 0],
            [1, 0],
            [-1, 1],
            [0, 1],
            [1, 1],
        ] {
            if (x_dir != 0 && round_step >= width) || (y_dir != 0 && round_step >= height) {
                continue;
            }
            let center_slice_info =
                get_slice_info_for_offset(-x_dir * round_step as i32, -y_dir * round_step as i32);
            let kernel_slice_info =
                get_slice_info_for_offset(x_dir * round_step as i32, y_dir * round_step as i32);
            par_azip! {
                (dest in scratchpad.slice_mut(center_slice_info), sample in grid.slice(kernel_slice_info), here in positions.slice(center_slice_info)) {
                    *dest = match (sites.get(*sample), sites.get(*dest)) {
                        (Some(_), None) => *sample,
                        (Some(sample_site), Some(dest_site))
                            if sample_site.dist(*here) < dest_site.dist(*here) =>
                        {
                            *sample
                        }
                        _ => *dest,
                    };
                }
            };
        }
        grid.assign(&scratchpad);
    }

    grid
}

/// Converts a JFA-assigned color grid into a list of points assigned to each site
pub fn colors_to_assignments<const N: usize, S: Site<N, T>, T: PrimInt + FromPrimitive + Debug>(
    sites: &[S],
    grid: ArrayView<usize, IxDyn>,
) -> Vec<Vec<[T; N]>> {
    if sites.is_empty() {
        return vec![];
    }
    let expected_assignment_capacity = grid.len() / sites.len();
    let mut sites_to_points = vec![Vec::with_capacity(expected_assignment_capacity); sites.len()];
    grid.indexed_iter().for_each(|(idx, &site)| {
        if let Some(points) = sites_to_points.get_mut(site) {
            let mut t_idx = [T::zero(); N];
            for (dst, &coord) in t_idx.iter_mut().zip(idx.slice()) {
                *dst = T::from_usize(coord).expect("grid coordinate fits in T");
            }
            points.push(t_idx);
        }
    });
    sites_to_points
}

/// First and second order moments of a Voronoi cell
#[derive(Default, Debug)]
pub struct Moments {
    /// Sum of the values of points in the cell
    pub m00: f64,
    /// First order x moment
    pub m10: f64,
    /// First order y moment
    pub m01: f64,
    /// Second order xx central moment
    pub μ20: f64,
    /// Second order yy central moment
    pub μ02: f64,
    /// Second order xy central moment
    pub μ11: f64,
    /// Calculated centroid, may be `NaN`
    centroid: Point<f64>,
}

pub fn calculate_density<T: PrimInt>(image: ArrayView2<f64>, points: &[[T; 2]]) -> f64 {
    if points.is_empty() {
        return 0.;
    }
    kbn_summation! {
        for [x, y] in points => {
            'loop: {
                let x = x.to_usize().expect("point x is non-negative");
                let y = y.to_usize().expect("point y is non-negative");
                let value = image.get((x, y)).copied().expect("point is within image bounds");
            }
            m00 += value;
        }
    }
    m00 / points.len() as f64
}

pub fn calculate_centroid<T: PrimInt>(
    image: ArrayView2<f64>,
    points: &[[T; 2]],
) -> Option<Point<f64>> {
    kbn_summation! {
        for [x, y] in points => {
            'loop: {
                let x = x.to_usize().expect("point x is non-negative");
                let y = y.to_usize().expect("point y is non-negative");
                let value = image.get((x, y)).copied().expect("point is within image bounds");
                let x = x as f64;
                let y = y as f64;
            }
            m00 += value;
            m10 += x * value;
            m01 += y * value;
        }
    }
    if m00 < f64::EPSILON {
        None
    } else {
        Some(point(m10 / m00, m01 / m00))
    }
}

/// Hiller et al. Section 4 + Appendix B
#[inline]
fn calculate_moments<T: PrimInt>(image: ArrayView2<f64>, points: &[[T; 2]]) -> Moments {
    let mut moments = Moments::default();
    kbn_summation! {
        for [x, y] in points => {
            'loop: {
                let x = x.to_usize().expect("point x is non-negative");
                let y = y.to_usize().expect("point y is non-negative");
                let value = image.get((x, y)).copied().expect("point is within image bounds");
                let x = x as f64;
                let y = y as f64;
            }
            m00 += value;
            m10 += x * value;
            m01 += y * value;
        }
    }
    moments.m00 = m00;
    moments.m10 = m10;
    moments.m01 = m01;

    // Hiller et al. Appendix B mass centroid
    let centroid = point(moments.m10 / moments.m00, moments.m01 / moments.m00);
    moments.centroid = centroid;

    // Hiller et al. Appendix B central moments
    kbn_summation! {
        for [x, y] in points => {
            'loop: {
                let x = x.to_usize().expect("point x is non-negative");
                let y = y.to_usize().expect("point y is non-negative");
                let value = image.get((x, y)).copied().expect("point is within image bounds");
                let x = x as f64;
                let y = y as f64;
            }
            μ20 += (x - centroid.x).powi(2) * value;
            μ02 += (y - centroid.y).powi(2) * value;
            μ11 += (x - centroid.x) * (y - centroid.y) * value;
        }
    }
    moments.μ20 = μ20;
    moments.μ02 = μ02;
    moments.μ11 = μ11;

    moments
}

/// Deussen et al 3.3 Beyond Stippling
#[derive(Default, Debug)]
pub struct CellProperties<T: PrimInt + Debug + Default> {
    pub moments: Moments,
    /// Density-based center of the cell
    pub centroid: Option<Point<f64>>,
    /// Orientation of cell's inertial axis
    pub phi_vector: Option<Vector<f64>>,
    /// Convex hull enclosing the cell
    pub hull: Option<Vec<[T; 2]>>,
    /// Used to determine the splitting direction
    pub phi_oriented_segment_through_centroid: Option<LineSegment<f64>>,
}

impl<T: PrimInt + FromPrimitive + Debug + Default> CellProperties<T> {
    /// Calculate properties of a Voronoi cell
    ///
    /// Points must be sorted by x-coordinate and tie-broken by y-coordinate
    pub fn calculate(image: ArrayView2<f64>, points: &[[T; 2]]) -> Self {
        let mut cell_properties = Self {
            moments: calculate_moments(image, points),
            ..Default::default()
        };

        let moments = &cell_properties.moments;

        // Any calculation here is pointless
        if moments.m00 <= f64::EPSILON {
            return cell_properties;
        }
        let centroid = moments.centroid;
        cell_properties.centroid = Some(moments.centroid);

        // Hiller et al. Appendix B Equation 5
        let phi = Angle::radians(0.5 * (2.0 * moments.μ11).atan2(moments.μ20 - moments.μ02));
        let phi_vector = Vector2D::from_angle_and_length(phi, 1.);
        cell_properties.phi_vector = Some(phi_vector);

        const HULL_EPSILON: f64 = 1e-8;
        let radius = (points.len() as f64 / std::f64::consts::PI).sqrt();
        let fallback_segment = LineSegment {
            from: centroid + phi_vector * radius,
            to: centroid - phi_vector * radius,
        };

        if points.len() >= 3 {
            let hull = hull::convex_hull(points);
            let vertex_it = hull.iter().map(vertex_to_point);
            let edges_it = vertex_it
                .clone()
                .zip(vertex_it.clone().skip(1))
                .chain(
                    hull.last()
                        .filter(|_| hull.len() > 1)
                        .map(vertex_to_point)
                        .zip(hull.first().map(vertex_to_point)),
                )
                .map(|(from, to)| LineSegment { from, to });

            // Hull may not be valid if the points are colinear
            if hull.len() >= 3 {
                let phi_line = Line {
                    point: centroid,
                    vector: phi_vector,
                };

                let centroid_is_vertex = vertex_it
                    .clone()
                    .any(|vertex| vertex.distance_to(centroid) < HULL_EPSILON);
                let centroid_on_edge = edges_it
                    .clone()
                    .any(|edge| edge.to_line().distance_to_point(&centroid) < HULL_EPSILON);

                let mut edge_intersections_with_phi_line = edges_it
                    .clone()
                    .filter_map(|edge| {
                        edge.line_intersection(&phi_line).or_else(|| {
                            // Edge case where line segments are not inclusive of their endpoints
                            if phi_line.distance_to_point(&edge.to) < HULL_EPSILON {
                                Some(edge.to)
                            } else {
                                None
                            }
                        })
                    })
                    .collect::<Vec<_>>();

                // We may see more than 2 intersections if:
                // * Phi line intersects voronoi cell at a vertex, thus intersecting two edges of its hull
                // * Floating point accuracy problems
                edge_intersections_with_phi_line
                    .sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
                edge_intersections_with_phi_line.dedup_by(|a, b| a.distance_to(*b) < HULL_EPSILON);
                edge_intersections_with_phi_line
                    .sort_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
                edge_intersections_with_phi_line.dedup_by(|a, b| a.distance_to(*b) < HULL_EPSILON);

                cell_properties.phi_oriented_segment_through_centroid = Some(
                    match (
                        centroid_is_vertex,
                        centroid_on_edge,
                        edge_intersections_with_phi_line.as_slice(),
                    ) {
                        (_, _, [left, right]) => LineSegment {
                            from: *left,
                            to: *right,
                        },
                        (false, false, other) => {
                            #[cfg(debug_assertions)]
                            to_svg(&hull, centroid, phi_vector, other);
                            if let [from, to, ..] = other {
                                LineSegment {
                                    from: *from,
                                    to: *to,
                                }
                            } else {
                                fallback_segment
                            }
                        }
                        (true, false, _other) => {
                            #[cfg(debug_assertions)]
                            to_svg(&hull, centroid, phi_vector, _other);
                            fallback_segment
                        }
                        (false, true, _other) | (true, true, _other) => {
                            // Centroid is at a vertex or on an edge.
                            // Try to expand the segment to maximal length.
                            let mut vertices_on_phi_line = vertex_it
                                .clone()
                                .filter(|v| phi_line.distance_to_point(v) < HULL_EPSILON)
                                .collect::<Vec<_>>();
                            vertices_on_phi_line
                                .sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
                            match vertices_on_phi_line.as_slice() {
                                [] => {
                                    #[cfg(debug_assertions)]
                                    to_svg(&hull, centroid, phi_vector, _other);
                                    fallback_segment
                                }
                                [single] => LineSegment {
                                    from: *single,
                                    to: *single,
                                },
                                [first, .., last] => LineSegment {
                                    from: *first,
                                    to: *last,
                                },
                            }
                        }
                    },
                );
                cell_properties.hull = Some(hull);
            } else if let [first, last] = hull.as_slice() {
                cell_properties.phi_oriented_segment_through_centroid = Some(LineSegment {
                    from: vertex_to_point(first),
                    to: vertex_to_point(last),
                });
            } else {
                cell_properties.phi_oriented_segment_through_centroid = Some(fallback_segment);
            }
        } else {
            cell_properties.phi_oriented_segment_through_centroid = Some(fallback_segment);
        }

        cell_properties
    }
}

/// Debugging function for visualizing [`CellProperties::calculate`]
#[cfg(debug_assertions)]
fn to_svg<T: PrimInt + Debug>(
    hull: &[[T; 2]],
    centroid: Point<f64>,
    phi_vector: Vector<f64>,
    edge_intersections_with_phi_line: &[Point<f64>],
) {
    use std::{fmt::Write, io::Write as IoWrite};

    use tracing::info;
    let mut path = String::new();
    if let Some([x, y]) = hull.first() {
        write!(path, "M{x:?},{y:?} ").expect("writing to String cannot fail");
    }
    if hull.len() >= 2 {
        path += "L";
    }
    for [x, y] in hull.iter().skip(1) {
        write!(path, "{x:?},{y:?} ").expect("writing to String cannot fail");
    }
    if hull.len() >= 3 {
        path += "Z";
    }

    let [cx, cy] = centroid.to_array();
    let [p1x, p1y] = (centroid + phi_vector * -10.).to_array();
    let [p2x, p2y] = (centroid + phi_vector * 10.).to_array();
    let mut minx = p1x.min(p2x);
    let mut miny = p1y.min(p2y);
    let mut maxx = p1x.max(p2x);
    let mut maxy = p1y.max(p2y);
    for point in hull {
        let px = point[0].to_f64().expect("hull coordinate fits in f64");
        let py = point[1].to_f64().expect("hull coordinate fits in f64");
        maxx = maxx.max(px);
        maxy = maxy.max(py);
        minx = minx.min(px);
        miny = miny.min(py);
    }
    minx -= 2.;
    miny -= 2.;
    maxx += 2.;
    maxy += 2.;
    let mut f = std::fs::File::create(format!("/tmp/foo{},{}.svg", centroid.x, centroid.y))
        .expect("failed to create debug SVG");
    info!(
        "This is weird /tmp/foo{},{}.svg {}",
        centroid.x,
        centroid.y,
        edge_intersections_with_phi_line.len()
    );
    let mut intersections = String::default();
    for Point { x: tox, y: toy, .. } in edge_intersections_with_phi_line {
        write!(
            intersections,
            r#"<circle stroke="blue" cx="{tox}" cy="{toy}" r="0.5"/>"#
        )
        .expect("writing to String cannot fail");
    }
    let width = maxx - minx;
    let height = maxy - miny;
    write!(
        f,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg fill-opacity="0" stroke-width="0.5" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}mm" height="{height}mm" viewBox="{minx} {miny} {maxx} {maxy}" version="1.1">
<path stroke="black" d="{path}"/>
<path stroke="green" d="M{p1x},{p1y} L{p2x},{p2y}"/>
{intersections}
<circle stroke="red" cx="{cx}" cy="{cy}" r="0.5"/>
</svg>"#,
    )
    .expect("failed to write debug SVG");
}

/// Convenience function for making a float point from an integer point
fn vertex_to_point<T: PrimInt>(vertex: &[T; 2]) -> Point<f64> {
    point(
        vertex[0].to_f64().expect("vertex x fits in f64"),
        vertex[1].to_f64().expect("vertex y fits in f64"),
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::jump_flooding_voronoi;
    use crate::math::abs_distance_squared;

    #[test]
    fn test_jump_flooding_voronoi() {
        const WIDTH: usize = 256;
        const HEIGHT: usize = 256;
        let sites = [
            [0, 0],
            [0, HEIGHT as i64 - 1],
            [WIDTH as i64 - 1, 0],
            [WIDTH as i64 - 1, HEIGHT as i64 - 1],
            [WIDTH as i64 / 2, HEIGHT as i64 / 2],
        ];
        let assignments = jump_flooding_voronoi(
            &sites,
            [
                NonZeroUsize::new(WIDTH).unwrap(),
                NonZeroUsize::new(HEIGHT).unwrap(),
            ],
        );
        for j in 0..HEIGHT {
            for i in 0..WIDTH {
                let min_distance = sites
                    .iter()
                    .map(|site| abs_distance_squared(*site, [i as i64, j as i64]))
                    .min()
                    .unwrap();
                let assigned = assignments.get([i, j].as_slice()).copied().unwrap();
                let actual_distance =
                    abs_distance_squared(*sites.get(assigned).unwrap(), [i as i64, j as i64]);

                // Don't check the assigned site because of distance ties
                assert_eq!(min_distance, actual_distance);
            }
        }
    }
}
