use std::{
    convert::identity,
    fmt::Debug,
    marker::PhantomData,
    num::NonZeroUsize,
    ops::{Index, IndexMut, RangeInclusive},
    slice, vec,
};

use lyon_geom::{LineSegment, Point, point};
use num_traits::{PrimInt, ToPrimitive};
use rand::RngExt;
use rstar::{AABB, RTree, RTreeObject, primitives::GeomWithData};
use smallvec::SmallVec;
use tracing::debug;

/// Approximate an open-loop TSP solution using greedy nearest-neighbor initialization,
/// don't-look-bits local search (2-opt, Or-opt relocate, link swap), and R-tree crossing removal.
///
/// <https://www.mdpi.com/2076-3417/9/19/3985/pdf>
/// <https://tsp-basics.blogspot.com/2017/03/using-dont-look-bits-dlb-2-opt.html>
pub fn approximate_tsp<T: PrimInt + ToPrimitive + Debug>(vertices: &[[T; 2]]) -> Vec<[T; 2]> {
    if vertices.len() <= 2 {
        return vertices.to_vec();
    }

    let points: IndexedVec<VertexIndex, Point<f64>> = vertices
        .iter()
        .map(|v| {
            point(
                v[0].to_f64().expect("coordinate fits in f64"),
                v[1].to_f64().expect("coordinate fits in f64"),
            )
        })
        .collect();
    let point_tree = build_point_tree(&points);

    let mut tour = Tour::new_greedy_nearest_neighbor(&points, &point_tree);
    let candidate_neighbors = KNearestNeighbors::compute(&points, &point_tree);
    drop(point_tree);

    while tour.local_improvement(&candidate_neighbors) | (tour.remove_crossings() != 0) {}

    tour.into_vertices(vertices)
}

// ============================================================================
// Strongly-typed indexing
// ============================================================================

/// Index of an input vertex in the provided slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct VertexIndex(usize);

/// Index of a node in a [`Tour`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TourIndex(usize);

impl TourIndex {
    const MIN: Self = Self(0);

    fn range_inclusive(start: Self, end: Self) -> impl Iterator<Item = Self> {
        (start.0..=end.0).map(Self)
    }

    const fn as_usize(self) -> usize {
        self.0
    }
}

/// Index of an edge in a [`Tour`].
/// There are always `tour.len().saturating_sub(1)` edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeIndex(usize);

impl EdgeIndex {
    const fn start(self) -> TourIndex {
        TourIndex(self.0)
    }

    const fn end(self) -> TourIndex {
        TourIndex(self.0 + 1)
    }

    const fn nodes(self) -> [TourIndex; 2] {
        [self.start(), self.end()]
    }

    const fn node_range(self) -> RangeInclusive<TourIndex> {
        self.start()..=self.end()
    }

    const fn is_adjacent_or_equal(self, other: Self) -> bool {
        self.0.abs_diff(other.0) < 2
    }

    const fn as_usize(self) -> usize {
        self.0
    }
}

/// A `Vec<T>` indexed exclusively by a strongly-typed key `I`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct IndexedVec<I, T> {
    inner: Vec<T>,
    _marker: PhantomData<I>,
}

impl<I, T> IndexedVec<I, T> {
    fn from_vec(inner: Vec<T>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    fn filled_like<U: Clone>(&self, value: U) -> IndexedVec<I, U> {
        IndexedVec {
            inner: vec![value; self.inner.len()],
            _marker: PhantomData,
        }
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn iter(&self) -> slice::Iter<'_, T> {
        self.inner.iter()
    }

    fn as_slice(&self) -> &[T] {
        &self.inner
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.inner
    }
}

impl<I, T> FromIterator<T> for IndexedVec<I, T> {
    fn from_iter<Iter: IntoIterator<Item = T>>(iter: Iter) -> Self {
        Self {
            inner: Vec::from_iter(iter),
            _marker: PhantomData,
        }
    }
}

impl<I, T> IntoIterator for IndexedVec<I, T> {
    type Item = T;
    type IntoIter = vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.inner.into_iter()
    }
}

macro_rules! impl_indexed_vec {
    ($idx:ident) => {
        impl<T> Index<$idx> for IndexedVec<$idx, T> {
            type Output = T;

            fn index(&self, index: $idx) -> &Self::Output {
                self.inner.get(index.0).expect("typed index out of bounds")
            }
        }

        impl<T> IndexMut<$idx> for IndexedVec<$idx, T> {
            fn index_mut(&mut self, index: $idx) -> &mut Self::Output {
                self.inner
                    .get_mut(index.0)
                    .expect("typed index out of bounds")
            }
        }

        impl<T> Index<RangeInclusive<$idx>> for IndexedVec<$idx, T> {
            type Output = [T];

            fn index(&self, range: RangeInclusive<$idx>) -> &Self::Output {
                self.inner
                    .get(range.start().0..=range.end().0)
                    .expect("typed index range out of bounds")
            }
        }

        impl<T> IndexMut<RangeInclusive<$idx>> for IndexedVec<$idx, T> {
            fn index_mut(&mut self, range: RangeInclusive<$idx>) -> &mut Self::Output {
                self.inner
                    .get_mut(range.start().0..=range.end().0)
                    .expect("typed index range out of bounds")
            }
        }
    };
}

impl_indexed_vec!(VertexIndex);
impl_indexed_vec!(TourIndex);
impl_indexed_vec!(EdgeIndex);

impl<T> IndexedVec<VertexIndex, T> {
    fn enumerate(&self) -> impl Iterator<Item = (VertexIndex, &T)> {
        self.inner
            .iter()
            .enumerate()
            .map(|(i, item)| (VertexIndex(i), item))
    }

    fn map_enumerated<U>(
        &self,
        mut f: impl FnMut(VertexIndex, &T) -> U,
    ) -> IndexedVec<VertexIndex, U> {
        self.enumerate().map(|(i, item)| f(i, item)).collect()
    }
}

impl<T> IndexedVec<TourIndex, T> {
    fn rotated_indices_from(
        &self,
        start_offset: usize,
    ) -> impl Iterator<Item = TourIndex> + use<T> {
        let len = self.inner.len();
        let offset = start_offset.min(len);
        (offset..len).chain(0..offset).map(TourIndex)
    }

    fn last_index(&self) -> Option<TourIndex> {
        self.inner.len().checked_sub(1).map(TourIndex)
    }

    fn enumerate(&self) -> impl Iterator<Item = (TourIndex, &T)> {
        self.inner
            .iter()
            .enumerate()
            .map(|(i, item)| (TourIndex(i), item))
    }
}

impl<T> IndexedVec<EdgeIndex, T> {
    fn indices(&self) -> impl Iterator<Item = EdgeIndex> + use<T> {
        (0..self.inner.len()).map(EdgeIndex)
    }

    fn index_at(&self, index: usize) -> Option<EdgeIndex> {
        (index < self.inner.len()).then_some(EdgeIndex(index))
    }
}

// ============================================================================
// Spatial index & k-NN candidate lists
// ============================================================================

fn build_point_tree(
    points: &IndexedVec<VertexIndex, Point<f64>>,
) -> RTree<GeomWithData<[f64; 2], VertexIndex>> {
    RTree::bulk_load(
        points
            .enumerate()
            .map(|(vertex_index, &pt)| GeomWithData::new(pt.to_array(), vertex_index))
            .collect(),
    )
}

/// Precomputed list of nearest candidate neighbors for a vertex.
#[derive(Debug, Clone)]
struct KNearestNeighbors(SmallVec<[VertexIndex; Self::K]>);

impl KNearestNeighbors {
    const K: usize = 20;

    fn compute(
        points: &IndexedVec<VertexIndex, Point<f64>>,
        point_tree: &RTree<GeomWithData<[f64; 2], VertexIndex>>,
    ) -> IndexedVec<VertexIndex, Self> {
        points.map_enumerated(|vertex_index, &pt| {
            let mut neighbors = SmallVec::with_capacity(Self::K);
            for geom in point_tree.nearest_neighbor_iter(pt.to_array()) {
                let candidate = geom.data;
                if candidate != vertex_index {
                    neighbors.push(candidate);
                    if neighbors.len() == Self::K {
                        break;
                    }
                }
            }
            Self(neighbors)
        })
    }

    fn as_slice(&self) -> &[VertexIndex] {
        &self.0
    }
}

// ============================================================================
// Moves
// ============================================================================

/// Relocates the contiguous block of internal nodes between `before_block` and `after_block`
/// into `target_edge`, optionally reversing the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Relocate {
    before_block: EdgeIndex,
    after_block: EdgeIndex,
    target_edge: EdgeIndex,
    reversed: bool,
}

impl Relocate {
    fn new(
        before_block: EdgeIndex,
        after_block: EdgeIndex,
        target_edge: EdgeIndex,
        reversed: bool,
    ) -> Option<Self> {
        (before_block < after_block && !(before_block..=after_block).contains(&target_edge))
            .then_some(Self {
                before_block,
                after_block,
                target_edge,
                reversed,
            })
    }
}

/// Unlinks two non-adjacent edges and reverses the segment between them in-place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TwoOpt {
    first_edge: EdgeIndex,
    second_edge: EdgeIndex,
}

impl TwoOpt {
    fn new(edge_a: EdgeIndex, edge_b: EdgeIndex) -> Option<Self> {
        (!edge_a.is_adjacent_or_equal(edge_b)).then(|| Self {
            first_edge: edge_a.min(edge_b),
            second_edge: edge_a.max(edge_b),
        })
    }

    const fn reversed_nodes(self) -> RangeInclusive<TourIndex> {
        self.first_edge.end()..=self.second_edge.start()
    }

    const fn modified(self) -> [TourIndex; 4] {
        [
            self.first_edge.start(),
            self.first_edge.end(),
            self.second_edge.start(),
            self.second_edge.end(),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkSwapKind {
    Prefix,
    Suffix,
    Both,
}

/// Unlinks `split_edge` and reverses the prefix, suffix, or both to reconnect via open-tour endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LinkSwap {
    kind: LinkSwapKind,
    split_edge: EdgeIndex,
}

// ============================================================================
// Tour representation
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Edge {
    from: Point<f64>,
    to: Point<f64>,
    len: f64,
}

impl Edge {
    fn line_segment(&self) -> LineSegment<f64> {
        LineSegment {
            from: self.from,
            to: self.to,
        }
    }
}

impl RTreeObject for Edge {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_points(&[[self.from.x, self.from.y], [self.to.x, self.to.y]])
    }
}

/// Open-loop TSP tour with strongly-typed vertex, tour, and edge indexing.
struct Tour<'a> {
    inner: IndexedVec<TourIndex, VertexIndex>,
    /// Always 1 shorter than `inner`.
    lengths: IndexedVec<EdgeIndex, f64>,
    /// Cached sum of `lengths`.
    total_length: f64,

    /// Forward mapping from `VertexIndex` to its current `TourIndex`.
    positions: IndexedVec<VertexIndex, TourIndex>,
    points: &'a IndexedVec<VertexIndex, Point<f64>>,
}

impl Index<TourIndex> for Tour<'_> {
    type Output = VertexIndex;

    fn index(&self, index: TourIndex) -> &Self::Output {
        &self.inner[index]
    }
}

impl Index<VertexIndex> for Tour<'_> {
    type Output = TourIndex;

    fn index(&self, index: VertexIndex) -> &Self::Output {
        &self.positions[index]
    }
}

impl<'a> Tour<'a> {
    /// Minimum improvement necessary to accept a tour modification.
    const MIN_IMPROVEMENT: f64 = 1e-12;

    /// Builds an initial tour via greedy nearest-neighbor search.
    fn new_greedy_nearest_neighbor(
        points: &'a IndexedVec<VertexIndex, Point<f64>>,
        point_tree: &RTree<GeomWithData<[f64; 2], VertexIndex>>,
    ) -> Self {
        let mut visited = points.filled_like(false);
        let mut inner = Vec::with_capacity(points.len());

        let mut current = points[VertexIndex(0)];
        for _ in 0..points.len() {
            let Some(nearest) = point_tree
                .nearest_neighbor_iter(current.to_array())
                .find(|entry| !visited[entry.data])
            else {
                break;
            };
            visited[nearest.data] = true;
            current = points[nearest.data];
            inner.push(nearest.data);
        }

        Self::from_vertices(IndexedVec::from_vec(inner), points)
    }

    fn from_vertices(
        vertices: IndexedVec<TourIndex, VertexIndex>,
        points: &'a IndexedVec<VertexIndex, Point<f64>>,
    ) -> Self {
        let lengths: IndexedVec<EdgeIndex, f64> = vertices
            .as_slice()
            .array_windows::<2>()
            .map(|&[a, b]| (points[b] - points[a]).length())
            .collect();
        let total_length = lengths.iter().sum();

        let mut positions = points.filled_like(TourIndex::MIN);
        for (pos, &vertex_idx) in vertices.enumerate() {
            positions[vertex_idx] = pos;
        }

        Self {
            inner: vertices,
            lengths,
            total_length,
            positions,
            points,
        }
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn edge_count(&self) -> usize {
        self.lengths.len()
    }

    fn last(&self) -> TourIndex {
        self.inner.last_index().unwrap_or(TourIndex::MIN)
    }

    fn filled_like<U: Clone>(&self, value: U) -> IndexedVec<TourIndex, U> {
        self.inner.filled_like(value)
    }

    fn rotated_node_indices_from(
        &self,
        start_offset: usize,
    ) -> impl Iterator<Item = TourIndex> + use<> {
        self.inner.rotated_indices_from(start_offset)
    }

    fn edge_indices(&self) -> impl Iterator<Item = EdgeIndex> + use<> {
        self.lengths.indices()
    }

    fn checked_add_edges(&self, edge: EdgeIndex, offset: NonZeroUsize) -> Option<EdgeIndex> {
        edge.as_usize()
            .checked_add(offset.get())
            .and_then(|i| self.lengths.index_at(i))
    }

    fn exiting_edge(&self, tour_index: TourIndex) -> Option<EdgeIndex> {
        self.lengths.index_at(tour_index.as_usize())
    }

    fn entering_edge(&self, tour_index: TourIndex) -> Option<EdgeIndex> {
        tour_index
            .as_usize()
            .checked_sub(1)
            .and_then(|i| self.lengths.index_at(i))
    }

    fn point(&self, tour_index: TourIndex) -> Point<f64> {
        self.points[self.inner[tour_index]]
    }

    fn edge(&self, edge_index: EdgeIndex) -> Edge {
        Edge {
            from: self.point(edge_index.start()),
            to: self.point(edge_index.end()),
            len: self.lengths[edge_index],
        }
    }

    fn invalidate(&mut self, edge_index: EdgeIndex) {
        let from = self.point(edge_index.start());
        let to = self.point(edge_index.end());
        let new_len = (to - from).length();
        let len = &mut self.lengths[edge_index];
        self.total_length += new_len - *len;
        *len = new_len;
    }

    fn apply_relocate(&mut self, relocate: Relocate) {
        let before_block = relocate.before_block;
        let after_block = relocate.after_block;
        let target_edge = relocate.target_edge;
        let before_block_pos = before_block.as_usize();
        let after_block_pos = after_block.as_usize();
        let target_pos = target_edge.as_usize();
        let block_len = after_block_pos - before_block_pos;

        if relocate.reversed {
            self.inner[before_block.end()..=after_block.start()].reverse();
            if let Some(lengths) = self
                .lengths
                .as_mut_slice()
                .get_mut((before_block_pos + 1)..after_block_pos)
            {
                lengths.reverse();
            }
        }

        let (modified_nodes, invalidated_edges) = if target_edge > after_block {
            let range = before_block.end()..=target_edge.start();
            self.inner[range.clone()].rotate_left(block_len);
            if let Some(lengths) = self
                .lengths
                .as_mut_slice()
                .get_mut(before_block_pos..target_pos)
            {
                lengths.rotate_left(block_len);
            }
            let moved_before = self.lengths.index_at(target_pos - block_len);
            (range, [Some(before_block), moved_before, Some(target_edge)])
        } else {
            let range = target_edge.end()..=after_block.start();
            self.inner[range.clone()].rotate_right(block_len);
            if let Some(lengths) = self
                .lengths
                .as_mut_slice()
                .get_mut(target_pos..after_block_pos)
            {
                lengths.rotate_right(block_len);
            }
            let moved_after = self.lengths.index_at(target_pos + block_len);
            (range, [Some(target_edge), moved_after, Some(after_block)])
        };

        for tour_idx in TourIndex::range_inclusive(*modified_nodes.start(), *modified_nodes.end()) {
            let vertex_idx = self.inner[tour_idx];
            self.positions[vertex_idx] = tour_idx;
        }

        for edge in invalidated_edges.into_iter().flatten() {
            self.invalidate(edge);
        }
    }

    fn reverse_range(&mut self, range: RangeInclusive<TourIndex>) {
        let start = *range.start();
        let end = *range.end();

        self.inner[range].reverse();
        for tour_idx in TourIndex::range_inclusive(start, end) {
            let vertex_idx = self.inner[tour_idx];
            self.positions[vertex_idx] = tour_idx;
        }

        if let Some(slice) = self
            .lengths
            .as_mut_slice()
            .get_mut(start.as_usize()..end.as_usize())
        {
            slice.reverse();
        }

        if let Some(entering) = self.entering_edge(start) {
            self.invalidate(entering);
        }
        if let Some(exiting) = self.exiting_edge(end) {
            self.invalidate(exiting);
        }
    }

    fn apply_two_opt(&mut self, two_opt: TwoOpt) {
        self.reverse_range(two_opt.reversed_nodes());
    }

    fn apply_link_swap(&mut self, LinkSwap { kind, split_edge }: LinkSwap) {
        if matches!(kind, LinkSwapKind::Prefix | LinkSwapKind::Both) {
            self.reverse_range(TourIndex::MIN..=split_edge.start());
        }
        if matches!(kind, LinkSwapKind::Suffix | LinkSwapKind::Both) {
            self.reverse_range(split_edge.end()..=self.last());
        }
    }

    fn into_vertices<T: Copy>(self, vertices: &[[T; 2]]) -> Vec<[T; 2]> {
        self.inner
            .into_iter()
            .filter_map(|vertex_idx| vertices.get(vertex_idx.0).copied())
            .collect()
    }
}

// ============================================================================
// Local search with Don't-Look Bits (DLB)
// ============================================================================

struct DontLook(IndexedVec<VertexIndex, bool>);

impl DontLook {
    fn new(neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>) -> Self {
        Self(neighbors.filled_like(true))
    }

    fn enabled(&self, vertex_idx: VertexIndex) -> bool {
        self.0[vertex_idx]
    }

    fn disable(&mut self, vertex_idx: VertexIndex) {
        self.0[vertex_idx] = false;
    }

    fn enable(&mut self, tour: &Tour, tour_index_it: impl IntoIterator<Item = TourIndex>) {
        for tour_idx in tour_index_it {
            self.0[tour[tour_idx]] = true;
        }
    }
}

impl Tour<'_> {
    fn next_relocate_with_len_at(
        &self,
        before_block: EdgeIndex,
        block_len: NonZeroUsize,
        vertex_neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
    ) -> Option<Relocate> {
        let after_block = self.checked_add_edges(before_block, block_len)?;

        let edge_to_block_start = self.edge(before_block);
        let edge_at_block_end = self.edge(after_block);
        let start = edge_to_block_start.to;
        let end = edge_at_block_end.from;
        let unlink_saving = (edge_to_block_start.len + edge_at_block_end.len)
            - (edge_to_block_start.from - edge_at_block_end.to).length();

        let incident_edges = |idx: TourIndex| {
            self.exiting_edge(idx)
                .into_iter()
                .chain(self.entering_edge(idx))
        };

        let start_neighbors = vertex_neighbors[self[before_block.end()]]
            .as_slice()
            .iter()
            .map(|&v| self[v])
            .flat_map(incident_edges);
        let end_neighbors = vertex_neighbors[self[after_block.start()]]
            .as_slice()
            .iter()
            .map(|&v| self[v])
            .flat_map(incident_edges);

        for target_edge_idx in start_neighbors.chain(end_neighbors) {
            if (before_block..=after_block).contains(&target_edge_idx) {
                continue;
            }

            let target_edge = self.edge(target_edge_idx);
            let savings = target_edge.len + unlink_saving;

            let cost_normal = (target_edge.from - start).length() + (end - target_edge.to).length();
            let (cost, reversed) = if block_len.get() > 1 {
                let cost_reversed =
                    (target_edge.from - end).length() + (start - target_edge.to).length();
                if cost_normal <= cost_reversed {
                    (cost_normal, false)
                } else {
                    (cost_reversed, true)
                }
            } else {
                (cost_normal, false)
            };

            if savings - cost > Self::MIN_IMPROVEMENT {
                return Relocate::new(before_block, after_block, target_edge_idx, reversed);
            }
        }

        None
    }

    fn next_relocate_at(
        &self,
        before_block: EdgeIndex,
        vertex_neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
    ) -> Option<Relocate> {
        const MAX_BLOCK_LEN: NonZeroUsize = NonZeroUsize::new(3).unwrap();

        (NonZeroUsize::MIN..=MAX_BLOCK_LEN).find_map(|block_len| {
            self.next_relocate_with_len_at(before_block, block_len, vertex_neighbors)
        })
    }

    fn try_relocate(
        &mut self,
        tour_idx: TourIndex,
        neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
        dlb: &mut DontLook,
    ) -> bool {
        let Some(before_block) = self.entering_edge(tour_idx) else {
            return false;
        };
        let Some(relocate) = self.next_relocate_at(before_block, neighbors) else {
            return false;
        };

        dlb.enable(
            self,
            TourIndex::range_inclusive(relocate.before_block.start(), relocate.after_block.end())
                .chain(relocate.target_edge.nodes()),
        );
        self.apply_relocate(relocate);
        true
    }

    fn next_two_opt_at(
        &self,
        tour_index: TourIndex,
        vertex_neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
    ) -> Option<TwoOpt> {
        let neighbors = vertex_neighbors[self[tour_index]].as_slice();

        let exit_edge_candidates =
            self.exiting_edge(tour_index)
                .into_iter()
                .flat_map(|exit_edge| {
                    neighbors
                        .iter()
                        .filter_map(move |&neighbor| self.exiting_edge(self[neighbor]))
                        .map(move |neighbor_edge| (exit_edge, neighbor_edge))
                });

        let entry_edge_candidates =
            self.entering_edge(tour_index)
                .into_iter()
                .flat_map(|entry_edge| {
                    neighbors
                        .iter()
                        .filter_map(move |&neighbor| self.entering_edge(self[neighbor]))
                        .map(move |neighbor_edge| (entry_edge, neighbor_edge))
                });

        exit_edge_candidates.chain(entry_edge_candidates).find_map(
            |(edge_index_a, edge_index_b)| {
                let two_opt = TwoOpt::new(edge_index_a, edge_index_b)?;
                let edge_a = self.edge(edge_index_a);
                let edge_b = self.edge(edge_index_b);

                let savings = edge_a.len + edge_b.len;
                let cost = (edge_a.from - edge_b.from).length() + (edge_a.to - edge_b.to).length();

                (savings - cost > Self::MIN_IMPROVEMENT).then_some(two_opt)
            },
        )
    }

    fn try_two_opt(
        &mut self,
        tour_index: TourIndex,
        neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
        dlb: &mut DontLook,
    ) -> bool {
        let Some(two_opt) = self.next_two_opt_at(tour_index, neighbors) else {
            return false;
        };

        dlb.enable(self, two_opt.modified());
        self.apply_two_opt(two_opt);
        true
    }

    fn find_best_link_swap(&self) -> Option<LinkSwap> {
        let tour_start = self.point(TourIndex::MIN);
        let tour_end = self.point(self.last());

        self.edge_indices()
            .filter_map(|split_edge_idx| {
                let split_edge = self.edge(split_edge_idx);

                let (kind, best_improvement) = [
                    // Suffix reversal connects split_edge.from -> tour_end.
                    (
                        LinkSwapKind::Suffix,
                        split_edge.len - (split_edge.from - tour_end).length(),
                    ),
                    // Prefix reversal connects tour_start -> split_edge.to.
                    (
                        LinkSwapKind::Prefix,
                        split_edge.len - (tour_start - split_edge.to).length(),
                    ),
                    // Reversing both connects tour_start -> tour_end.
                    (
                        LinkSwapKind::Both,
                        split_edge.len - (tour_start - tour_end).length(),
                    ),
                ]
                .into_iter()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))?;

                (best_improvement > Self::MIN_IMPROVEMENT).then_some((
                    best_improvement,
                    LinkSwap {
                        kind,
                        split_edge: split_edge_idx,
                    },
                ))
            })
            .max_by(|(imp_a, _), (imp_b, _)| imp_a.total_cmp(imp_b))
            .map(|(_, mov)| mov)
    }

    fn try_link_swap(&mut self, dlb: &mut DontLook) -> bool {
        let Some(link_swap) = self.find_best_link_swap() else {
            return false;
        };

        if matches!(link_swap.kind, LinkSwapKind::Prefix | LinkSwapKind::Both) {
            dlb.enable(
                self,
                TourIndex::range_inclusive(TourIndex::MIN, link_swap.split_edge.start()),
            );
        }
        if matches!(link_swap.kind, LinkSwapKind::Suffix | LinkSwapKind::Both) {
            dlb.enable(
                self,
                TourIndex::range_inclusive(link_swap.split_edge.end(), self.last()),
            );
        }
        dlb.enable(self, link_swap.split_edge.nodes());
        self.apply_link_swap(link_swap);
        true
    }

    /// Local improvement of an open-loop tour using don't-look bits.
    fn local_improvement(
        &mut self,
        neighbors: &IndexedVec<VertexIndex, KNearestNeighbors>,
    ) -> bool {
        let tour_len = self.len();
        if tour_len < 3 {
            return false;
        }

        let mut dont_look = DontLook::new(neighbors);
        let mut rng = rand::rng();

        let mut moves = 0;
        for iteration in 0.. {
            let start_offset = rng.random_range(0..tour_len);
            let mut moves_in_iteration = 0;

            for tour_idx in self.rotated_node_indices_from(start_offset) {
                let vertex_idx = self[tour_idx];

                if !dont_look.enabled(vertex_idx) {
                    continue;
                }

                #[expect(
                    clippy::if_same_then_else,
                    reason = "Intentionally short-circuiting in different orders to set priority"
                )]
                let applied = if rng.random_bool(0.5) {
                    self.try_two_opt(tour_idx, neighbors, &mut dont_look)
                        || self.try_relocate(tour_idx, neighbors, &mut dont_look)
                } else {
                    self.try_relocate(tour_idx, neighbors, &mut dont_look)
                        || self.try_two_opt(tour_idx, neighbors, &mut dont_look)
                };

                if applied {
                    moves_in_iteration += 1;
                } else {
                    dont_look.disable(vertex_idx);
                }
            }

            if self.try_link_swap(&mut dont_look) {
                moves_in_iteration += 1;
            }

            debug!(
                "TSP DLB: iteration {iteration} applied {moves_in_iteration} moves, total dist: {:.6}",
                self.total_length
            );

            if moves_in_iteration == 0 {
                debug!("TSP DLB: converged after {iteration} iterations");
                break;
            }

            moves += moves_in_iteration;
        }

        moves != 0
    }

    // ============================================================================
    // Crossing removal
    // ============================================================================

    /// Removes edge crossings with 2-opt using an R-tree to find intersecting edge pairs.
    fn remove_crossings(&mut self) -> usize {
        let edge_count = self.edge_count();
        if edge_count < 3 {
            return 0;
        }

        let mut crossing_count = 0;
        let mut to_modify = self.filled_like(false);
        let mut crossings = vec![];
        let mut edges = Vec::with_capacity(edge_count);

        loop {
            edges.extend(
                self.edge_indices()
                    .map(|edge_index| (edge_index, self.edge(edge_index))),
            );

            let edge_tree = RTree::bulk_load(
                edges
                    .iter()
                    .copied()
                    .map(|(edge_index, edge)| GeomWithData::new(edge, edge_index))
                    .collect(),
            );

            for &(index_a, edge_a) in &edges {
                if to_modify[index_a.node_range()]
                    .iter()
                    .copied()
                    .any(identity)
                {
                    continue;
                }

                for edge_b_entry in edge_tree.locate_in_envelope_intersecting(edge_a.envelope()) {
                    let index_b = edge_b_entry.data;
                    if to_modify[index_b.node_range()]
                        .iter()
                        .copied()
                        .any(identity)
                    {
                        continue;
                    }

                    if index_b <= index_a {
                        continue;
                    }
                    let Some(two_opt) = TwoOpt::new(index_a, index_b) else {
                        continue;
                    };

                    let edge_b = *edge_b_entry.geom();
                    let savings = edge_a.len + edge_b.len;
                    let cost =
                        (edge_a.from - edge_b.from).length() + (edge_a.to - edge_b.to).length();
                    if savings - cost <= Self::MIN_IMPROVEMENT {
                        continue;
                    }

                    if edge_a.line_segment().intersects(&edge_b.line_segment()) {
                        let range = &mut to_modify[index_a.start()..=index_b.end()];
                        if range.iter().copied().any(identity) {
                            continue;
                        }
                        range.fill(true);
                        crossings.push(two_opt);
                    }
                }
            }

            if crossings.is_empty() {
                break;
            }

            to_modify.as_mut_slice().fill(false);
            crossing_count += crossings.len();
            for two_opt in crossings.drain(..) {
                self.apply_two_opt(two_opt);
            }
            edges.clear();
        }

        crossing_count
    }
}

#[cfg(test)]
#[test]
fn tsp_is_correct_for_trivial_case() {
    use crate::math::abs_distance_squared;

    let vertices = [[0, 0], [1, 1], [2, 2]];

    let path = approximate_tsp(&vertices);
    let length: i64 = path
        .iter()
        .zip(path.iter().skip(1))
        .map(|(from, to)| abs_distance_squared(*from, *to))
        .sum();
    assert_eq!(length, 4);
}

#[cfg(test)]
#[test]
fn tsp_is_correct_for_nontrivial_case() {
    use crate::math::abs_distance_squared;

    let vertices: [[i64; 2]; 5] = [[24, 28], [371, 33], [235, 72], [157, 509], [156, 194]];
    let path = approximate_tsp(&vertices);
    let length: i64 = path
        .iter()
        .zip(path.iter().skip(1))
        .map(|(from, to)| abs_distance_squared(*from, *to))
        .sum();
    assert_eq!(length, 210680);
}
