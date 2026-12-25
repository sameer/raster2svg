use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fmt::Debug,
    hash::{BuildHasherDefault, Hash},
};

use num_traits::{PrimInt, Signed};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use spade::{
    SpadeNum,
    delaunay::{DelaunayTreeLocate, IntDelaunayTriangulation},
};

use crate::math::abs_distance_squared;

#[derive(PartialEq, Eq, PartialOrd, Ord, Debug)]
struct PriorityQueueEdge<T: PrimInt> {
    distance_squared: T,
    from: [T; 2],
    to: [T; 2],
}

/// Given the delaunay triangulation of 2D points, compute the MST with Prim's algorithm in O(E log(v)) time.
///
/// <https://en.wikipedia.org/wiki/Euclidean_minimum_spanning_tree#Algorithms_for_computing_EMSTs_in_two_dimensions>
pub fn compute_mst<T>(
    delaunay: &IntDelaunayTriangulation<[T; 2], DelaunayTreeLocate<[T; 2]>>,
) -> Vec<[[T; 2]; 2]>
where
    T: PrimInt + Signed + Hash + Debug + SpadeNum,
{
    let num_vertices = delaunay.num_vertices();
    let edges_by_vertex: HashMap<_, Vec<_>> = delaunay
        .vertices()
        .map(|vertex| {
            let from = *vertex;
            (
                from,
                vertex
                    .ccw_out_edges()
                    .map(|edge| {
                        let to = *edge.to();
                        PriorityQueueEdge {
                            distance_squared: abs_distance_squared(from, to),
                            from,
                            to,
                        }
                    })
                    .collect(),
            )
        })
        .collect();

    let mut in_mst = HashSet::with_capacity_and_hasher(num_vertices, BuildHasherDefault::default());
    let mut edge_priority_queue = BinaryHeap::new();

    // Kickstart MST with 1 vertex
    if let Some(first_vertex) = delaunay.vertices().next() {
        let first_vertex = *first_vertex;
        in_mst.insert(first_vertex);
        if let Some(edges) = edges_by_vertex.get(&first_vertex) {
            edge_priority_queue.extend(edges.iter().map(Reverse));
        }
    }

    let mut mst = Vec::with_capacity(num_vertices.saturating_sub(1));
    while let Some(Reverse(shortest_edge)) = edge_priority_queue.pop() {
        // Claim: we know the "from" of the shortest edge will always be
        // in the MST, because all edges in the priority queue point
        // outwards from the tree built so far.
        if !in_mst.insert(shortest_edge.to) {
            continue;
        }
        mst.push([shortest_edge.from, shortest_edge.to]);

        if let Some(edges) = edges_by_vertex.get(&shortest_edge.to) {
            edge_priority_queue.extend(
                edges
                    .iter()
                    .filter(|edge| !in_mst.contains(&edge.to))
                    .map(Reverse),
            );
        }
        if mst.len() == num_vertices.saturating_sub(1) {
            // Early stopping condition, MST already has all the edges
            break;
        }
    }
    mst
}

#[cfg(test)]
#[test]
fn test_mst_is_correct_for_trivial_case() {
    let mut delaunay = IntDelaunayTriangulation::new();
    let points = [[0, 0], [1, 1], [2, 2]];
    for point in &points {
        delaunay.insert(*point);
    }
    assert_eq!(
        compute_mst(&delaunay),
        &[[[0, 0], [1, 1]], [[1, 1], [2, 2]]]
    );
}
