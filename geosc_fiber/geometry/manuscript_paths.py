"""Skeleton segment extraction and reciprocal endpoint matching for paper §2.5.2."""

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def skeleton_segments(skeleton):
    """Return chains between tips and junctions, discarding closed chains."""
    nodes = {tuple(point) for point in np.argwhere(skeleton)}
    graph = {}
    for y, x in nodes:
        graph[y, x] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in nodes:
                    if dy and dx and ((y + dy, x) in nodes or (y, x + dx) in nodes):
                        continue  # Avoid triangles at right-angle pixel corners.
                    graph[y, x].append((y + dy, x + dx))
    visited = set()
    chains = []
    for node in sorted(nodes):
        if len(graph[node]) == 2:
            continue
        for neighbor in graph[node]:
            if (node, neighbor) in visited:
                continue
            chain = [node, neighbor]
            visited.update(((node, neighbor), (neighbor, node)))
            while len(graph[chain[-1]]) == 2:
                previous, tip = chain[-2:]
                next_node = next(adjacent for adjacent in graph[tip] if adjacent != previous)
                if (tip, next_node) in visited:
                    break
                chain.append(next_node)
                visited.update(((tip, next_node), (next_node, tip)))
            if chain[0] != chain[-1]:
                chains.append(np.asarray(chain, dtype=float)[:, ::-1])
    return chains


def arc_positions(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def endpoint_profile(path, distance, gray, reach):
    length = arc_positions(path)
    tip = min(np.searchsorted(length, reach), len(path) - 1)
    outward = path[0] - path[tip]
    outward /= np.linalg.norm(outward)
    # Sample a short run away from the junction, whose distance field may be wider.
    sample = (length >= min(reach * .5, length[-1])) & (length <= reach * 2)
    if not sample.any():
        sample[tip] = True
    x, y = path[sample].astype(int).T
    return outward, float(np.median(distance[y, x]) * 2), float(np.median(gray[y, x]))


def reciprocal_links(chains, mask, gray, options):
    if len(chains) < 2:
        return {}
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    endpoints, attributes = [], []
    for path in chains:
        for direction in (path, path[::-1]):
            endpoints.append(direction[0])
            attributes.append(endpoint_profile(direction, distance, gray, options["junction_profile_px"]))
    endpoints = np.asarray(endpoints)
    eligible = defaultdict(list)
    for left, right in sorted(cKDTree(endpoints).query_pairs(options["max_junction_gap_px"])):
        if left // 2 == right // 2:
            continue
        tangent_a, width_a, gray_a = attributes[left]
        tangent_b, width_b, gray_b = attributes[right]
        opposition = float(-tangent_a @ tangent_b)
        if opposition < options["minimum_direction_cosine"]:
            continue
        offset = endpoints[right] - endpoints[left]
        gap = float(np.linalg.norm(offset))
        if gap:
            direction = offset / gap
            if min(tangent_a @ direction, -tangent_b @ direction) < 0.25:
                continue
            bridge = np.rint(np.linspace(endpoints[left], endpoints[right], max(2, int(np.ceil(gap)) + 1))).astype(int)
            if not mask[bridge[:, 1], bridge[:, 0]].all():
                continue
        width_difference = abs(np.log(width_a / width_b))
        gray_difference = abs(gray_a - gray_b)
        if (width_difference > options["maximum_log_width_ratio"]
                or gray_difference > options["maximum_gray_difference"]):
            continue
        cost = (1 - opposition + width_difference + gray_difference
                + .25 * gap / options["max_junction_gap_px"])
        eligible[left].append((cost, right))
        eligible[right].append((cost, left))
    preferred = {}
    for endpoint, choices in eligible.items():
        choices.sort()
        if len(choices) == 1 or choices[1][0] - choices[0][0] >= options["junction_match_margin"]:
            preferred[endpoint] = choices[0][1]
    return {a: b for a, b in preferred.items() if preferred.get(b) == a}


def visible_paths(mask, gray, options):
    skeleton = skeletonize(mask)
    chains = [path for path in skeleton_segments(skeleton)
              if arc_positions(path)[-1] >= options["min_skeleton_segment_px"]]
    links = reciprocal_links(chains, mask, gray, options)
    visited, paths = set(), []
    for endpoint in range(2 * len(chains)):
        if endpoint in links or endpoint // 2 in visited:
            continue
        parts = []
        while endpoint // 2 not in visited:
            index, end = divmod(endpoint, 2)
            visited.add(index)
            part = chains[index][::-1] if end else chains[index]
            parts.append(part[1:] if parts and np.array_equal(parts[-1][-1], part[0]) else part)
            exit_endpoint = endpoint ^ 1
            if exit_endpoint not in links:
                break
            endpoint = links[exit_endpoint]
        path = np.concatenate(parts)
        length = float(arc_positions(path)[-1])
        chord = float(np.linalg.norm(path[-1] - path[0]))
        if length >= options["min_path_length_px"] and chord > 0:
            paths.append((length, chord, path))
    paths.sort(key=lambda item: (-item[0], -item[1], tuple(item[2][0])))
    return paths


def skeleton_baseline_paths(mask, minimum_length):
    """A plain skeleton graph's longest endpoint-to-endpoint shortest path."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    chains = skeleton_segments(skeletonize(mask))
    if not chains:
        return []
    xy = np.unique(np.concatenate(chains), axis=0)
    node = {tuple(point): index for index, point in enumerate(xy)}
    edges = set()
    for path in chains:
        for first, second in pairwise(path):
            pair = sorted((node[tuple(first)], node[tuple(second)]))
            edges.add(tuple(pair))
    left, right = np.asarray(sorted(edges)).T
    weights = np.linalg.norm(xy[left] - xy[right], axis=1)
    graph = coo_matrix((weights, (left, right)), shape=(len(xy), len(xy))).tocsr()
    graph = graph + graph.T
    tips = np.flatnonzero(graph.getnnz(axis=1) == 1)
    best = None
    for start in tips:
        lengths, parents = dijkstra(graph, indices=start, return_predecessors=True)
        targets = tips[np.isfinite(lengths[tips])]
        end = targets[np.argmax(lengths[targets])]
        length = float(lengths[end])
        if length < minimum_length or (best and length <= best[0]):
            continue
        path = [end]
        while path[-1] != start:
            path.append(int(parents[path[-1]]))
        result = xy[path[::-1]]
        best = (length, float(np.linalg.norm(result[-1] - result[0])), result)
    return [best] if best else []
