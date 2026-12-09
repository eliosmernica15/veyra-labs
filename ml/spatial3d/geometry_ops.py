#!/usr/bin/env python3
"""Advanced mesh operations (ASCEND-6 §8.2/§8.10): weld/repair, smoothing,
Loop subdivision, decimation, polygon extrusion, SDF primitives with
marching-tetrahedra meshing, full validation (degenerate/non-manifold/
inverted normals), overhang + printability analysis. All deterministic
stdlib implementations — verified by round-trip tests, never claimed
as a full CAD kernel (manufacturing-ready CAD goes through the
CadQuery/build123d script path in ml/cad)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from ml.spatial3d.engine import Mesh, Vec3


def weld_vertices(mesh: Mesh, tolerance: float = 1e-6) -> Mesh:
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("weld tolerance must be positive and finite")
    index: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []
    remap: List[int] = []
    for v in mesh.vertices:
        key = (round(v.x / tolerance), round(v.y / tolerance), round(v.z / tolerance))
        if key not in index:
            index[key] = len(verts)
            verts.append(v)
        remap.append(index[key])
    faces = [tuple(remap[i] for i in f) for f in mesh.faces]
    return Mesh(name=mesh.name, vertices=verts, faces=faces)


def remove_degenerate(mesh: Mesh, area_eps: float = 1e-12) -> Mesh:
    kept = []
    for f in mesh.faces:
        if len(set(f)) < 3:
            continue
        if mesh.face_normal(f).length() * 0.5 <= area_eps:
            continue
        kept.append(f)
    return Mesh(name=mesh.name, vertices=mesh.vertices, faces=kept)


def repair_mesh(mesh: Mesh) -> Mesh:
    return remove_degenerate(weld_vertices(mesh))


def smooth_mesh(mesh: Mesh, iterations: int = 1, lam: float = 0.5) -> Mesh:
    """Laplacian (umbrella) smoothing on triangle topology."""
    tris = mesh.triangulated_faces()
    neighbors: Dict[int, set] = {i: set() for i in range(len(mesh.vertices))}
    for tri in tris:
        for i in range(3):
            neighbors[tri[i]].add(tri[(i + 1) % 3])
            neighbors[tri[(i + 1) % 3]].add(tri[i])
    verts = list(mesh.vertices)
    for _ in range(iterations):
        new_verts = []
        for i, v in enumerate(verts):
            ns = neighbors[i]
            if not ns:
                new_verts.append(v)
                continue
            avg = Vec3()
            for j in ns:
                avg = avg + verts[j]
            avg = avg * (1.0 / len(ns))
            new_verts.append(v + (avg - v) * lam)
        verts = new_verts
    return Mesh(name=mesh.name, vertices=verts, faces=mesh.faces)


def subdivide_loop(mesh: Mesh) -> Mesh:
    """One Loop subdivision step (triangle meshes, including boundaries).

    Non-manifold edges and boundary vertices with more than two boundary
    neighbors are rejected instead of inventing a surface.
    """
    tris = mesh.triangulated_faces()
    if not tris:
        raise ValueError("cannot subdivide an empty mesh")
    edges: Dict[Tuple[int, int], List[int]] = {}
    neighbors: Dict[int, set] = {i: set() for i in range(len(mesh.vertices))}
    for a, b, c in tris:
        if len({a, b, c}) != 3 or min(a, b, c) < 0 or max(a, b, c) >= len(mesh.vertices):
            raise ValueError("invalid triangle")
        for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            edges.setdefault(tuple(sorted((u, v))), []).append(opposite)
            neighbors[u].add(v); neighbors[v].add(u)
    if any(len(opposites) > 2 for opposites in edges.values()):
        raise ValueError("Loop subdivision requires manifold edges")
    boundary: Dict[int, List[int]] = {i: [] for i in range(len(mesh.vertices))}
    for (u, v), opposite in edges.items():
        if len(opposite) == 1:
            boundary[u].append(v); boundary[v].append(u)
    verts: List[Vec3] = []
    for i, point in enumerate(mesh.vertices):
        if boundary[i]:
            if len(boundary[i]) != 2:
                raise ValueError("Loop subdivision requires manifold boundary vertices")
            u, v = boundary[i]
            verts.append(point * .75 + (mesh.vertices[u] + mesh.vertices[v]) * .125)
        elif neighbors[i]:
            n = len(neighbors[i])
            beta = 3 / 16 if n == 3 else 3 / (8 * n)
            total = Vec3()
            for j in neighbors[i]:
                total = total + mesh.vertices[j]
            verts.append(point * (1 - n * beta) + total * beta)
        else:
            verts.append(point)
    edge_index: Dict[Tuple[int, int], int] = {}
    for (u, v), opposite in edges.items():
        if len(opposite) == 2:
            point = (mesh.vertices[u] + mesh.vertices[v]) * .375 + (mesh.vertices[opposite[0]] + mesh.vertices[opposite[1]]) * .125
        else:
            point = (mesh.vertices[u] + mesh.vertices[v]) * .5
        edge_index[(u, v)] = len(verts)
        verts.append(point)
    faces = []
    for a, b, c in tris:
        ab = edge_index[tuple(sorted((a, b)))]
        bc = edge_index[tuple(sorted((b, c)))]
        ca = edge_index[tuple(sorted((c, a)))]
        faces.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
    return Mesh(name=mesh.name + "_subdiv", vertices=verts, faces=faces)


def decimate(mesh: Mesh, target_triangles: int) -> Mesh:
    """Shortest-edge-collapse decimation to a triangle budget (greedy)."""
    work = repair_mesh(mesh)
    while len(work.triangulated_faces()) > target_triangles:
        tris = work.triangulated_faces()
        best_edge, best_len = None, float("inf")
        seen = set()
        for tri in tris:
            for i in range(3):
                e = tuple(sorted((tri[i], tri[(i + 1) % 3])))
                if e in seen:
                    continue
                seen.add(e)
                length = work.vertices[e[0]].distance_to(work.vertices[e[1]])
                if length < best_len:
                    best_len, best_edge = length, e
        if best_edge is None:
            break
        keep, drop = best_edge
        # collapse drop -> keep centroid-weighted midpoint
        mid = (work.vertices[keep] + work.vertices[drop]) * 0.5
        verts = list(work.vertices)
        verts[keep] = mid
        faces = []
        for f in work.faces:
            nf = tuple(keep if i == drop else i for i in f)
            if len(set(nf)) >= 3:
                faces.append(nf)
        candidate = repair_mesh(Mesh(name=work.name, vertices=verts, faces=faces))
        if candidate.is_watertight() == work.is_watertight() or len(candidate.vertices) <= 4:
            work = candidate
        else:
            # reject topology-breaking collapse: bump target to avoid infinite loop
            break
    return work


def extrude_polygon(points_2d: Sequence[Tuple[float, float]], height: float, name: str = "extrusion") -> Mesh:
    """Extrude a *convex* simple polygon; reject unsupported concave input.

    Fan triangulation is valid only for convex polygons. Clockwise inputs are
    normalized; self-intersecting and collinear shapes fail rather than produce
    misleading geometry.
    """
    points = [(float(x), float(y)) for x, y in points_2d]
    n = len(points)
    if not 3 <= n <= 256 or not math.isfinite(height) or height <= 0:
        raise ValueError("requires 3..256 points and a positive finite height")
    if any(not math.isfinite(v) for p in points for v in p) or len(set(points)) != n:
        raise ValueError("polygon points must be distinct and finite")
    crosses = []
    for i in range(n):
        x0, y0 = points[i - 1]; x1, y1 = points[i]; x2, y2 = points[(i + 1) % n]
        crosses.append((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
    if not (all(c > 1e-12 for c in crosses) or all(c < -1e-12 for c in crosses)):
        raise ValueError("only strictly convex polygons are supported")
    # A locally convex star ordering can still self-intersect; check edge pairs.
    def orientation(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j in (i, (i + 1) % n) or (j + 1) % n in (i, (i + 1) % n):
                continue
            c, d = points[j], points[(j + 1) % n]
            if orientation(a, b, c) * orientation(a, b, d) <= 0 and orientation(c, d, a) * orientation(c, d, b) <= 0:
                raise ValueError("self-intersecting polygon")
    if crosses[0] < 0:
        points.reverse()
    verts = [Vec3(x, y, 0.0) for x, y in points] + [Vec3(x, y, height) for x, y in points]
    faces: List[Tuple[int, ...]] = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    return Mesh(name=name, vertices=verts, faces=faces)


# -- SDF + marching tetrahedra ----------------------------------------------
def sdf_sphere(center: Vec3, radius: float):
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("sphere radius must be positive and finite")
    return lambda p: (p - center).length() - radius


def sdf_box(center: Vec3, half_extents: Vec3):
    def f(p: Vec3) -> float:
        q = Vec3(abs(p.x - center.x) - half_extents.x,
                 abs(p.y - center.y) - half_extents.y,
                 abs(p.z - center.z) - half_extents.z)
        outside = Vec3(max(q.x, 0), max(q.y, 0), max(q.z, 0)).length()
        inside = min(max(q.x, max(q.y, q.z)), 0.0)
        return outside + inside
    return f


def sdf_smooth_union(fa, fb, k: float = 0.3):
    if not math.isfinite(k) or k <= 0:
        raise ValueError("blend radius must be positive and finite")
    def f(p: Vec3) -> float:
        a, b = fa(p), fb(p)
        h = max(k - abs(a - b), 0.0) / k
        return min(a, b) - h * h * k / 4
    return f


def mesh_from_sdf(sdf, bounds_min: Vec3, bounds_max: Vec3, resolution: int = 24,
                  name: str = "sdf_mesh") -> Mesh:
    """Marching tetrahedra over a regular grid (watertight by construction
    for closed zero-level sets not touching the bounds)."""
    if not isinstance(resolution, int) or not 4 <= resolution <= 64:
        raise ValueError("SDF resolution must be an integer from 4 to 64")
    if not all(math.isfinite(x) for x in (*bounds_min.to_list(), *bounds_max.to_list())) or any(
            a >= b for a, b in zip(bounds_min.to_list(), bounds_max.to_list())):
        raise ValueError("SDF bounds must be finite and strictly increasing")
    res = resolution

    def pos(i, j, k) -> Vec3:
        return Vec3(bounds_min.x + (bounds_max.x - bounds_min.x) * i / res,
                    bounds_min.y + (bounds_max.y - bounds_min.y) * j / res,
                    bounds_min.z + (bounds_max.z - bounds_min.z) * k / res)

    values: Dict[Tuple[int, int, int], float] = {}
    for k in range(res + 1):
        for j in range(res + 1):
            for i in range(res + 1):
                values[(i, j, k)] = sdf(pos(i, j, k))

    verts: List[Vec3] = []
    vert_index: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}

    def edge_vertex(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> int:
        key = (a, b) if a <= b else (b, a)
        if key in vert_index:
            return vert_index[key]
        pa, pb = pos(*a), pos(*b)
        va, vb = values[a], values[b]
        t = va / (va - vb) if va != vb else 0.5
        point = pa + (pb - pa) * t
        vert_index[key] = len(verts)
        verts.append(point)
        return vert_index[key]

    faces: List[Tuple[int, int, int]] = []
    def add_tri(a, b, c):
        if len({a, b, c}) == 3:
            faces.append((a, b, c))

    def polygonize(cell_corners: List[Tuple[int, int, int]]):
        # 6 tets of a cube (corners 0..7 standard binary)
        tets = [(0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6)]
        for tet in tets:
            pts = [cell_corners[c] for c in tet]
            vals = [values[p] for p in pts]
            inside = [i for i, v in enumerate(vals) if v < 0]
            if not inside or len(inside) == 4:
                continue
            if len(inside) == 1:
                i = inside[0]
                others = [j for j in range(4) if j != i]
                a = edge_vertex(pts[i], pts[others[0]])
                b = edge_vertex(pts[i], pts[others[1]])
                c = edge_vertex(pts[i], pts[others[2]])
                add_tri(a, b, c)
            elif len(inside) == 3:
                i = [j for j in range(4) if j not in inside][0]
                others = inside
                a = edge_vertex(pts[i], pts[others[0]])
                b = edge_vertex(pts[i], pts[others[1]])
                c = edge_vertex(pts[i], pts[others[2]])
                add_tri(a, c, b)
            else:  # 2 inside -> quad
                i0, i1 = inside
                o0, o1 = [j for j in range(4) if j not in inside]
                a = edge_vertex(pts[i0], pts[o0]); b = edge_vertex(pts[i0], pts[o1])
                c = edge_vertex(pts[i1], pts[o1]); d = edge_vertex(pts[i1], pts[o0])
                add_tri(a, b, c); add_tri(a, c, d)

    for k in range(res):
        for j in range(res):
            for i in range(res):
                # Canonical cube ordering expected by the tetrahedron table:
                # 000,100,110,010,001,101,111,011 (not binary index order).
                corners = [(i, j, k), (i+1, j, k), (i+1, j+1, k), (i, j+1, k),
                           (i, j, k+1), (i+1, j, k+1), (i+1, j+1, k+1), (i, j+1, k+1)]
                polygonize(corners)
    mesh = Mesh(name=name, vertices=verts, faces=faces)
    # orient faces outward: flip triangles whose normal points toward increasing SDF gradient*inward
    oriented = []
    for tri in faces:
        n = mesh.face_normal(tri)
        centroid = (mesh.vertices[tri[0]] + mesh.vertices[tri[1]] + mesh.vertices[tri[2]]) * (1 / 3)
        eps = 1e-3
        grad = Vec3(sdf(centroid + Vec3(eps, 0, 0)) - sdf(centroid - Vec3(eps, 0, 0)),
                    sdf(centroid + Vec3(0, eps, 0)) - sdf(centroid - Vec3(0, eps, 0)),
                    sdf(centroid + Vec3(0, 0, eps)) - sdf(centroid - Vec3(0, 0, eps)))
        oriented.append(tri if n.dot(grad) >= 0 else (tri[0], tri[2], tri[1]))
    # When an isosurface passes exactly through a grid vertex, several edge
    # crossings coincide. Welding + degenerate removal prevents false cracks.
    return repair_mesh(Mesh(name=name, vertices=verts, faces=oriented))


# -- validation ---------------------------------------------------------------
def validate_mesh(mesh: Mesh) -> Dict[str, Any]:
    tris = mesh.triangulated_faces()
    degenerate = sum(1 for t in tris if mesh.face_normal(t).length() * 0.5 < 1e-12)
    edge_counts: Dict[Tuple[int, int], int] = {}
    directed: Dict[Tuple[int, int], int] = {}
    for tri in tris:
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            edge_counts[tuple(sorted((a, b)))] = edge_counts.get(tuple(sorted((a, b))), 0) + 1
            directed[(a, b)] = directed.get((a, b), 0) + 1
    boundary_edges = sum(1 for v in edge_counts.values() if v == 1)
    nonmanifold = sum(1 for v in edge_counts.values() if v > 2)
    inconsistent_winding = sum(1 for (a, b), c in directed.items() if c > 1)
    signed_volume = 0.0
    for tri in tris:
        a, b, c = (mesh.vertices[i] for i in tri)
        signed_volume += a.dot(b.cross(c)) / 6.0
    lo, hi = mesh.bounds() if mesh.vertices else (Vec3(), Vec3())
    checks = {
        "watertight": bool(tris) and boundary_edges == 0 and nonmanifold == 0,
        "edge_manifold": bool(tris) and nonmanifold == 0,
        "no_degenerate_faces": degenerate == 0,
        "consistent_winding": inconsistent_winding == 0,
        "positive_signed_volume": signed_volume > 0,
    }
    return {"name": mesh.name, "vertices": len(mesh.vertices), "triangles": len(tris),
            "degenerate_faces": degenerate, "boundary_edges": boundary_edges,
            "nonmanifold_edges": nonmanifold,
            "inconsistent_winding_edges": inconsistent_winding,
            "signed_volume": signed_volume, "volume": mesh.volume(),
            "surface_area": mesh.surface_area(),
            "dimensions": [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z],
            "checks": checks, "valid": all(checks.values()),
            "limitations": ["Basic topology and signed-volume checks only; self-intersections, per-component orientation, wall thickness and manufacturing tolerances are not verified."],
            "provenance": "tool_verified (basic deterministic mesh checks; not a manufacturing certification)"}


def overhang_analysis(mesh: Mesh, max_overhang_degrees: float = 45.0) -> Dict[str, Any]:
    """FDM printability: fraction of downward-facing area beyond the overhang limit."""
    limit_cos = math.sin(math.radians(max_overhang_degrees))  # normal.z < -sin(limit) faces down steeply
    total = down = 0.0
    for tri in mesh.triangulated_faces():
        n = mesh.face_normal(tri)
        area = 0.5 * n.length()
        if area == 0:
            continue
        total += area
        if n.normalized().z < -limit_cos:
            down += area
    return {"overhang_area_fraction": (down / total if total else 0.0),
            "max_overhang_degrees": max_overhang_degrees,
            "supports_recommended": bool(total and (down / total) > 0.15),
            "provenance": "tool_verified (printability heuristic; verify in your slicer)"}
