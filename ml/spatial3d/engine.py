#!/usr/bin/env python3
"""Veyra 3D & Spatial Intelligence 2.0 (`ml/spatial3d/` — GENESIS Section 13).

Capabilities:
1. Procedural Parametric & CSG Mesh Primitives (`ProceduralMeshFactory`):
   - Watertight Indexed Triangle Meshes (`TriMesh`) for Box, UV-Sphere, Cylinder, Torus, and Parametric Gear/Arch.
   - Constructive Scene Assembly (`SceneGraph3D`) with hierarchical transforms, PBR materials, lights, and camera rigs.
2. Computational Geometry & Mesh Processing (`MeshGeometryOps`):
   - Exact Signed Volume (divergence theorem $\\frac{1}{6} \\sum v_0 \\cdot (v_1 \\times v_2)$), Surface Area, AABB, Centroid.
   - Topological Manifold & Euler-Poincaré Validator ($V - E + F = 2 - 2g$, boundary-edge count, non-manifold edge detection,
     degenerate zero-area face check, NaN/Inf check, outward normal orientation check).
   - Mesh Repair (`repair_mesh`): NaN scrubbing, epsilon vertex welding, degenerate triangle removal, and consistent winding repair.
   - Quadric-inspired Edge-Collapse / Vertex-ClusteringLOD Simplification (`simplify_vertex_clustering`).
3. Spatial Reasoning & Kinematics (`SpatialPhysicsAndRayEngine`):
   - Exact Möller–Trumbore Ray-Triangle Intersection (`raycast_mesh`).
   - Separating-Axis AABB Collision + Minimum Penetration Vector.
   - Forward Kinematics (`ForwardKinematicsChain`) via exact $4 \\times 4$ SE(3) homogeneous transformation matrices.
4. Standards-Compliant glTF 2.0 (`.gltf` JSON + embedded URI and `.glb` binary chunk) Exporter & Importer (`GLTF2Codec`)!
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PBRMaterialSpec:
    name: str = "veyra_default_pbr"
    base_color_rgba: Tuple[float, float, float, float] = (0.24, 0.62, 0.96, 1.0)
    metallic: float = 0.25
    roughness: float = 0.45


@dataclass
class TriMesh:
    """Indexed 3D triangle mesh (`vertices`: `[V, 3]` float32, `faces`: `[F, 3]` int32)."""

    name: str
    vertices: np.ndarray  # shape [V, 3], float32
    faces: np.ndarray  # shape [F, 3], int32
    material: PBRMaterialSpec = field(default_factory=PBRMaterialSpec)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)

    def compute_vertex_normals(self) -> np.ndarray:
        normals = np.zeros_like(self.vertices, dtype=np.float32)
        if len(self.faces) == 0:
            return normals
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        for k in range(3):
            np.add.at(normals, self.faces[:, k], face_normals)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(norms > 1e-8, normals / np.maximum(norms, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
        return normals.astype(np.float32)

    def transform(self, mat4x4: np.ndarray) -> "TriMesh":
        ones = np.ones((len(self.vertices), 1), dtype=np.float32)
        hom = np.hstack([self.vertices, ones]) @ mat4x4.T
        return TriMesh(name=self.name, vertices=hom[:, :3].astype(np.float32), faces=self.faces.copy(), material=self.material)


class ProceduralMeshFactory:
    """Deterministic watertight procedural 3D primitives with exact CCW outward winding."""

    @staticmethod
    def create_box(width: float = 1.0, height: float = 1.0, depth: float = 1.0, name: str = "box") -> TriMesh:
        hx, hy, hz = width * 0.5, height * 0.5, depth * 0.5
        verts = np.array([
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ], dtype=np.float32)
        # 12 CCW outward-facing triangles (shared 8 vertices -> watertight Euler V-E+F = 8 - 18 + 12 = 2!)
        faces = np.array([
            [4, 5, 6], [4, 6, 7],  # +Z front
            [1, 0, 3], [1, 3, 2],  # -Z back
            [5, 1, 2], [5, 2, 6],  # +X right
            [0, 4, 7], [0, 7, 3],  # -X left
            [3, 7, 6], [3, 6, 2],  # +Y top
            [0, 1, 5], [0, 5, 4],  # -Y bottom
        ], dtype=np.int32)
        return TriMesh(name=name, vertices=verts, faces=faces)

    @staticmethod
    def create_uv_sphere(radius: float = 1.0, rings: int = 12, sectors: int = 24, name: str = "sphere") -> TriMesh:
        rings = max(4, rings)
        sectors = max(6, sectors)
        verts: List[List[float]] = [[0.0, radius, 0.0]]  # North pole = 0
        for i in range(1, rings):
            phi = math.pi * i / rings
            y = radius * math.cos(phi)
            r_ring = radius * math.sin(phi)
            for j in range(sectors):
                theta = 2.0 * math.pi * j / sectors
                verts.append([r_ring * math.cos(theta), y, r_ring * math.sin(theta)])
        verts.append([0.0, -radius, 0.0])  # South pole = len - 1
        south = len(verts) - 1

        faces: List[List[int]] = []
        # Top cap (outward normal +Y: cross(v_next - pole, v_curr - pole) points outward when order is [0, j_next, j_curr])
        for j in range(sectors):
            jn = (j + 1) % sectors
            faces.append([0, 1 + jn, 1 + j])

        # Interior quads
        for i in range(rings - 2):
            row_a = 1 + i * sectors
            row_b = 1 + (i + 1) * sectors
            for j in range(sectors):
                jn = (j + 1) % sectors
                a0, a1 = row_a + j, row_a + jn
                b0, b1 = row_b + j, row_b + jn
                faces.append([a0, a1, b1])
                faces.append([a0, b1, b0])

        # Bottom cap
        last_row = 1 + (rings - 2) * sectors
        for j in range(sectors):
            jn = (j + 1) % sectors
            faces.append([south, last_row + j, last_row + jn])

        return TriMesh(name=name, vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int32))

    @staticmethod
    def create_torus(
        major_radius: float = 1.2,
        minor_radius: float = 0.35,
        major_segments: int = 24,
        minor_segments: int = 12,
        name: str = "torus",
    ) -> TriMesh:
        verts: List[List[float]] = []
        faces: List[List[int]] = []
        for i in range(major_segments):
            u = 2.0 * math.pi * i / major_segments
            cu, su = math.cos(u), math.sin(u)
            for j in range(minor_segments):
                v = 2.0 * math.pi * j / minor_segments
                cv, sv = math.cos(v), math.sin(v)
                r = major_radius + minor_radius * cv
                verts.append([r * cu, minor_radius * sv, r * su])

        for i in range(major_segments):
            inext = (i + 1) % major_segments
            for j in range(minor_segments):
                jnext = (j + 1) % minor_segments
                v00 = i * minor_segments + j
                v10 = inext * minor_segments + j
                v11 = inext * minor_segments + jnext
                v01 = i * minor_segments + jnext
                faces.append([v00, v01, v11])
                faces.append([v00, v11, v10])

        return TriMesh(name=name, vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int32))


class MeshGeometryOps:
    """Deterministic 3D mesh validators, repair operators, and quadric/grid LOD simplifiers."""

    @staticmethod
    def validate_mesh(mesh: TriMesh) -> Dict[str, Any]:
        verts = mesh.vertices
        faces = mesh.faces
        finite_ok = bool(np.isfinite(verts).all())
        v_count = int(len(verts))
        f_count = int(len(faces))

        if v_count == 0 or f_count == 0 or not finite_ok:
            return {
                "valid_renderable": False,
                "watertight_manifold": False,
                "finite_coordinates": finite_ok,
                "vertex_count": v_count,
                "face_count": f_count,
            }

        bounds_ok = bool((faces >= 0).all() and (faces < v_count).all())
        if not bounds_ok:
            return {"valid_renderable": False, "watertight_manifold": False, "reason": "out_of_range_face_indices"}

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross_prod = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross_prod, axis=1)
        degenerate_faces = int((areas <= 1e-10).sum())
        surface_area = float(areas.sum())
        signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, cross_prod)) / 6.0)

        # Directed half-edge analysis for watertight 2-manifold check
        directed_edges: Dict[Tuple[int, int], int] = {}
        undirected_edges: set[Tuple[int, int]] = set()
        for a, b, c in faces.tolist():
            for u, w in ((a, b), (b, c), (c, a)):
                directed_edges[(u, w)] = directed_edges.get((u, w), 0) + 1
                undirected_edges.add((min(u, w), max(u, w)))

        e_count = len(undirected_edges)
        euler_characteristic = v_count - e_count + f_count

        boundary_half_edges = 0
        non_manifold_half_edges = 0
        for (u, w), cnt in directed_edges.items():
            if cnt > 1:
                non_manifold_half_edges += cnt
            if directed_edges.get((w, u), 0) != 1:
                boundary_half_edges += 1

        watertight = (boundary_half_edges == 0) and (non_manifold_half_edges == 0) and (degenerate_faces == 0)
        aabb_min = verts.min(axis=0).tolist()
        aabb_max = verts.max(axis=0).tolist()

        return {
            "valid_renderable": finite_ok and bounds_ok and (f_count - degenerate_faces > 0),
            "watertight_manifold": watertight,
            "outward_positive_volume": signed_volume > 0.0,
            "finite_coordinates": finite_ok,
            "vertex_count": v_count,
            "edge_count": e_count,
            "face_count": f_count,
            "euler_characteristic": euler_characteristic,
            "degenerate_faces": degenerate_faces,
            "boundary_half_edges": boundary_half_edges,
            "non_manifold_half_edges": non_manifold_half_edges,
            "surface_area": round(surface_area, 6),
            "signed_volume": round(signed_volume, 6),
            "aabb_min": [round(x, 5) for x in aabb_min],
            "aabb_max": [round(x, 5) for x in aabb_max],
        }

    @classmethod
    def repair_mesh(cls, mesh: TriMesh, weld_eps: float = 1e-5) -> TriMesh:
        """Scrub NaNs/Infs, weld duplicate vertices within `weld_eps`, drop degenerate triangles, and fix inward winding."""
        clean_v = np.nan_to_num(mesh.vertices, nan=0.0, posinf=0.0, neginf=0.0)
        quant = np.round(clean_v / max(weld_eps, 1e-8)).astype(np.int64)
        unique_map: Dict[Tuple[int, int, int], int] = {}
        new_verts: List[np.ndarray] = []
        remap = np.zeros(len(clean_v), dtype=np.int32)

        for idx, q in enumerate(quant.tolist()):
            key = (q[0], q[1], q[2])
            if key not in unique_map:
                unique_map[key] = len(new_verts)
                new_verts.append(clean_v[idx])
            remap[idx] = unique_map[key]

        v_arr = np.array(new_verts, dtype=np.float32) if new_verts else np.zeros((0, 3), dtype=np.float32)
        valid_faces: List[Tuple[int, int, int]] = []
        seen_faces: set[Tuple[int, int, int]] = set()
        for f in mesh.faces.tolist():
            a, b, c = int(remap[f[0]]), int(remap[f[1]]), int(remap[f[2]])
            if a == b or b == c or a == c:
                continue
            area2 = float(np.linalg.norm(np.cross(v_arr[b] - v_arr[a], v_arr[c] - v_arr[a])))
            if area2 <= 1e-10:
                continue
            canon = tuple(sorted((a, b, c)))
            if canon in seen_faces:
                continue
            seen_faces.add(canon)
            valid_faces.append((a, b, c))

        f_arr = np.array(valid_faces, dtype=np.int32).reshape(-1, 3)
        repaired = TriMesh(name=f"{mesh.name}_repaired", vertices=v_arr, faces=f_arr, material=mesh.material)
        rep_stats = cls.validate_mesh(repaired)
        if rep_stats.get("watertight_manifold") and rep_stats.get("signed_volume", 0.0) < 0.0:
            # Flip global face winding so signed volume is strictly outward/positive
            repaired.faces = repaired.faces[:, [0, 2, 1]]
        return repaired

    @classmethod
    def simplify_vertex_clustering(cls, mesh: TriMesh, grid_resolution: int = 8) -> TriMesh:
        """Fast spatial voxel-centroid LOD mesh decimation reducing polygon count deterministically."""
        verts = mesh.vertices
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        span = np.maximum(vmax - vmin, 1e-6)
        cell_idx = np.floor((verts - vmin) / span * max(2, grid_resolution)).astype(np.int64)

        clusters: Dict[Tuple[int, int, int], List[int]] = {}
        for i, c in enumerate(cell_idx.tolist()):
            clusters.setdefault((c[0], c[1], c[2]), []).append(i)

        new_verts: List[np.ndarray] = []
        remap = np.zeros(len(verts), dtype=np.int32)
        for members in clusters.values():
            cid = len(new_verts)
            new_verts.append(verts[members].mean(axis=0))
            for m in members:
                remap[m] = cid

        new_faces: List[List[int]] = []
        for a, b, c in mesh.faces.tolist():
            ra, rb, rc = int(remap[a]), int(remap[b]), int(remap[c])
            if ra != rb and rb != rc and ra != rc:
                new_faces.append([ra, rb, rc])

        return cls.repair_mesh(
            TriMesh(
                name=f"{mesh.name}_lod{grid_resolution}",
                vertices=np.array(new_verts, dtype=np.float32),
                faces=np.array(new_faces, dtype=np.int32).reshape(-1, 3),
                material=mesh.material,
            )
        )


class SpatialPhysicsAndRayEngine:
    """Exact 3D ray-casting, collision/clearance queries, and $SE(3)$ robotic forward kinematics."""

    @staticmethod
    def raycast_mesh(
        mesh: TriMesh,
        ray_origin: Sequence[float],
        ray_direction: Sequence[float],
    ) -> Dict[str, Any]:
        """Vectorized Möller–Trumbore ray-triangle intersection returning closest hit distance, point, and face."""
        orig = np.asarray(ray_origin, dtype=np.float64)
        direction = np.asarray(ray_direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-12 or len(mesh.faces) == 0:
            return {"hit": False}
        direction = direction / d_norm

        v0 = mesh.vertices[mesh.faces[:, 0]].astype(np.float64)
        v1 = mesh.vertices[mesh.faces[:, 1]].astype(np.float64)
        v2 = mesh.vertices[mesh.faces[:, 2]].astype(np.float64)

        edge1 = v1 - v0
        edge2 = v2 - v0
        h = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
        a = np.einsum("ij,ij->i", edge1, h)
        valid = np.abs(a) > 1e-9
        if not np.any(valid):
            return {"hit": False}

        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = orig - v0
        u = f * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)

        q = np.cross(s, edge1)
        v = f * np.einsum("j,ij->i", direction, q)
        valid &= (v >= 0.0) & (u + v <= 1.0)

        t = f * np.einsum("ij,ij->i", edge2, q)
        valid &= t > 1e-7
        if not np.any(valid):
            return {"hit": False}

        valid_indices = np.where(valid)[0]
        best_local = valid_indices[int(np.argmin(t[valid_indices]))]
        t_hit = float(t[best_local])
        hit_pt = (orig + t_hit * direction).tolist()
        return {
            "hit": True,
            "distance": round(t_hit, 6),
            "hit_point": [round(c, 6) for c in hit_pt],
            "face_index": int(best_local),
        }

    @staticmethod
    def aabb_collision(mesh_a: TriMesh, mesh_b: TriMesh) -> Dict[str, Any]:
        min_a, max_a = mesh_a.vertices.min(axis=0), mesh_a.vertices.max(axis=0)
        min_b, max_b = mesh_b.vertices.min(axis=0), mesh_b.vertices.max(axis=0)
        overlap = np.minimum(max_a, max_b) - np.maximum(min_a, min_b)
        colliding = bool(np.all(overlap >= 0.0))
        clearance = float(np.linalg.norm(np.maximum(0.0, -overlap)))
        return {
            "colliding": colliding,
            "axis_overlap": [round(float(x), 6) for x in overlap.tolist()],
            "minimum_clearance_distance": round(clearance, 6),
        }

    @staticmethod
    def forward_kinematics_se3(joints: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute exact $SE(3)$ end-effector pose along revolute/prismatic link chain.
        Each joint dict: `{"axis": "x"|"y"|"z", "angle_rad": float, "link_translation": [dx, dy, dz]}`.
        """
        T = np.eye(4, dtype=np.float64)
        joint_positions: List[List[float]] = [[0.0, 0.0, 0.0]]

        for j in joints:
            axis = str(j.get("axis", "z")).lower()
            theta = float(j.get("angle_rad", 0.0))
            c, s = math.cos(theta), math.sin(theta)
            R = np.eye(4, dtype=np.float64)
            if axis == "x":
                R[1:3, 1:3] = [[c, -s], [s, c]]
            elif axis == "y":
                R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
            else:
                R[0:2, 0:2] = [[c, -s], [s, c]]

            tr = np.eye(4, dtype=np.float64)
            tr[:3, 3] = [float(v) for v in j.get("link_translation", [0.0, 0.0, 0.0])]
            T = T @ R @ tr
            joint_positions.append([round(float(v), 6) for v in T[:3, 3].tolist()])

        # Verify SO(3) orthogonality R^T R == I and det(R) == +1
        rot = T[:3, :3]
        orth_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det_r = float(np.linalg.det(rot))
        return {
            "end_effector_position": joint_positions[-1],
            "joint_chain_positions": joint_positions,
            "se3_matrix": [[round(float(v), 6) for v in row] for row in T.tolist()],
            "so3_valid": orth_err < 1e-6 and abs(det_r - 1.0) < 1e-6,
        }


class GLTF2Codec:
    """Standards-compliant glTF 2.0 (`.gltf` + `.glb` binary container) exporter and round-trip importer."""

    GLTF_MAGIC = 0x46546C67  # 'glTF'
    GLTF_VERSION = 2
    CHUNK_JSON = 0x4E4F534A  # 'JSON'
    CHUNK_BIN = 0x004E4942   # 'BIN\0'

    @classmethod
    def _build_binary_buffer_and_json(cls, meshes: Sequence[TriMesh], embed_data_uri: bool) -> Tuple[Dict[str, Any], bytes]:
        bin_chunks: List[bytes] = []
        buffer_views: List[Dict[str, Any]] = []
        accessors: List[Dict[str, Any]] = []
        materials: List[Dict[str, Any]] = []
        gltf_meshes: List[Dict[str, Any]] = []
        nodes: List[Dict[str, Any]] = []
        offset = 0

        def append_chunk(raw: bytes, target: int) -> int:
            nonlocal offset
            pad = (4 - (len(raw) % 4)) % 4
            padded = raw + (b"\x00" * pad)
            bv_idx = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(raw),
                "target": target,
            })
            bin_chunks.append(padded)
            offset += len(padded)
            return bv_idx

        for m_idx, mesh in enumerate(meshes):
            pos = np.ascontiguousarray(mesh.vertices, dtype="<f4")
            nrm = np.ascontiguousarray(mesh.compute_vertex_normals(), dtype="<f4")
            idx_arr = np.ascontiguousarray(mesh.faces.reshape(-1), dtype="<u4")

            bv_pos = append_chunk(pos.tobytes(), 34962)  # ARRAY_BUFFER
            bv_nrm = append_chunk(nrm.tobytes(), 34962)
            bv_idx = append_chunk(idx_arr.tobytes(), 34963)  # ELEMENT_ARRAY_BUFFER

            acc_pos = len(accessors)
            accessors.append({
                "bufferView": bv_pos,
                "componentType": 5126,  # FLOAT
                "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(v) for v in pos.min(axis=0)],
                "max": [float(v) for v in pos.max(axis=0)],
            })
            acc_nrm = len(accessors)
            accessors.append({
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": int(len(nrm)),
                "type": "VEC3",
            })
            acc_idx = len(accessors)
            accessors.append({
                "bufferView": bv_idx,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(len(idx_arr)),
                "type": "SCALAR",
            })

            materials.append({
                "name": mesh.material.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(mesh.material.base_color_rgba),
                    "metallicFactor": float(mesh.material.metallic),
                    "roughnessFactor": float(mesh.material.roughness),
                },
            })
            gltf_meshes.append({
                "name": mesh.name,
                "primitives": [{
                    "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm},
                    "indices": acc_idx,
                    "material": m_idx,
                    "mode": 4,  # TRIANGLES
                }],
            })
            nodes.append({"name": mesh.name, "mesh": m_idx})

        full_bin = b"".join(bin_chunks)
        buf_entry: Dict[str, Any] = {"byteLength": len(full_bin)}
        if embed_data_uri:
            b64 = base64.b64encode(full_bin).decode("ascii")
            buf_entry["uri"] = f"data:application/octet-stream;base64,{b64}"

        doc = {
            "asset": {"version": "2.0", "generator": "Veyra Spatial3D Engine v2.0"},
            "scene": 0,
            "scenes": [{"name": "VeyraGenesisScene", "nodes": list(range(len(nodes)))}],
            "nodes": nodes,
            "meshes": gltf_meshes,
            "materials": materials,
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [buf_entry],
        }
        return doc, full_bin

    @classmethod
    def export_gltf_json(cls, meshes: Sequence[TriMesh], output_path: Optional[Path] = None) -> Dict[str, Any]:
        doc, _ = cls._build_binary_buffer_and_json(meshes, embed_data_uri=True)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return doc

    @classmethod
    def export_glb_bytes(cls, meshes: Sequence[TriMesh], output_path: Optional[Path] = None) -> bytes:
        doc, bin_buf = cls._build_binary_buffer_and_json(meshes, embed_data_uri=False)
        json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        json_pad = (4 - (len(json_bytes) % 4)) % 4
        json_chunk = json_bytes + (b" " * json_pad)

        bin_pad = (4 - (len(bin_buf) % 4)) % 4
        bin_chunk = bin_buf + (b"\x00" * bin_pad)

        total_length = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
        header = struct.pack("<III", cls.GLTF_MAGIC, cls.GLTF_VERSION, total_length)
        chunk0 = struct.pack("<II", len(json_chunk), cls.CHUNK_JSON) + json_chunk
        chunk1 = struct.pack("<II", len(bin_chunk), cls.CHUNK_BIN) + bin_chunk
        glb = header + chunk0 + chunk1
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(glb)
        return glb

    @classmethod
    def import_glb_bytes(cls, glb_bytes: bytes) -> List[TriMesh]:
        magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
        if magic != cls.GLTF_MAGIC or version != 2 or total_len != len(glb_bytes):
            raise ValueError("Invalid glTF 2.0 binary (.glb) container header")

        c0_len, c0_type = struct.unpack_from("<II", glb_bytes, 12)
        if c0_type != cls.CHUNK_JSON:
            raise ValueError("First GLB chunk must be JSON")
        json_doc = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8"))

        c1_offset = 20 + c0_len
        c1_len, c1_type = struct.unpack_from("<II", glb_bytes, c1_offset)
        if c1_type != cls.CHUNK_BIN:
            raise ValueError("Second GLB chunk must be BIN")
        bin_data = glb_bytes[c1_offset + 8 : c1_offset + 8 + c1_len]

        bvs = json_doc["bufferViews"]
        accs = json_doc["accessors"]
        loaded_meshes: List[TriMesh] = []

        for m in json_doc.get("meshes", []):
            prim = m["primitives"][0]
            pos_acc = accs[prim["attributes"]["POSITION"]]
            pos_bv = bvs[pos_acc["bufferView"]]
            pos_slice = bin_data[pos_bv["byteOffset"] : pos_bv["byteOffset"] + pos_bv["byteLength"]]
            verts = np.frombuffer(pos_slice, dtype="<f4").reshape(-1, 3).copy()

            idx_acc = accs[prim["indices"]]
            idx_bv = bvs[idx_acc["bufferView"]]
            idx_slice = bin_data[idx_bv["byteOffset"] : idx_bv["byteOffset"] + idx_bv["byteLength"]]
            faces = np.frombuffer(idx_slice, dtype="<u4").astype(np.int32).reshape(-1, 3).copy()

            loaded_meshes.append(TriMesh(name=m.get("name", "imported_mesh"), vertices=verts, faces=faces))
        return loaded_meshes


__all__ = [
    "TEXTURE_4K_SIZE",
    "TEXTURE_KINDS",
    "GLTF2Codec",
    "color_gradient_stops",
    "generate_texture_png",
    "make_texture_array",
    "texture_tint",
    "MeshGeometryOps",
    "PBRMaterialSpec",
    "ProceduralMeshFactory",
    "SpatialPhysicsAndRayEngine",
    "TriMesh",
    # ASCEND spatial math API
    "Matrix4",
    "Mesh",
    "Quaternion",
    "SceneGraph",
    "Vec3",
    "OBJECT_BUILDERS",
    "ScenePart",
    "blender_script",
    "build_car",
    "build_chair",
    "build_house",
    "build_lamp",
    "build_object_scene",
    "build_rocket",
    "build_table",
    "build_tree",
    "cadquery_script",
    "color_for_word",
    "cone_mesh",
    "cube_mesh",
    "cylinder_mesh",
    "export_obj",
    "export_stl",
    "mesh_report",
    "parse_obj",
    "prism_mesh",
    "scene_report",
    "sphere_mesh",
    "torus_mesh",
]

# ---------------------------------------------------------------------------
# ASCEND spatial math API (Vec3/Quaternion/Matrix4/Mesh primitives and helpers).
# geometry_ops.py, exporters.py and the router/orchestrator/MCP tools import these
# from this module, so both spatial APIs live here side by side.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: float) -> "Vec3":
        return Vec3(self.x * s, self.y * s, self.z * s)

    __rmul__ = __mul__

    def dot(self, o: "Vec3") -> float:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: "Vec3") -> "Vec3":
        return Vec3(self.y * o.z - self.z * o.y,
                    self.z * o.x - self.x * o.z,
                    self.x * o.y - self.y * o.x)

    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vec3":
        n = self.length()
        if n == 0:
            raise ValueError("cannot normalize zero vector")
        return self * (1.0 / n)

    def distance_to(self, o: "Vec3") -> float:
        return (self - o).length()

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z]


@dataclass(frozen=True)
class Quaternion:
    """Rotation quaternion (w, x, y, z), Hamilton convention."""
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @staticmethod
    def from_axis_angle(axis: Vec3, angle_radians: float) -> "Quaternion":
        a = axis.normalized()
        s = math.sin(angle_radians / 2)
        return Quaternion(math.cos(angle_radians / 2), a.x * s, a.y * s, a.z * s)

    def normalized(self) -> "Quaternion":
        n = math.sqrt(self.w ** 2 + self.x ** 2 + self.y ** 2 + self.z ** 2)
        if n == 0:
            raise ValueError("zero quaternion")
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)

    def __mul__(self, o: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )

    def rotate(self, v: Vec3) -> Vec3:
        q = self.normalized()
        # v' = q * (0,v) * q^-1
        u = Vec3(q.x, q.y, q.z)
        return v * (1 - 2 * (u.dot(u))) + u * (2 * v.dot(u)) + u.cross(v) * (2 * q.w)

    def to_matrix3(self) -> List[List[float]]:
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]


class Matrix4:
    """Row-major 4x4 homogeneous transform (column-vector convention)."""

    def __init__(self, rows: Sequence[Sequence[float]]):
        if len(rows) != 4 or any(len(r) != 4 for r in rows):
            raise ValueError("Matrix4 requires 4x4")
        self.m = [[float(v) for v in r] for r in rows]

    @staticmethod
    def identity() -> "Matrix4":
        return Matrix4([[1 if i == j else 0 for j in range(4)] for i in range(4)])

    @staticmethod
    def translation(t: Vec3) -> "Matrix4":
        m = Matrix4.identity()
        m.m[0][3], m.m[1][3], m.m[2][3] = t.x, t.y, t.z
        return m

    @staticmethod
    def scale(s: Vec3) -> "Matrix4":
        return Matrix4([[s.x, 0, 0, 0], [0, s.y, 0, 0], [0, 0, s.z, 0], [0, 0, 0, 1]])

    @staticmethod
    def from_quaternion(q: Quaternion, translation: Optional[Vec3] = None) -> "Matrix4":
        r = q.to_matrix3()
        t = translation or Vec3()
        return Matrix4([r[0] + [t.x], r[1] + [t.y], r[2] + [t.z], [0, 0, 0, 1]])

    def __mul__(self, o: "Matrix4") -> "Matrix4":
        return Matrix4([[sum(self.m[i][k] * o.m[k][j] for k in range(4))
                        for j in range(4)] for i in range(4)])

    def transform_point(self, v: Vec3) -> Vec3:
        x, y, z = v.x, v.y, v.z
        return Vec3(
            self.m[0][0] * x + self.m[0][1] * y + self.m[0][2] * z + self.m[0][3],
            self.m[1][0] * x + self.m[1][1] * y + self.m[1][2] * z + self.m[1][3],
            self.m[2][0] * x + self.m[2][1] * y + self.m[2][2] * z + self.m[2][3],
        )

    def determinant3(self) -> float:
        a = self.m
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


@dataclass
class Mesh:
    name: str = "mesh"
    vertices: List[Vec3] = field(default_factory=list)
    faces: List[Tuple[int, ...]] = field(default_factory=list)  # 0-based, triangulated on export

    def transformed(self, matrix: Matrix4, new_name: Optional[str] = None) -> "Mesh":
        return Mesh(name=new_name or self.name,
                    vertices=[matrix.transform_point(v) for v in self.vertices],
                    faces=list(self.faces))

    def triangulated_faces(self) -> List[Tuple[int, int, int]]:
        tris: List[Tuple[int, int, int]] = []
        for f in self.faces:
            if len(f) < 3:
                continue
            for i in range(1, len(f) - 1):
                tris.append((f[0], f[i], f[i + 1]))
        return tris

    def face_normal(self, face: Tuple[int, ...]) -> Vec3:
        a, b, c = (self.vertices[face[i]] for i in range(3))
        return (b - a).cross(c - a)

    def volume(self) -> float:
        total = 0.0
        for tri in self.triangulated_faces():
            a, b, c = (self.vertices[i] for i in tri)
            total += a.dot(b.cross(c)) / 6.0
        return abs(total)

    def surface_area(self) -> float:
        total = 0.0
        for tri in self.triangulated_faces():
            a, b, c = (self.vertices[i] for i in tri)
            total += 0.5 * (b - a).cross(c - a).length()
        return total

    def is_watertight(self) -> bool:
        counts: Dict[Tuple[int, int], int] = {}
        for tri in self.triangulated_faces():
            for i in range(3):
                edge = tuple(sorted((tri[i], tri[(i + 1) % 3])))
                counts[edge] = counts.get(edge, 0) + 1
        return bool(counts) and all(v == 2 for v in counts.values())

    def bounds(self) -> Tuple[Vec3, Vec3]:
        if not self.vertices:
            raise ValueError("empty mesh")
        xs = [v.x for v in self.vertices]; ys = [v.y for v in self.vertices]; zs = [v.z for v in self.vertices]
        return Vec3(min(xs), min(ys), min(zs)), Vec3(max(xs), max(ys), max(zs))


def cube_mesh(size: float = 1.0, name: str = "cube") -> Mesh:
    h = size / 2
    verts = [Vec3(x, y, z) for z in (-h, h) for y in (-h, h) for x in (-h, h)]
    # verts index: (z,y,x) nesting -> 0:--- 1:+-- 2:-+- 3:++- 4:--+ 5:+-+ 6:-++ 7:+++
    # Counter-clockwise from outside: positive signed volume and outward normals.
    faces = [(2, 3, 1, 0), (5, 7, 6, 4), (1, 5, 4, 0), (6, 7, 3, 2), (4, 6, 2, 0), (3, 7, 5, 1)]
    return Mesh(name=name, vertices=verts, faces=faces)


def sphere_mesh(radius: float = 1.0, segments: int = 16, rings: int = 12, name: str = "sphere") -> Mesh:
    segments = max(3, segments); rings = max(2, rings)
    verts: List[Vec3] = [Vec3(0, radius, 0)]  # north pole (single vertex -> watertight)
    for i in range(1, rings):
        phi = math.pi * i / rings
        for j in range(segments):
            theta = 2 * math.pi * j / segments
            verts.append(Vec3(radius * math.sin(phi) * math.cos(theta),
                              radius * math.cos(phi),
                              radius * math.sin(phi) * math.sin(theta)))
    south = len(verts)
    verts.append(Vec3(0, -radius, 0))

    def idx(ring: int, seg: int) -> int:
        return 1 + (ring - 1) * segments + (seg % segments)

    faces = []
    for j in range(segments):  # north cap
        faces.append((0, idx(1, j + 1), idx(1, j)))
    for i in range(1, rings - 1):  # interior bands
        for j in range(segments):
            faces.append((idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)))
    for j in range(segments):  # south cap
        faces.append((south, idx(rings - 1, j), idx(rings - 1, j + 1)))
    return Mesh(name=name, vertices=verts, faces=faces)


def cylinder_mesh(radius: float = 0.5, height: float = 1.0, segments: int = 24, name: str = "cylinder") -> Mesh:
    segments = max(3, segments)
    verts: List[Vec3] = []
    for z in (-height / 2, height / 2):
        for j in range(segments):
            t = 2 * math.pi * j / segments
            verts.append(Vec3(radius * math.cos(t), radius * math.sin(t), z))
    bottom_center = len(verts); verts.append(Vec3(0, 0, -height / 2))
    top_center = len(verts); verts.append(Vec3(0, 0, height / 2))
    faces = []
    for j in range(segments):
        n = (j + 1) % segments
        faces.append((j, n, segments + n, segments + j))
        faces.append((bottom_center, n, j))
        faces.append((top_center, segments + j, segments + n))
    return Mesh(name=name, vertices=verts, faces=faces)


def torus_mesh(major_radius: float = 1.0, minor_radius: float = 0.3,
               major_segments: int = 24, minor_segments: int = 12, name: str = "torus") -> Mesh:
    verts: List[Vec3] = []
    for i in range(major_segments):
        u = 2 * math.pi * i / major_segments
        for j in range(minor_segments):
            v = 2 * math.pi * j / minor_segments
            r = major_radius + minor_radius * math.cos(v)
            verts.append(Vec3(r * math.cos(u), r * math.sin(u), minor_radius * math.sin(v)))
    faces = []
    for i in range(major_segments):
        for j in range(minor_segments):
            a = i * minor_segments + j
            b = ((i + 1) % major_segments) * minor_segments + j
            c = ((i + 1) % major_segments) * minor_segments + (j + 1) % minor_segments
            d = i * minor_segments + (j + 1) % minor_segments
            faces.append((a, b, c, d))
    return Mesh(name=name, vertices=verts, faces=faces)


def cone_mesh(radius: float = 0.5, height: float = 1.0, segments: int = 24, name: str = "cone") -> Mesh:
    """Watertight cone: apex + base ring + base center (base facing down)."""
    segments = max(3, segments)
    verts: List[Vec3] = [Vec3(0, height / 2, 0)]
    for j in range(segments):
        t = 2 * math.pi * j / segments
        verts.append(Vec3(radius * math.cos(t), -height / 2, radius * math.sin(t)))
    base_center = len(verts)
    verts.append(Vec3(0, -height / 2, 0))
    faces: List[Tuple[int, ...]] = []
    for j in range(segments):
        n = (j + 1) % segments
        faces.append((0, 1 + j, 1 + n))
        faces.append((base_center, 1 + n, 1 + j))
    return Mesh(name=name, vertices=verts, faces=faces)


def prism_mesh(width: float = 1.0, height: float = 1.0, depth: float = 1.0, name: str = "prism") -> Mesh:
    """Triangular prism (ridge along Y): roof/wedge shapes, watertight."""
    hw, hd, hh = width / 2, depth / 2, height / 2
    # cross-section triangle in XZ: (-hw,-hd), (hw,-hd), (0,hd); extruded along Y
    verts = [
        Vec3(x, y, z)
        for y in (-hh, hh)
        for (x, z) in ((-hw, -hd), (hw, -hd), (0.0, hd))
    ]
    # indices: y0: 0,1,2  y1: 3,4,5
    faces = [
        (0, 2, 1), (3, 4, 5),          # caps
        (0, 1, 4, 3),                  # floor
        (1, 2, 5, 4),                  # right slope
        (2, 0, 3, 5),                  # left slope
    ]
    return Mesh(name=name, vertices=verts, faces=faces)


def _offset(mesh: Mesh, dx: float, dy: float, dz: float, name: str) -> Mesh:
    return mesh.transformed(Matrix4.translation(Vec3(dx, dy, dz)), name)


@dataclass(frozen=True)
class ScenePart:
    """One colored part of a composed object (mesh + RGB + material hints)."""

    name: str
    mesh: Mesh
    color_rgb: Tuple[float, float, float]
    metallic: float = 0.1
    roughness: float = 0.6

    @property
    def color_hex(self) -> str:
        r, g, b = (max(0, min(255, round(c * 255))) for c in self.color_rgb)
        return f"#{r:02x}{g:02x}{b:02x}"


_COLOR_WORDS: Dict[str, Tuple[float, float, float]] = {
    "red": (0.85, 0.12, 0.12), "blue": (0.15, 0.35, 0.90), "green": (0.15, 0.65, 0.25),
    "yellow": (0.95, 0.80, 0.10), "orange": (0.95, 0.50, 0.10), "purple": (0.55, 0.25, 0.85),
    "pink": (0.95, 0.55, 0.75), "white": (0.95, 0.95, 0.95), "black": (0.08, 0.08, 0.10),
    "gray": (0.55, 0.55, 0.58), "grey": (0.55, 0.55, 0.58), "brown": (0.45, 0.28, 0.12),
    "silver": (0.75, 0.77, 0.80), "gold": (0.90, 0.70, 0.20), "teal": (0.10, 0.65, 0.65),
    "cyan": (0.15, 0.75, 0.90), "magenta": (0.85, 0.20, 0.75),
}


def color_for_word(word: str, default: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return _COLOR_WORDS.get(str(word).lower().strip(), default)


def _box(name: str, sx: float, sy: float, sz: float, cx: float, cy: float, cz: float) -> Mesh:
    """Unit cube scaled to (sx, sy, sz) and translated to (cx, cy, cz)."""
    mesh = cube_mesh(1.0, name).transformed(
        Matrix4([[sx, 0, 0, cx], [0, sy, 0, cy], [0, 0, sz, cz], [0, 0, 0, 1]])
    )
    mesh.name = name
    return mesh


def _cyl_x(name: str, radius: float, length: float, cx: float, cy: float, cz: float, segments: int = 20) -> Mesh:
    """Cylinder with its axis along X (wheels, axles, exhausts)."""
    base = cylinder_mesh(radius=radius, height=length, segments=segments, name=name)
    rot = Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(0, 0, 1), math.pi / 2))
    out = _offset(base.transformed(rot), cx, cy, cz, name)
    out.name = name
    return out


def _wheel(x: float, z: float, radius: float, width: float, name: str) -> Mesh:
    """Cylinder (Y-axis in this engine) rotated so its axle runs across X."""
    base = cylinder_mesh(radius=radius, height=width, segments=36, name=name)
    rot = Matrix4.from_quaternion(
        Quaternion.from_axis_angle(Vec3(0, 0, 1), math.pi / 2)
    )
    return _offset(base.transformed(rot), x, radius, z, name)


def build_car(color: Tuple[float, float, float] = (0.85, 0.12, 0.12)) -> List[ScenePart]:
    """Stylized car: body, cabin+windows, 4 wheels, lights, bumpers (Y-up)."""
    body = cube_mesh(1.0, "body").transformed(
        Matrix4([[4.4, 0, 0, 0], [0, 0.72, 0, 0.62], [0, 0, 1.7, 0], [0, 0, 0, 1]])
    )
    body.name = "body"
    cabin = cube_mesh(1.0, "cabin").transformed(
        Matrix4([[2.2, 0, 0, -0.25], [0, 0.62, 0, 1.28], [0, 0, 1.5, 0], [0, 0, 0, 1]])
    )
    cabin.name = "cabin"
    glass = (0.55, 0.80, 0.95)
    wheels = [
        _wheel(sx * 1.45, sz * 0.85, 0.42, 0.28, f"wheel_{i}")
        for i, (sx, sz) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))
    ]
    # Headlights on the front face (x = +2.2 end of the body).
    lights = [
        _offset(sphere_mesh(0.11, 12, 8, f"light_{i}"), 2.22, 0.62, z, f"light_{i}")
        for i, z in enumerate((-0.55, 0.55))
    ]
    # Bumpers span the width (Z) at the front/rear X ends, low on the body.
    bumpers = [
        cube_mesh(1.0, f"bumper_{i}").transformed(
            Matrix4([[0.22, 0, 0, x], [0, 0.30, 0, 0.45], [0, 0, 1.85, 0], [0, 0, 0, 1]])
        )
        for i, x in enumerate((2.28, -2.28))
    ]
    parts = [
        ScenePart("body", body, color, metallic=0.6, roughness=0.35),
        ScenePart("cabin_glass", cabin, glass, metallic=0.2, roughness=0.15),
    ]
    parts += [ScenePart(f"wheel_{i}", w, (0.08, 0.08, 0.10), metallic=0.1, roughness=0.9)
              for i, w in enumerate(wheels)]
    parts += [ScenePart(f"headlight_{i}", lt, (1.0, 0.95, 0.70), metallic=0.3, roughness=0.3)
              for i, lt in enumerate(lights)]
    parts += [ScenePart(f"bumper_{i}", b, (0.30, 0.30, 0.33), metallic=0.7, roughness=0.4)
              for i, b in enumerate(bumpers)]
    # --- crazy-detail extras (WP67) ---
    dark_trim = (0.12, 0.12, 0.14)
    silver = (0.78, 0.80, 0.84)
    # Wheel hubs + lug discs on the outer faces.
    for i, (sx, sz) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        hub = _cyl_x(f"hub_{i}", 0.20, 0.34, sx * 1.45, 0.42, sz * 0.85, segments=24)
        parts.append(ScenePart(f"hub_{i}", hub, silver, metallic=0.9, roughness=0.25))
    # Front grille + rear lights + license plates.
    parts.append(ScenePart("grille", _box("grille", 0.10, 0.34, 1.15, 2.22, 0.58, 0), dark_trim, metallic=0.7, roughness=0.4))
    for i, z in enumerate((-0.55, 0.55)):
        parts.append(ScenePart(f"rearlight_{i}", _box(f"rearlight_{i}", 0.10, 0.18, 0.42, -2.22, 0.66, z),
                               (0.90, 0.10, 0.10), metallic=0.3, roughness=0.3))
    parts.append(ScenePart("plate_front", _box("plate_front", 0.06, 0.22, 0.62, 2.40, 0.45, 0),
                           (0.95, 0.95, 0.92), roughness=0.5))
    parts.append(ScenePart("plate_rear", _box("plate_rear", 0.06, 0.22, 0.62, -2.40, 0.45, 0),
                           (0.95, 0.95, 0.92), roughness=0.5))
    # Side mirrors: stalk + housing on both front corners of the cabin.
    for i, sz in enumerate((-1, 1)):
        parts.append(ScenePart(f"mirror_stalk_{i}",
                               _box(f"mirror_stalk_{i}", 0.06, 0.06, 0.28, 0.85, 1.30, sz * 0.88),
                               dark_trim, metallic=0.6, roughness=0.4))
        parts.append(ScenePart(f"mirror_{i}",
                               _box(f"mirror_{i}", 0.10, 0.24, 0.34, 0.85, 1.34, sz * 1.02),
                               color, metallic=0.6, roughness=0.35))
    # Door seams (thin dark inlays on both flanks).
    for i, sz in enumerate((-1, 1)):
        for j, x in enumerate((-1.25, 0.05, 1.35)):
            parts.append(ScenePart(f"doorseam_{i}_{j}",
                                   _box(f"doorseam_{i}_{j}", 0.045, 0.58, 0.04, x, 0.62, sz * 0.86),
                                   dark_trim, roughness=0.8))
        # Door handles.
        parts.append(ScenePart(f"handle_{i}",
                               _box(f"handle_{i}", 0.30, 0.07, 0.05, 0.25, 0.82, sz * 0.87),
                               silver, metallic=0.9, roughness=0.25))
        # Side skirt strip along the sill.
        parts.append(ScenePart(f"sill_{i}",
                               _box(f"sill_{i}", 3.2, 0.14, 0.06, 0, 0.32, sz * 0.86),
                               dark_trim, metallic=0.5, roughness=0.5))
    # Rear spoiler on two struts.
    for i, z in enumerate((-0.55, 0.55)):
        parts.append(ScenePart(f"spoiler_strut_{i}",
                               _box(f"spoiler_strut_{i}", 0.30, 0.22, 0.08, -2.05, 1.08, z),
                               dark_trim, metallic=0.6, roughness=0.4))
    parts.append(ScenePart("spoiler", _box("spoiler", 0.42, 0.07, 1.55, -2.10, 1.22, 0),
                           color, metallic=0.6, roughness=0.35))
    # Twin exhaust pipes at the rear.
    for i, z in enumerate((-0.45, 0.45)):
        parts.append(ScenePart(f"exhaust_{i}",
                               _cyl_x(f"exhaust_{i}", 0.09, 0.35, -2.32, 0.38, z, segments=16),
                               silver, metallic=0.95, roughness=0.2))
    # Roof antenna fin.
    parts.append(ScenePart("antenna", _box("antenna", 0.28, 0.16, 0.05, -0.85, 1.66, 0),
                           dark_trim, metallic=0.5, roughness=0.4))
    return parts


def build_house(wall_color=(0.92, 0.88, 0.80), roof_color=(0.65, 0.20, 0.12)) -> List[ScenePart]:
    walls = cube_mesh(1.0, "walls").transformed(
        Matrix4([[3.0, 0, 0, 0], [0, 2.0, 0, 1.0], [0, 0, 2.6, 0], [0, 0, 0, 1]]))
    walls.name = "walls"
    roof = prism_mesh(3.5, 1.4, 3.1, "roof").transformed(Matrix4.translation(Vec3(0, 2.7, 0)))
    roof.name = "roof"
    door = cube_mesh(1.0, "door").transformed(
        Matrix4([[0.62, 0, 0, 0], [0, 1.15, 0, 0.58], [0, 0, 0.10, 1.32], [0, 0, 0, 1]]))
    door.name = "door"
    windows = []
    for i, x in enumerate((-0.95, 0.95)):
        w = cube_mesh(1.0, f"window_{i}").transformed(
            Matrix4([[0.62, 0, 0, x], [0, 0.62, 0, 1.25], [0, 0, 0.10, 1.32], [0, 0, 0, 1]]))
        w.name = f"window_{i}"
        windows.append(w)
    chimney = cube_mesh(1.0, "chimney").transformed(
        Matrix4([[0.45, 0, 0, 1.0], [0, 0.9, 0, 3.1], [0, 0, 0.45, 0], [0, 0, 0, 1]]))
    chimney.name = "chimney"
    parts: List[ScenePart] = [
        ScenePart("walls", walls, wall_color, roughness=0.85),
        ScenePart("roof", roof, roof_color, roughness=0.7),
        ScenePart("door", door, (0.35, 0.20, 0.10), roughness=0.8),
        ScenePart("chimney", chimney, (0.55, 0.30, 0.25), roughness=0.9),
    ]
    parts += [ScenePart(f"window_{i}", w, (0.55, 0.80, 0.95), roughness=0.2) for i, w in enumerate(windows)]
    # --- crazy-detail extras (WP67) ---
    frame_color = (0.98, 0.98, 0.98)
    for i, x in enumerate((-0.95, 0.95)):
        parts.append(ScenePart(f"window_frame_{i}",
                               _box(f"window_frame_{i}", 0.74, 0.74, 0.06, x, 1.25, 1.29),
                               frame_color, roughness=0.5))
        parts.append(ScenePart(f"window_bar_v_{i}",
                               _box(f"window_bar_v_{i}", 0.06, 0.62, 0.05, x, 1.25, 1.38),
                               frame_color, roughness=0.5))
        parts.append(ScenePart(f"window_bar_h_{i}",
                               _box(f"window_bar_h_{i}", 0.62, 0.06, 0.05, x, 1.25, 1.38),
                               frame_color, roughness=0.5))
    # Door frame + gold handle + step.
    parts.append(ScenePart("door_frame", _box("door_frame", 0.78, 1.32, 0.07, 0, 0.66, 1.29),
                           frame_color, roughness=0.5))
    parts.append(ScenePart("door_handle", sphere_mesh(0.06, 12, 8, "door_handle").transformed(
        Matrix4.translation(Vec3(0.20, 0.62, 1.40))), (0.90, 0.70, 0.20), metallic=0.9, roughness=0.25))
    parts.append(ScenePart("door_step", _box("door_step", 0.95, 0.12, 0.55, 0, 0.06, 1.65),
                           (0.62, 0.62, 0.64), roughness=0.9))
    # Roof ridge beam + chimney cap.
    parts.append(ScenePart("ridge_beam", _box("ridge_beam", 3.55, 0.14, 0.22, 0, 3.38, 0),
                           roof_color, roughness=0.7))
    parts.append(ScenePart("chimney_cap", _box("chimney_cap", 0.58, 0.10, 0.58, 1.0, 3.60, 0),
                           (0.40, 0.22, 0.18), roughness=0.9))
    # Foundation skirt + corner planters with bushes.
    parts.append(ScenePart("foundation", _box("foundation", 3.15, 0.30, 2.75, 0, 0.15, 0),
                           (0.58, 0.56, 0.54), roughness=0.95))
    for i, x in enumerate((-1.85, 1.85)):
        parts.append(ScenePart(f"bush_{i}",
                               sphere_mesh(0.42, 16, 12, f"bush_{i}").transformed(
                                   Matrix4.translation(Vec3(x, 0.42, 1.45))),
                               (0.20, 0.52, 0.24), roughness=0.95))
        parts.append(ScenePart(f"planter_{i}",
                               _box(f"planter_{i}", 0.55, 0.35, 0.55, x, 0.18, 1.45),
                               (0.55, 0.30, 0.22), roughness=0.9))
    # Stepping-stone path to the door.
    for i, z in enumerate((2.05, 2.65, 3.25)):
        parts.append(ScenePart(f"path_{i}",
                               _y_up(cylinder_mesh(radius=0.34, height=0.07, segments=18, name=f"path_{i}"),
                                     f"path_{i}").transformed(Matrix4.translation(Vec3(0, 0.035, z))),
                               (0.66, 0.64, 0.60), roughness=0.95))
    # Mailbox on a post by the path.
    parts.append(ScenePart("mailbox_post",
                           _y_up(cylinder_mesh(radius=0.05, height=0.85, segments=10, name="mailbox_post"),
                                 "mailbox_post").transformed(Matrix4.translation(Vec3(1.15, 0.42, 2.6))),
                           (0.35, 0.22, 0.12), roughness=0.85))
    parts.append(ScenePart("mailbox", _box("mailbox", 0.52, 0.30, 0.34, 1.15, 0.98, 2.6),
                           (0.55, 0.16, 0.14), metallic=0.4, roughness=0.5))
    return parts


def build_tree() -> List[ScenePart]:
    trunk = _y_up(cylinder_mesh(radius=0.16, height=1.4, segments=18, name="trunk"), "trunk").transformed(
        Matrix4.translation(Vec3(0, 0.7, 0)))
    trunk.name = "trunk"
    # Angled branches reaching into each foliage cluster.
    branches = []
    for i, (ang_z, ang_x) in enumerate(((0.55, 0.0), (-0.55, 0.25), (0.15, -0.5))):
        rot = (
            Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(0, 0, 1), ang_z))
            * Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(1, 0, 0), ang_x))
        )
        branch = _y_up(cylinder_mesh(radius=0.07, height=1.0, segments=10, name=f"branch_{i}"),
                       f"branch_{i}").transformed(rot).transformed(
            Matrix4.translation(Vec3(0, 1.55, 0)))
        branch.name = f"branch_{i}"
        branches.append(branch)
    foliage_specs = (
        (0.95, 0, 2.35, 0), (0.68, 0.58, 1.82, 0.22), (0.68, -0.58, 1.88, -0.18),
        (0.55, 0.15, 2.95, -0.3), (0.5, -0.35, 2.6, 0.45),
    )
    foliage = [
        _offset(sphere_mesh(r, 22, 16, f"foliage_{i}"), x, y, z, f"foliage_{i}")
        for i, (r, x, y, z) in enumerate(foliage_specs)
    ]
    parts = [ScenePart("trunk", trunk, (0.40, 0.25, 0.12), roughness=0.95)]
    parts += [ScenePart(f"branch_{i}", b, (0.38, 0.24, 0.11), roughness=0.95) for i, b in enumerate(branches)]
    greens = [(0.18, 0.55, 0.22), (0.22, 0.62, 0.25), (0.15, 0.48, 0.20), (0.26, 0.66, 0.28), (0.20, 0.58, 0.24)]
    parts += [ScenePart(f"foliage_{i}", f, greens[i % len(greens)], roughness=0.9)
              for i, f in enumerate(foliage)]
    # Apples dotted through the canopy + a ground ring of stones.
    apple_spots = ((0.55, 2.1, 0.62), (-0.5, 2.3, 0.55), (0.2, 2.75, 0.6),
                   (-0.7, 1.8, 0.3), (0.7, 1.65, -0.3), (0.0, 1.95, -0.7))
    for i, (x, y, z) in enumerate(apple_spots):
        parts.append(ScenePart(f"apple_{i}",
                               sphere_mesh(0.09, 12, 8, f"apple_{i}").transformed(
                                   Matrix4.translation(Vec3(x, y, z))),
                               (0.85, 0.12, 0.12), roughness=0.35))
    for i in range(5):
        ang = 2 * math.pi * i / 5
        parts.append(ScenePart(f"stone_{i}",
                               sphere_mesh(0.13, 12, 8, f"stone_{i}").transformed(
                                   Matrix4([[1, 0, 0, 0.55 * (1 + math.cos(ang))],
                                            [0, 0.6, 0, 0.08],
                                            [0, 0, 1, 0.55 * math.sin(ang)],
                                            [0, 0, 0, 1]])),
                               (0.60, 0.58, 0.55), roughness=0.95))
    return parts


def _y_up(mesh: Mesh, name: str) -> Mesh:
    """Rotate a Z-axis cylinder/cone so its length runs along +Y (engine Y-up)."""
    rot = Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(1, 0, 0), -math.pi / 2))
    out = mesh.transformed(rot)
    out.name = name
    return out


def build_rocket(body_color=(0.92, 0.92, 0.95)) -> List[ScenePart]:
    body = _y_up(cylinder_mesh(radius=0.45, height=2.2, segments=36, name="rocket_body"), "rocket_body").transformed(
        Matrix4.translation(Vec3(0, 1.35, 0)))
    body.name = "rocket_body"
    nose = cone_mesh(radius=0.45, height=1.1, segments=36, name="nose").transformed(
        Matrix4.translation(Vec3(0, 3.0, 0)))
    nose.name = "nose"
    window = sphere_mesh(0.20, 20, 14, "porthole").transformed(Matrix4.translation(Vec3(0, 1.9, 0.38)))
    window.name = "porthole"
    fins = []
    for i in range(3):
        ang = 2 * math.pi * i / 3
        fin = prism_mesh(0.12, 0.9, 0.55, f"fin_{i}")
        rot = Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(0, 1, 0), ang))
        fin = fin.transformed(rot).transformed(
            Matrix4.translation(Vec3(0.55 * math.cos(ang), 0.45, 0.55 * math.sin(ang))))
        fin.name = f"fin_{i}"
        fins.append(fin)
    flame = cone_mesh(radius=0.28, height=0.9, segments=16, name="flame").transformed(
        Matrix4([[1, 0, 0, 0], [0, -1, 0, -0.2], [0, 0, 1, 0], [0, 0, 0, 1]]))
    flame.name = "flame"
    parts = [
        ScenePart("rocket_body", body, body_color, metallic=0.5, roughness=0.4),
        ScenePart("nose", nose, (0.85, 0.12, 0.12), metallic=0.4, roughness=0.45),
        ScenePart("porthole", window, (0.55, 0.80, 0.95), roughness=0.2),
        ScenePart("flame", flame, (0.98, 0.55, 0.10), roughness=0.5),
    ]
    parts += [ScenePart(f"fin_{i}", f, (0.85, 0.12, 0.12), metallic=0.4, roughness=0.5) for i, f in enumerate(fins)]
    # --- crazy-detail extras (WP67) ---
    # Decorative body bands (torus rings around the Y axis).
    for i, y in enumerate((0.75, 1.45, 2.15)):
        band = torus_mesh(major_radius=0.46, minor_radius=0.045, major_segments=36,
                          minor_segments=10, name=f"band_{i}").transformed(
            Matrix4.translation(Vec3(0, y, 0)))
        band.name = f"band_{i}"
        parts.append(ScenePart(f"band_{i}", band, (0.85, 0.12, 0.12) if i != 1 else (0.15, 0.35, 0.90),
                               metallic=0.6, roughness=0.35))
    # Porthole ring (torus facing +Z).
    ring_rot = Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(1, 0, 0), math.pi / 2))
    ring = torus_mesh(major_radius=0.21, minor_radius=0.035, major_segments=28,
                      minor_segments=8, name="porthole_ring").transformed(ring_rot).transformed(
        Matrix4.translation(Vec3(0, 1.9, 0.44)))
    ring.name = "porthole_ring"
    parts.append(ScenePart("porthole_ring", ring, (0.78, 0.80, 0.84), metallic=0.9, roughness=0.25))
    # Side boosters: slim cylinders with cone caps, strapped to the body.
    for i, sx in enumerate((-1, 1)):
        booster = _y_up(cylinder_mesh(radius=0.16, height=1.5, segments=20, name=f"booster_{i}"),
                        f"booster_{i}").transformed(Matrix4.translation(Vec3(sx * 0.64, 1.05, 0)))
        booster.name = f"booster_{i}"
        cap = cone_mesh(radius=0.16, height=0.42, segments=20, name=f"booster_cap_{i}").transformed(
            Matrix4.translation(Vec3(sx * 0.64, 2.0, 0)))
        cap.name = f"booster_cap_{i}"
        parts.append(ScenePart(f"booster_{i}", booster, silver := (0.78, 0.80, 0.84), metallic=0.8, roughness=0.3))
        parts.append(ScenePart(f"booster_cap_{i}", cap, (0.85, 0.12, 0.12), metallic=0.6, roughness=0.4))
    # Engine nozzle + inner flame core.
    nozzle = cone_mesh(radius=0.30, height=0.45, segments=24, name="nozzle").transformed(
        Matrix4([[1, 0, 0, 0], [0, -1, 0, 0.45], [0, 0, 1, 0], [0, 0, 0, 1]]))
    nozzle.name = "nozzle"
    parts.append(ScenePart("nozzle", nozzle, (0.25, 0.25, 0.28), metallic=0.9, roughness=0.35))
    core = cone_mesh(radius=0.13, height=0.55, segments=16, name="flame_core").transformed(
        Matrix4([[1, 0, 0, 0], [0, -1, 0, -0.35], [0, 0, 1, 0], [0, 0, 0, 1]]))
    core.name = "flame_core"
    parts.append(ScenePart("flame_core", core, (1.0, 0.85, 0.35), roughness=0.4))
    # Rivet dots around the body at two heights.
    for i in range(8):
        ang = 2 * math.pi * i / 8
        for j, y in enumerate((1.05, 2.3)):
            rivet = sphere_mesh(0.045, 10, 8, f"rivet_{i}_{j}").transformed(
                Matrix4.translation(Vec3(0.45 * math.cos(ang), y, 0.45 * math.sin(ang))))
            rivet.name = f"rivet_{i}_{j}"
            parts.append(ScenePart(f"rivet_{i}_{j}", rivet, (0.45, 0.45, 0.48), metallic=0.9, roughness=0.3))
    return parts


def build_chair(wood_color=(0.50, 0.32, 0.16)) -> List[ScenePart]:
    seat = cube_mesh(1.0, "seat").transformed(
        Matrix4([[1.1, 0, 0, 0], [0, 0.12, 0, 0.55], [0, 0, 1.0, 0], [0, 0, 0, 1]]))
    seat.name = "seat"
    back = cube_mesh(1.0, "backrest").transformed(
        Matrix4([[1.1, 0, 0, 0], [0, 1.1, 0, 1.15], [0, 0, 0.12, -0.44], [0, 0, 0, 1]]))
    back.name = "backrest"
    legs = []
    for i, (x, z) in enumerate(((-0.45, -0.4), (-0.45, 0.4), (0.45, -0.4), (0.45, 0.4))):
        leg = _y_up(cylinder_mesh(radius=0.055, height=0.55, segments=10, name=f"leg_{i}"), f"leg_{i}").transformed(
            Matrix4.translation(Vec3(x, 0.275, z)))
        leg.name = f"leg_{i}"
        legs.append(leg)
    parts_chair: List[ScenePart] = [
        ScenePart("seat", seat, wood_color, roughness=0.7),
        ScenePart("backrest", back, wood_color, roughness=0.7),
    ]
    parts_chair += [ScenePart(f"leg_{i}", leg, wood_color, roughness=0.8) for i, leg in enumerate(legs)]
    # --- crazy-detail extras (WP67): cushion, back slats, stretchers ---
    parts_chair.append(ScenePart("cushion", _box("cushion", 0.98, 0.10, 0.88, 0, 0.66, 0.02),
                                 (0.65, 0.20, 0.18), roughness=0.95))
    for i, y in enumerate((0.92, 1.18, 1.44)):
        parts_chair.append(ScenePart(f"back_slat_{i}",
                                     _box(f"back_slat_{i}", 0.96, 0.13, 0.05, 0, y, -0.36),
                                     wood_color, roughness=0.7))
    for i, z in enumerate((-0.4, 0.4)):
        parts_chair.append(ScenePart(f"stretcher_{i}",
                                     _cyl_x(f"stretcher_{i}", 0.04, 0.9, 0, 0.20, z, segments=12),
                                     wood_color, roughness=0.8))
    return parts_chair


def build_table(wood_color=(0.45, 0.28, 0.14)) -> List[ScenePart]:
    top = cube_mesh(1.0, "tabletop").transformed(
        Matrix4([[2.2, 0, 0, 0], [0, 0.14, 0, 0.95], [0, 0, 1.2, 0], [0, 0, 0, 1]]))
    top.name = "tabletop"
    legs = []
    for i, (x, z) in enumerate(((-0.95, -0.45), (-0.95, 0.45), (0.95, -0.45), (0.95, 0.45))):
        leg = cube_mesh(1.0, f"leg_{i}").transformed(
            Matrix4([[0.16, 0, 0, x], [0, 0.95, 0, 0.475], [0, 0, 0.16, z], [0, 0, 0, 1]]))
        leg.name = f"leg_{i}"
        legs.append(leg)
    parts_table: List[ScenePart] = [ScenePart("tabletop", top, wood_color, roughness=0.65)] + [
        ScenePart(f"leg_{i}", leg, wood_color, roughness=0.75) for i, leg in enumerate(legs)
    ]
    # --- crazy-detail extras (WP67): shelf, edge trim, tabletop props ---
    parts_table.append(ScenePart("lower_shelf", _box("lower_shelf", 1.85, 0.08, 0.95, 0, 0.30, 0),
                                 wood_color, roughness=0.8))
    rim_color = (0.30, 0.18, 0.09)
    parts_table.append(ScenePart("trim_front", _box("trim_front", 2.2, 0.07, 0.07, 0, 0.99, 0.60),
                                 rim_color, roughness=0.7))
    parts_table.append(ScenePart("trim_back", _box("trim_back", 2.2, 0.07, 0.07, 0, 0.99, -0.60),
                                 rim_color, roughness=0.7))
    # Open book (two tilted pages as thin boxes) + coffee mug + vase with flower.
    parts_table.append(ScenePart("book_left", _box("book_left", 0.42, 0.05, 0.30, -0.52, 1.06, 0.10),
                                 (0.92, 0.90, 0.82), roughness=0.9))
    parts_table.append(ScenePart("book_cover", _box("book_cover", 0.46, 0.03, 0.34, -0.52, 1.03, 0.10),
                                 (0.70, 0.16, 0.14), roughness=0.6))
    mug = _y_up(cylinder_mesh(radius=0.11, height=0.18, segments=20, name="mug"), "mug").transformed(
        Matrix4.translation(Vec3(0.55, 1.11, -0.25)))
    mug.name = "mug"
    parts_table.append(ScenePart("mug", mug, (0.85, 0.25, 0.20), roughness=0.35))
    handle = torus_mesh(major_radius=0.07, minor_radius=0.02, major_segments=16,
                        minor_segments=8, name="mug_handle").transformed(
        Matrix4.from_quaternion(Quaternion.from_axis_angle(Vec3(0, 0, 1), math.pi / 2))).transformed(
        Matrix4.translation(Vec3(0.68, 1.11, -0.25)))
    handle.name = "mug_handle"
    parts_table.append(ScenePart("mug_handle", handle, (0.85, 0.25, 0.20), roughness=0.35))
    vase = cone_mesh(radius=0.13, height=0.34, segments=20, name="vase").transformed(
        Matrix4.translation(Vec3(0.15, 1.19, 0.35)))
    vase.name = "vase"
    parts_table.append(ScenePart("vase", vase, (0.20, 0.45, 0.75), metallic=0.4, roughness=0.4))
    for i, (dx, dy, dz) in enumerate(((0, 0.42, 0), (0.08, 0.34, 0.05), (-0.08, 0.36, -0.04))):
        flower = sphere_mesh(0.07, 12, 8, f"flower_{i}").transformed(
            Matrix4.translation(Vec3(0.15 + dx, 1.38 + dy, 0.35 + dz)))
        flower.name = f"flower_{i}"
        parts_table.append(ScenePart(f"flower_{i}", flower,
                                     (0.90, 0.30, 0.55) if i else (0.95, 0.75, 0.20), roughness=0.6))
    return parts_table


def build_lamp() -> List[ScenePart]:
    base = _y_up(cylinder_mesh(radius=0.35, height=0.12, segments=20, name="lamp_base"), "lamp_base").transformed(
        Matrix4.translation(Vec3(0, 0.06, 0)))
    base.name = "lamp_base"
    stem = _y_up(cylinder_mesh(radius=0.05, height=1.3, segments=10, name="stem"), "stem").transformed(
        Matrix4.translation(Vec3(0, 0.75, 0)))
    stem.name = "stem"
    shade = cone_mesh(radius=0.55, height=0.7, segments=36, name="shade").transformed(
        Matrix4([[1, 0, 0, 0], [0, -1, 0, 1.85], [0, 0, 1, 0], [0, 0, 0, 1]]))
    shade.name = "shade"
    bulb = sphere_mesh(0.14, 18, 12, "bulb").transformed(Matrix4.translation(Vec3(0, 1.62, 0)))
    bulb.name = "bulb"
    parts_lamp: List[ScenePart] = [
        ScenePart("lamp_base", base, (0.20, 0.20, 0.22), metallic=0.8, roughness=0.35),
        ScenePart("stem", stem, (0.20, 0.20, 0.22), metallic=0.8, roughness=0.35),
        ScenePart("shade", shade, (0.98, 0.80, 0.35), roughness=0.6),
        ScenePart("bulb", bulb, (1.0, 0.95, 0.75), roughness=0.3),
    ]
    # --- crazy-detail extras (WP67): shade rim, finial, pull chain ---
    rim = torus_mesh(major_radius=0.55, minor_radius=0.025, major_segments=36,
                     minor_segments=8, name="shade_rim").transformed(
        Matrix4.translation(Vec3(0, 1.50, 0)))
    rim.name = "shade_rim"
    parts_lamp.append(ScenePart("shade_rim", rim, (0.85, 0.65, 0.25), metallic=0.8, roughness=0.3))
    finial = sphere_mesh(0.07, 14, 10, "finial").transformed(Matrix4.translation(Vec3(0, 2.28, 0)))
    finial.name = "finial"
    parts_lamp.append(ScenePart("finial", finial, (0.85, 0.65, 0.25), metallic=0.9, roughness=0.25))
    for i in range(5):
        bead = sphere_mesh(0.03, 10, 8, f"chain_{i}").transformed(
            Matrix4.translation(Vec3(0.58, 1.42 - 0.07 * i, 0.12)))
        bead.name = f"chain_{i}"
        parts_lamp.append(ScenePart(f"chain_{i}", bead, (0.78, 0.80, 0.84), metallic=0.9, roughness=0.3))
    return parts_lamp


TEXTURE_KINDS = ("wood", "metal", "paint", "foliage", "roof", "stone")
TEXTURE_4K_SIZE = 4096


def _seeded_rng(kind: str) -> np.random.Generator:
    seed = int.from_bytes(kind.encode("utf-8")[:4].ljust(4, b"\0"), "little")
    return np.random.default_rng(20261231 + seed)


def _smooth_noise(rng: np.random.Generator, size: int, cells: int) -> np.ndarray:
    """Coarse random grid upsampled (nearest) then box-smoothed twice."""
    small = rng.random((cells, cells)).astype(np.float32)
    reps = max(1, size // cells)
    big = np.repeat(np.repeat(small, reps, axis=0), reps, axis=1)[:size, :size]
    if big.shape[0] < size:
        big = np.pad(big, ((0, size - big.shape[0]), (0, size - big.shape[1])), mode="edge")
    for _ in range(2):
        big = (big + np.roll(big, 1, 0) + np.roll(big, -1, 0)
               + np.roll(big, 1, 1) + np.roll(big, -1, 1)) / 5.0
    return big


def make_texture_array(kind: str, size: int = TEXTURE_4K_SIZE) -> np.ndarray:
    """Procedural RGB texture as uint8 [size, size, 3] (deterministic per kind).

    Kinds: wood (grain rings), metal (brushed vertical streaks), paint
    (smooth automotive clearcoat noise), foliage (speckle canopy), roof
    (shingle rows), stone (cellular blocks). Default size is 4K (4096px);
    callers/tests may pass smaller sizes with identical pattern logic.
    """
    if kind not in TEXTURE_KINDS:
        raise ValueError(f"unknown texture kind {kind!r}; expected one of {TEXTURE_KINDS}")
    size = int(size)
    if size < 16:
        raise ValueError("texture size must be >= 16")
    rng = _seeded_rng(kind)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if kind == "wood":
        grain = np.sin(yy * (2 * np.pi / 90.0) + 4.0 * np.sin(xx * 0.01) + _smooth_noise(rng, size, 32) * 3.0)
        v = 0.72 + 0.28 * grain
        rgb = np.stack([v * 150, v * 100, v * 58], axis=-1)
    elif kind == "metal":
        streak = _smooth_noise(rng, size, 512)
        v = 0.62 + 0.38 * streak + 0.08 * np.sin(xx * 0.9)
        rgb = np.stack([v * 185, v * 190, v * 198], axis=-1)
    elif kind == "paint":
        n = _smooth_noise(rng, size, 96)
        v = 0.86 + 0.20 * n + 0.06 * (yy / size)
        rgb = np.stack([v * 165, v * 172, v * 180], axis=-1)
    elif kind == "foliage":
        n1 = _smooth_noise(rng, size, 220)
        n2 = _smooth_noise(rng, size, 48)
        v = 0.45 + 0.75 * n1 * (0.6 + 0.4 * n2)
        rgb = np.stack([v * 52, v * 138, v * 64], axis=-1)
    elif kind == "roof":
        row_h = max(8, size // 16)
        rows = ((yy // row_h) % 2) * 0.10
        col_w = max(8, size // 8)
        cols = (((xx + (yy // row_h % 2) * (col_w // 2)) // col_w) % 2) * 0.06
        v = 0.78 - rows - cols + 0.10 * _smooth_noise(rng, size, 128)
        rgb = np.stack([v * 148, v * 66, v * 48], axis=-1)
    else:  # stone
        cells = 14
        cell = _smooth_noise(rng, size, cells)
        v = 0.55 + 0.55 * cell
        rgb = np.stack([v * 168, v * 164, v * 156], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def generate_texture_png(kind: str, path: Any, size: int = TEXTURE_4K_SIZE) -> Dict[str, Any]:
    """Write a procedural texture PNG (default true 4K) and return stats."""
    from pathlib import Path as _Path

    arr = make_texture_array(kind, size=size)
    out = _Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(arr, mode="RGB").save(str(out))
    except ImportError as exc:  # pragma: no cover - PIL is a declared test env dep
        raise RuntimeError("Pillow is required to write texture PNGs") from exc
    return {
        "kind": kind, "path": str(out), "size": int(size),
        "width": int(arr.shape[1]), "height": int(arr.shape[0]),
        "mean_rgb": [round(float(arr[..., c].mean()), 2) for c in range(3)],
        "bytes": int(out.stat().st_size),
        "provenance": "tool-assisted (procedural texture; deterministic seed per kind)",
    }


def texture_tint(part_name: str, coords: Sequence[Sequence[float]]) -> List[float]:
    """Per-vertex texture multipliers (~0.7..1.15) for preview shading.

    Pattern family is inferred from the part name (wood rings, foliage
    speckle, brushed metal stripes, smooth paint), giving a textured look
    at any tessellation density without image assets.
    """
    name = str(part_name).lower()
    if "foliage" in name or "leaf" in name or "tree" in name:
        fam = "foliage"
    elif "wood" in name or "trunk" in name or "seat" in name or "table" in name:
        fam = "wood"
    elif "wheel" in name or "bumper" in name or "metal" in name or "stem" in name:
        fam = "metal"
    elif "body" in name or "cabin" in name or "walls" in name:
        fam = "paint"
    elif "roof" in name:
        fam = "roof"
    else:
        fam = "paint"
    out: List[float] = []
    for x, y, z in coords:
        if fam == "foliage":
            v = 0.72 + 0.28 * math.sin(x * 23.0 + math.sin(y * 17.0) * 2.0 + math.sin(z * 19.0) * 2.0)
            v *= 0.9 + 0.1 * math.sin(x * 51.0 + z * 43.0)
        elif fam == "wood":
            v = 0.82 + 0.18 * math.sin(y * 26.0 + 2.0 * math.sin(x * 6.0 + z * 5.0))
        elif fam == "metal":
            v = 0.90 + 0.10 * math.sin(x * 90.0 + z * 70.0)
        elif fam == "roof":
            v = 0.82 + 0.12 * math.sin(y * 18.0) + 0.06 * math.sin(x * 22.0)
        else:  # paint
            v = 0.94 + 0.06 * math.sin(x * 9.0 + y * 7.0 + z * 8.0)
        out.append(round(float(max(0.6, min(1.2, v))), 4))
    return out


def color_gradient_stops(rgb: Tuple[float, float, float]) -> List[List[Any]]:
    """Plotly colorscale stops shading ``rgb`` by texture multipliers."""
    stops = []
    for pos, f in ((0.0, 0.62), (0.25, 0.82), (0.5, 1.0), (0.75, 1.10), (1.0, 1.20)):
        r, g, b = (max(0, min(255, round(c * 255 * f))) for c in rgb)
        stops.append([pos, f"#{r:02x}{g:02x}{b:02x}"])
    return stops


OBJECT_BUILDERS = {
    "car": build_car,
    "house": build_house,
    "tree": build_tree,
    "rocket": build_rocket,
    "chair": build_chair,
    "table": build_table,
    "lamp": build_lamp,
}


def build_object_scene(name: str, color_word: str = "") -> List[ScenePart]:
    """Compose a named colored object (car/house/tree/rocket/chair/table/lamp)."""
    key = str(name).lower().strip()
    builder = OBJECT_BUILDERS.get(key)
    if builder is None:
        raise ValueError(f"unsupported object {name!r}; supported: {sorted(OBJECT_BUILDERS)}")
    if key == "car":
        color = color_for_word(color_word, (0.85, 0.12, 0.12))
        return build_car(color)
    if key == "rocket":
        return build_rocket()
    return builder()


def scene_report(parts: Sequence[ScenePart]) -> Dict[str, Any]:
    """Per-part validation + totals for a composed scene."""
    part_reports = []
    total_tris = 0
    for part in parts:
        rep = mesh_report(part.mesh)
        total_tris += int(rep["triangles"])
        part_reports.append({
            "name": part.name, "color_hex": part.color_hex,
            "triangles": rep["triangles"], "watertight": rep["watertight"],
            "volume": rep["volume"],
        })
    return {
        "parts": part_reports,
        "part_count": len(part_reports),
        "total_triangles": total_tris,
        "all_watertight_parts": all(p["watertight"] for p in part_reports),
        "provenance": "tool-assisted (deterministic procedural geometry, colored parts)",
    }


def export_obj(mesh: Mesh) -> str:
    lines = [f"# Veyra procedural mesh: {mesh.name}", f"o {mesh.name}"]
    lines += [f"v {v.x:.6f} {v.y:.6f} {v.z:.6f}" for v in mesh.vertices]
    lines += ["f " + " ".join(str(i + 1) for i in f) for f in mesh.faces]
    return "\n".join(lines) + "\n"


def parse_obj(text: str) -> Mesh:
    verts: List[Vec3] = []
    faces: List[Tuple[int, ...]] = []
    name = "mesh"
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "o" and len(parts) > 1:
            name = parts[1]
        elif parts[0] == "v" and len(parts) >= 4:
            verts.append(Vec3(float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f":
            idx = []
            for tok in parts[1:]:
                head = tok.split("/")[0]
                idx.append(int(head) - 1 if int(head) > 0 else len(verts) + int(head))
            if len(idx) >= 3:
                faces.append(tuple(idx))
    return Mesh(name=name, vertices=verts, faces=faces)


def export_stl(mesh: Mesh, binary: bool = False) -> str:
    if binary:
        raise ValueError("ASCII STL only in this stdlib exporter; use export_obj for interchange")
    lines = [f"solid {mesh.name}"]
    for tri in mesh.triangulated_faces():
        n = mesh.face_normal(tri).normalized() if mesh.face_normal(tri).length() > 0 else Vec3()
        lines.append(f"  facet normal {n.x:.6f} {n.y:.6f} {n.z:.6f}")
        lines.append("    outer loop")
        for i in tri:
            v = mesh.vertices[i]
            lines.append(f"      vertex {v.x:.6f} {v.y:.6f} {v.z:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {mesh.name}")
    return "\n".join(lines) + "\n"


def mesh_report(mesh: Mesh) -> Dict[str, object]:
    lo, hi = mesh.bounds()
    return {"name": mesh.name, "vertices": len(mesh.vertices), "faces": len(mesh.faces),
            "triangles": len(mesh.triangulated_faces()),
            "volume": mesh.volume(), "surface_area": mesh.surface_area(),
            "watertight": mesh.is_watertight(),
            "bounds_min": lo.to_list(), "bounds_max": hi.to_list(),
            "dimensions": [(hi.x - lo.x), (hi.y - lo.y), (hi.z - lo.z)],
            "provenance": "tool-assisted (deterministic procedural geometry)"}


class SceneGraph:
    """Minimal scene graph: named nodes with local Matrix4 transforms."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, object]] = {}
        self.children: Dict[str, List[str]] = {}

    def add_node(self, node_id: str, mesh: Optional[Mesh] = None,
                 transform: Optional[Matrix4] = None, parent: Optional[str] = None) -> None:
        self.nodes[node_id] = {"mesh": mesh, "transform": transform or Matrix4.identity(), "parent": parent}
        if parent:
            self.children.setdefault(parent, []).append(node_id)

    def world_transform(self, node_id: str) -> Matrix4:
        node = self.nodes[node_id]
        local: Matrix4 = node["transform"]  # type: ignore[assignment]
        parent = node["parent"]
        if parent is None:
            return local
        return self.world_transform(parent) * local

    def world_mesh(self, node_id: str) -> Mesh:
        mesh = self.nodes[node_id]["mesh"]
        if mesh is None:
            raise ValueError(f"node {node_id} has no mesh")
        return mesh.transformed(self.world_transform(node_id))  # type: ignore[union-attr]


def blender_script(mesh: Mesh, material_color: Tuple[float, float, float] = (0.2, 0.5, 0.9)) -> str:
    """Generate a Blender Python (bpy) script recreating the mesh. Deterministic tool output."""
    verts = ",\n".join(f"({v.x:.6f}, {v.y:.6f}, {v.z:.6f})" for v in mesh.vertices)
    faces = ",\n".join(str(tuple(i for i in f)) for f in mesh.faces)
    r, g, b = material_color
    return textwrap.dedent(f"""\
        # Veyra-generated Blender script (run inside Blender: blender --background --python this.py)
        import bpy
        mesh = bpy.data.meshes.new({mesh.name!r})
        verts = [{verts}]
        faces = [{faces}]
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new({mesh.name!r}, mesh)
        bpy.context.collection.objects.link(obj)
        mat = bpy.data.materials.new(name="VeyraMaterial")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = ({r}, {g}, {b}, 1.0)
        obj.data.materials.append(mat)
        print("Veyra mesh created:", obj.name, "vertices:", len(verts), "faces:", len(faces))
        """)


def cadquery_script(primitive: str = "box", size: float = 10.0) -> str:
    """Generate a CadQuery parametric script (deterministic tool output)."""
    if primitive == "box":
        body = f"result = cq.Workplane('XY').box({size}, {size}, {size})"
    elif primitive == "cylinder":
        body = f"result = cq.Workplane('XY').cylinder({size}, {size / 2})"
    elif primitive == "sphere":
        body = f"result = cq.Workplane('XY').sphere({size / 2})"
    else:
        raise ValueError(f"unsupported CadQuery primitive: {primitive}")
    return textwrap.dedent(f"""\
        # Veyra-generated CadQuery script (requires cadquery; exports STEP/STL)
        import cadquery as cq
        {body}
        cq.exporters.export(result, "veyra_{primitive}.stl")
        cq.exporters.export(result, "veyra_{primitive}.step")
        print("exported veyra_{primitive}.stl / .step")
        """)
