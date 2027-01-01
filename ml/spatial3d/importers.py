#!/usr/bin/env python3
"""Imported-model + image-to-3D pipeline (WP68).

Parses production GLB files (node hierarchy, TRS transforms, POSITION /
TEXCOORD_0 / indices, materials, embedded PNG/JPEG textures), samples
material textures per-vertex for preview coloring, and decimates scenes
with a fast vectorized vertex-clustering pass so a 640k-triangle model
can be previewed interactively. Also converts a raster image into a
colored relief mesh (image -> 3D by code, no external service).

Everything is local and deterministic: no network, no remote code, no
execution of model content. Decimation is lossy by design for preview;
original files are never modified.
"""
from __future__ import annotations

import io
import json
import math
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_COMPONENT_DTYPES = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16,
    5123: np.uint16, 5125: np.uint32, 5126: np.float32,
}
_TYPE_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


@dataclass
class ImportedPart:
    name: str
    vertices: np.ndarray  # [V, 3] float32, world space
    faces: np.ndarray  # [F, 3] int32
    vertex_colors: Optional[np.ndarray] = None  # [V, 3] uint8 or None
    material_name: str = ""
    texture_name: str = ""


def _quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)


def _node_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF column-major
    t = node.get("translation", [0, 0, 0])
    r = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    rot = _quat_to_matrix(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    scale = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
    trans = np.eye(4)
    trans[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    return trans @ rot @ scale


def _decode_accessor(doc: Dict[str, Any], bin_data: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = _COMPONENT_DTYPES[int(acc["componentType"])]
    ncomp = _TYPE_COMPONENTS[str(acc["type"])]
    count = int(acc["count"])
    itemsize = np.dtype(dtype).itemsize * ncomp
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", itemsize))
    raw = np.frombuffer(bin_data, dtype=np.uint8, count=stride * count, offset=start)
    if stride == itemsize:
        arr = raw.view(dtype).reshape(count, ncomp)
    else:
        rows = np.lib.stride_tricks.as_strided(
            raw, shape=(count, stride), strides=(stride, 1)
        )[:, :itemsize]
        arr = rows.copy().view(dtype).reshape(count, ncomp)
    return arr


def _buffer_bytes(doc: Dict[str, Any], bin_data: bytes, view_index: int) -> bytes:
    view = doc["bufferViews"][view_index]
    start = int(view.get("byteOffset", 0))
    return bin_data[start : start + int(view["byteLength"])]


def _sample_texture(img: Any, uvs: np.ndarray) -> np.ndarray:
    """Sample an RGB(A) PIL image at glTF UVs -> uint8 [V, 3] (repeat wrap)."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    us = np.mod(uvs[:, 0], 1.0)
    vs = np.mod(uvs[:, 1], 1.0)
    xs = np.clip((us * w).astype(int), 0, w - 1)
    ys = np.clip(((1.0 - vs) * h).astype(int), 0, h - 1)  # glTF V origin is top-left
    return arr[ys, xs].astype(np.uint8)


def parse_glb(data: bytes) -> Tuple[Dict[str, Any], bytes]:
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != 0x46546C67:
        raise ValueError("not a GLB file (bad magic)")
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2 or total > len(data):
        raise ValueError(f"unsupported GLB version/length: v{version} len={total}")
    clen, ctype = struct.unpack_from("<II", data, 12)
    if ctype != 0x4E4F534A:
        raise ValueError("first GLB chunk is not JSON")
    doc = json.loads(data[20 : 20 + clen].decode("utf-8"))
    bin_data = b""
    off = 20 + clen
    if off + 8 <= len(data):
        blen, btype = struct.unpack_from("<II", data, off)
        if btype == 0x004E4942:
            bin_data = data[off + 8 : off + 8 + blen]
    return doc, bin_data


def import_glb_scene(data: bytes) -> List[ImportedPart]:
    """Decode a GLB into world-space parts with texture-sampled vertex colors."""
    doc, bin_data = parse_glb(data)
    from PIL import Image

    image_cache: Dict[int, Any] = {}

    def _image(idx: int):
        if idx not in image_cache:
            img = doc["images"][idx]
            raw = _buffer_bytes(doc, bin_data, int(img["bufferView"]))
            image_cache[idx] = Image.open(io.BytesIO(raw))
        return image_cache[idx]

    parts: List[ImportedPart] = []
    scenes = doc.get("scenes") or []
    roots = scenes[0].get("nodes", []) if scenes else list(range(len(doc.get("nodes", []))))

    def _walk(node_idx: int, parent: np.ndarray) -> None:
        node = doc["nodes"][node_idx]
        world = parent @ _node_matrix(node)
        if "mesh" in node:
            mesh = doc["meshes"][int(node["mesh"])]
            mesh_name = str(mesh.get("name") or node.get("name") or f"mesh_{node['mesh']}")
            for prim_idx, prim in enumerate(mesh.get("primitives", [])):
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos = _decode_accessor(doc, bin_data, int(attrs["POSITION"])).astype(np.float64)
                hom = np.hstack([pos, np.ones((len(pos), 1))])
                world_pos = (hom @ world.T)[:, :3].astype(np.float32)
                if "indices" in prim:
                    faces = _decode_accessor(doc, bin_data, int(prim["indices"])).reshape(-1, 3).astype(np.int32)
                else:
                    faces = np.arange(len(world_pos), dtype=np.int32).reshape(-1, 3)
                mat_idx = prim.get("material")
                material = doc.get("materials", [])[mat_idx] if mat_idx is not None else {}
                pbr = material.get("pbrMetallicRoughness", {}) if isinstance(material, dict) else {}
                factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float64)[:3]
                colors = np.tile((factor * 255).clip(0, 255).astype(np.uint8), (len(world_pos), 1))
                texture_name = ""
                tex_ref = pbr.get("baseColorTexture") or {}
                if "TEXCOORD_0" in attrs and "index" in tex_ref:
                    tex = doc["textures"][int(tex_ref["index"])]
                    src = int(tex.get("source", 0))
                    texture_name = str(doc["images"][src].get("name") or f"texture_{src}")
                    uvs = _decode_accessor(doc, bin_data, int(attrs["TEXCOORD_0"])).astype(np.float64)
                    sampled = _sample_texture(_image(src), uvs).astype(np.float64)
                    colors = (sampled * factor[None, :] ).clip(0, 255).astype(np.uint8)
                parts.append(ImportedPart(
                    name=f"{mesh_name}#{prim_idx}" if len(mesh.get("primitives", [])) > 1 else mesh_name,
                    vertices=world_pos,
                    faces=faces,
                    vertex_colors=colors,
                    material_name=str(material.get("name", "") if isinstance(material, dict) else ""),
                    texture_name=texture_name,
                ))
        for child in node.get("children", []):
            _walk(int(child), world)

    for root in roots:
        _walk(int(root), np.eye(4))
    return parts


def decimate_part(part: ImportedPart, grid_resolution: int) -> ImportedPart:
    """Vectorized vertex-clustering decimation (colors averaged per cluster)."""
    verts = np.asarray(part.vertices, dtype=np.float64)
    faces = np.asarray(part.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0 or int(grid_resolution) < 2:
        return part
    lo = verts.min(axis=0)
    span = np.maximum(verts.max(axis=0) - lo, 1e-9)
    quant = np.floor((verts - lo) / span * max(2, int(grid_resolution))).astype(np.int64)
    _uniq, inverse = np.unique(quant, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    n_clusters = int(inverse.max()) + 1 if len(inverse) else 0
    if n_clusters == 0:
        return part
    counts = np.bincount(inverse, minlength=n_clusters).astype(np.float64)
    new_verts = np.zeros((n_clusters, 3), dtype=np.float64)
    for axis in range(3):
        new_verts[:, axis] = np.bincount(inverse, weights=verts[:, axis], minlength=n_clusters) / counts
    new_faces = inverse[faces]
    keep = (new_faces[:, 0] != new_faces[:, 1]) & (new_faces[:, 1] != new_faces[:, 2]) & (new_faces[:, 2] != new_faces[:, 0])
    new_faces = new_faces[keep]
    if len(new_faces):
        key = np.sort(new_faces, axis=1)
        _u, first = np.unique(key, axis=0, return_index=True)
        new_faces = new_faces[np.sort(first)]
    new_faces = new_faces.astype(np.int32)
    new_colors = None
    if part.vertex_colors is not None:
        cols = np.asarray(part.vertex_colors, dtype=np.float64)
        new_colors = np.zeros((n_clusters, 3), dtype=np.float64)
        for axis in range(3):
            new_colors[:, axis] = np.bincount(inverse, weights=cols[:, axis], minlength=n_clusters) / counts
        new_colors = new_colors.clip(0, 255).astype(np.uint8)
    return ImportedPart(
        name=part.name, vertices=new_verts.astype(np.float32), faces=new_faces,
        vertex_colors=new_colors, material_name=part.material_name,
        texture_name=part.texture_name,
    )


def decimate_scene(parts: Sequence[ImportedPart], max_tris: int = 60000) -> Tuple[List[ImportedPart], Dict[str, Any]]:
    """Adaptively cluster-decimate until total triangles fit ``max_tris``."""
    original = int(sum(len(p.faces) for p in parts))
    if original <= int(max_tris):
        return list(parts), {"original_triangles": original, "preview_triangles": original, "grid_resolution": None}
    chosen: List[ImportedPart] = list(parts)
    chosen_res: Optional[int] = None
    for res in (10, 14, 20, 28, 40, 56, 80, 112, 160):
        decimated = [decimate_part(p, res) for p in parts]
        total = int(sum(len(p.faces) for p in decimated))
        chosen, chosen_res = decimated, res
        if total <= int(max_tris):
            break
    preview = [p for p in chosen if len(p.faces) > 0]
    return preview, {
        "original_triangles": original,
        "preview_triangles": int(sum(len(p.faces) for p in preview)),
        "grid_resolution": chosen_res,
    }


def image_to_relief(image: Any, *, max_grid: int = 160, height_scale: float = 1.0,
                    name: str = "image_relief") -> ImportedPart:
    """Raster image -> colored heightfield mesh (image-to-3D by code).

    ``image`` may be bytes, a PIL Image, a path, or an [H, W, 3] array.
    Vertex height = luminance * height_scale; vertex colors = pixels.
    """
    from PIL import Image as PILImage

    if isinstance(image, (bytes, bytearray)):
        img = PILImage.open(io.BytesIO(bytes(image))).convert("RGB")
    elif isinstance(image, (str, Path)):
        img = PILImage.open(str(image)).convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = np.asarray(image)
        img = PILImage.fromarray(arr.astype(np.uint8) if arr.dtype != np.uint8 else arr, mode="RGB")
    else:
        img = image.convert("RGB")
    w0, h0 = img.size
    scale = min(1.0, float(max_grid) / max(w0, h0))
    w, h = max(2, round(w0 * scale)), max(2, round(h0 * scale))
    small = img.resize((w, h))
    arr = np.asarray(small).astype(np.float64)
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) / 255.0
    xs, ys = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    verts = np.stack([xs.ravel(), lum.ravel() * float(height_scale), ys.ravel()], axis=1).astype(np.float32)
    idx = np.arange(w * h, dtype=np.int32).reshape(h, w)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, :-1].ravel(); d = idx[1:, 1:].ravel()
    faces = np.stack([
        np.stack([a, c, b], axis=1), np.stack([b, c, d], axis=1)
    ], axis=0).reshape(-1, 3).astype(np.int32)
    colors = arr.reshape(-1, 3).clip(0, 255).astype(np.uint8)
    return ImportedPart(name=name, vertices=verts, faces=faces, vertex_colors=colors,
                        material_name="image_relief")


def scene_stats(parts: Sequence[ImportedPart], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    total_tris = int(sum(len(p.faces) for p in parts))
    total_verts = int(sum(len(p.vertices) for p in parts))
    mats = sorted({p.material_name for p in parts if p.material_name})
    texs = sorted({p.texture_name for p in parts if p.texture_name})
    stats: Dict[str, Any] = {
        "parts": len(parts), "vertices": total_verts, "triangles": total_tris,
        "materials": len(mats), "material_names": mats[:20],
        "textures_used": len(texs),
        "provenance": "tool-assisted (local GLB/image import; deterministic)",
    }
    if extra:
        stats.update(extra)
    return stats


def inspect_glb_bytes(data: bytes) -> Dict[str, Any]:
    """Counts-only inspection (no geometry decode beyond headers/accessors)."""
    doc, _bin = parse_glb(data)
    tris = 0
    verts = 0
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                verts += int(doc["accessors"][int(attrs["POSITION"])]["count"])
            if "indices" in prim:
                tris += int(doc["accessors"][int(prim["indices"])]["count"]) // 3
    tex_sizes: List[Dict[str, Any]] = []
    try:
        from PIL import Image

        _doc, bin_data = parse_glb(data)
        for i, img in enumerate(doc.get("images", [])[:200]):
            try:
                raw = _buffer_bytes(_doc, bin_data, int(img["bufferView"]))
                with Image.open(io.BytesIO(raw)) as im:
                    tex_sizes.append({"index": i, "name": img.get("name", ""), "size": list(im.size)})
            except Exception:  # noqa: BLE001 - header-only best effort
                continue
    except Exception:  # noqa: BLE001
        pass
    max_tex = max((max(s["size"]) for s in tex_sizes), default=0)
    return {
        "generator": (doc.get("asset") or {}).get("generator", ""),
        "nodes": len(doc.get("nodes", [])), "meshes": len(doc.get("meshes", [])),
        "materials": len(doc.get("materials", [])), "images": len(doc.get("images", [])),
        "primitives": int(sum(len(m.get("primitives", [])) for m in doc.get("meshes", []))),
        "triangles": tris, "vertices": verts, "max_texture_px": max_tex,
        "textures": tex_sizes[:10],
    }


def extract_glb_from_zip(zip_path: Any) -> bytes:
    """First .glb entry from a zip archive (in memory; nothing executed)."""
    source = zip_path if hasattr(zip_path, "read") else str(zip_path)
    with zipfile.ZipFile(source) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".glb"):
                return zf.read(name)
    raise ValueError(f"no .glb entry found in zip {zip_path}")


def load_scene_from_bytes(data: bytes, *, filename: str = "", max_preview_tris: int = 60000
                          ) -> Tuple[List[ImportedPart], Dict[str, Any]]:
    """Load GLB bytes (or image bytes) into preview parts + report."""
    lower = filename.lower()
    if data[:4] == b"glTF" or lower.endswith(".glb"):
        parts = import_glb_scene(data)
        original = scene_stats(parts)
        preview, dec = decimate_scene(parts, max_tris=max_preview_tris)
        return preview, {**original, **dec, "source": "glb"}
    if lower.endswith(".zip") or data[:2] == b"PK":
        glb = extract_glb_from_zip(io.BytesIO(data))
        return load_scene_from_bytes(glb, filename="model.glb", max_preview_tris=max_preview_tris)
    # Fall back to image relief for raster inputs.
    part = image_to_relief(data)
    return [part], {**scene_stats([part]), "source": "image_relief"}


__all__ = [
    "ImportedPart",
    "decimate_part",
    "decimate_scene",
    "extract_glb_from_zip",
    "image_to_relief",
    "import_glb_scene",
    "inspect_glb_bytes",
    "load_scene_from_bytes",
    "parse_glb",
    "scene_stats",
]
