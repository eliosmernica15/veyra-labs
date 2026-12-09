#!/usr/bin/env python3
"""Mesh export/import: glTF 2.0 JSON, binary GLB, PLY (round-trip tested),
3MF (zip + model XML). Stdlib only. STEP/IGES/FBX/USD are deliberately not
claimed here — they need a real CAD kernel (see ml/cad script path)."""
from __future__ import annotations

import base64
import io
import json
import math
import re
import struct
import zipfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

from ml.spatial3d.engine import Mesh, Vec3


def _triangles(mesh: Mesh):
    return mesh.triangulated_faces()


def export_gltf(mesh: Mesh, material: Dict[str, Any] | None = None) -> Dict[str, Any]:
    tris = _triangles(mesh)
    if not tris or len(tris) > 100000:
        raise ValueError("GLTF export requires 1..100000 triangles")
    if any(not math.isfinite(c) for v in mesh.vertices for c in (v.x, v.y, v.z)):
        raise ValueError("mesh positions must be finite")
    if any(i < 0 or i >= len(mesh.vertices) for t in tris for i in t):
        raise ValueError("face index outside vertex range")
    positions: List[float] = []
    normals: List[float] = []
    indices: List[int] = []
    # flat normals per triangle (simple, correct shading for faceted tools)
    expanded: List[Vec3] = []
    for tri in tris:
        n = mesh.face_normal(tri)
        n = n.normalized() if n.length() > 0 else Vec3(0, 0, 1)
        base = len(expanded)
        for i in tri:
            expanded.append(mesh.vertices[i])
            normals.append(n.x); normals.append(n.y); normals.append(n.z)
        indices += [base, base + 1, base + 2]
    for v in expanded:
        positions += [v.x, v.y, v.z]
    pos_bytes = struct.pack(f"<{len(positions)}f", *positions)
    nrm_bytes = struct.pack(f"<{len(normals)}f", *normals)
    idx_bytes = struct.pack(f"<{len(indices)}I", *indices)
    blob = pos_bytes + nrm_bytes + idx_bytes
    mat = material or {"name": "VeyraMaterial", "pbrMetallicRoughness":
                       {"baseColorFactor": [0.2, 0.5, 0.9, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8}}
    return {
        "asset": {"version": "2.0", "generator": "Veyra spatial3d (ASCEND-6)"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh.name}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1},
                                    "indices": 2, "material": 0}]}],
        "materials": [mat],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(expanded), "type": "VEC3",
             "min": [min(getattr(v, axis) for v in expanded) for axis in ("x", "y", "z")],
             "max": [max(getattr(v, axis) for v in expanded) for axis in ("x", "y", "z")]},
            {"bufferView": 1, "componentType": 5126, "count": len(expanded), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": len(indices), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(nrm_bytes), "byteLength": len(idx_bytes), "target": 34963},
        ],
        "buffers": [{"byteLength": len(blob)}],
        "_binary": blob,  # internal: consumed by GLB writer / stripped for JSON export
    }



def export_gltf_json(mesh: Mesh, material: Dict[str, Any] | None = None) -> str:
    """Self-contained glTF 2.0 JSON with embedded base64 buffer."""
    gltf = export_gltf(mesh, material)
    blob = gltf.pop("_binary")
    gltf["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
    return json.dumps(gltf, separators=(",", ":"), allow_nan=False)

def export_glb(mesh: Mesh, material: Dict[str, Any] | None = None) -> bytes:
    gltf = export_gltf(mesh, material)
    blob = gltf.pop("_binary")
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob_pad = b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob) + len(blob_pad)
    out = io.BytesIO()
    out.write(struct.pack("<III", 0x46546C67, 2, total))          # glTF magic
    out.write(struct.pack("<II", len(js), 0x4E4F534A))            # JSON chunk
    out.write(js)
    out.write(struct.pack("<II", len(blob) + len(blob_pad), 0x004E4942))  # BIN chunk
    out.write(blob); out.write(blob_pad)
    return out.getvalue()


def parse_glb(data: bytes, *, weld: bool = False) -> Mesh:
    """Read the simple single-mesh GLB subset emitted here, not arbitrary glTF.

    Flat-normal exports split shared vertices. ``weld=True`` reunites
    coincident positions for topology checks, which may merge intentional seams.
    """
    if len(data) < 20 or len(data) > 25_000_000:
        raise ValueError("invalid or oversized GLB")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        raise ValueError("invalid GLB header")
    offset = 12
    js = bin_chunk = None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("truncated GLB chunk header")
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        if clen % 4 or offset + clen > len(data):
            raise ValueError("invalid GLB chunk length")
        chunk = data[offset:offset + clen]
        if ctype == 0x4E4F534A and js is None:
            js = json.loads(chunk)
        elif ctype == 0x004E4942 and bin_chunk is None:
            bin_chunk = chunk
        offset += clen
    if not isinstance(js, dict) or bin_chunk is None:
        raise ValueError("GLB missing JSON/BIN chunks")
    try:
        prim = js["meshes"][0]["primitives"][0]
        if prim.get("mode", 4) != 4:
            raise ValueError("only triangle-list GLBs are supported")
        accs = js["accessors"]; views = js["bufferViews"]

        def read_accessor(index):
            acc = accs[index]; view = views[acc["bufferView"]]
            if view.get("buffer", 0) != 0 or "sparse" in acc or "byteStride" in view:
                raise ValueError("unsupported GLB accessor")
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            count = acc["count"]
            ncomp = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
            fmt = {5126: "f", 5125: "I", 5123: "H"}[acc["componentType"]]
            size = struct.calcsize(fmt)
            length = count * ncomp * size
            view_start = view.get("byteOffset", 0)
            view_end = view_start + view["byteLength"]
            if not 0 <= count <= 300000 or start < view_start or start + length > view_end or view_end > len(bin_chunk):
                raise ValueError("GLB accessor outside buffer")
            return struct.unpack_from(f"<{count*ncomp}{fmt}", bin_chunk, start)
        positions = read_accessor(prim["attributes"]["POSITION"])
        indices = read_accessor(prim["indices"]) if "indices" in prim else list(range(len(positions) // 3))
        if len(positions) % 3 or len(indices) % 3:
            raise ValueError("invalid triangle data")
        verts = [Vec3(*positions[i:i+3]) for i in range(0, len(positions), 3)]
        if any(not math.isfinite(c) for v in verts for c in v.to_list()) or any(i >= len(verts) for i in indices):
            raise ValueError("invalid GLB coordinates or indices")
        faces = [tuple(indices[i:i+3]) for i in range(0, len(indices), 3)]
        name = js.get("nodes", [{}])[0].get("name", "glb_mesh") if js.get("nodes") else "glb_mesh"
    except (KeyError, IndexError, TypeError, struct.error) as exc:
        raise ValueError("unsupported or malformed GLB") from exc
    mesh = Mesh(name=name, vertices=verts, faces=faces)
    if weld:
        from ml.spatial3d.geometry_ops import weld_vertices
        mesh = weld_vertices(mesh)
    return mesh


def export_ply(mesh: Mesh) -> str:
    tris = _triangles(mesh)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", mesh.name)[:100]
    lines = ["ply", "format ascii 1.0", f"comment Veyra mesh {safe_name}",
             f"element vertex {len(mesh.vertices)}", "property float x", "property float y",
             "property float z", f"element face {len(tris)}",
             "property list uchar int vertex_indices", "end_header"]
    lines += [f"{v.x:.6f} {v.y:.6f} {v.z:.6f}" for v in mesh.vertices]
    lines += ["3 " + " ".join(str(i) for i in t) for t in tris]
    return "\n".join(lines) + "\n"


def parse_ply(text: str) -> Mesh:
    verts: List[Vec3] = []
    faces = []
    in_header = True
    nverts = nfaces = 0
    for line in text.splitlines():
        if in_header:
            if line.startswith("element vertex"):
                nverts = int(line.split()[-1])
            elif line.startswith("element face"):
                nfaces = int(line.split()[-1])
            elif line.strip() == "end_header":
                in_header = False
            continue
        parts = line.split()
        if len(verts) < nverts and len(parts) >= 3:
            verts.append(Vec3(float(parts[0]), float(parts[1]), float(parts[2])))
        elif parts:
            count = int(parts[0])
            idx = tuple(int(x) for x in parts[1:1 + count])
            if len(idx) >= 3:
                faces.append(idx)
    return Mesh(name="ply_mesh", vertices=verts, faces=faces)


def export_3mf(mesh: Mesh, *, unit: str = "millimeter") -> bytes:
    """Write a minimal 3MF package; source coordinates are in the given unit."""
    if unit not in {"micron", "millimeter", "centimeter", "inch", "foot", "meter"}:
        raise ValueError("unsupported 3MF unit")
    tris = _triangles(mesh)
    if not tris or len(tris) > 100000 or len(mesh.vertices) > 300000:
        raise ValueError("3MF export requires a bounded nonempty mesh")
    if any(not math.isfinite(c) for v in mesh.vertices for c in v.to_list()):
        raise ValueError("non-finite coordinate")
    if any(i < 0 or i >= len(mesh.vertices) for tri in tris for i in tri):
        raise ValueError("face index outside vertex range")
    verts_xml = "".join(f'<vertex x="{v.x:.9g}" y="{v.y:.9g}" z="{v.z:.9g}"/>' for v in mesh.vertices)
    tris_xml = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris)
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             f'<model unit="{unit}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             '<resources><object id="1" type="model"><mesh>'
             f"<vertices>{verts_xml}</vertices><triangles>{tris_xml}</triangles>"
             '</mesh></object></resources><build><item objectid="1"/></build></model>')
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                     '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in (("[Content_Types].xml", content_types), ("_rels/.rels", rels), ("3D/3dmodel.model", model)):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, content)
    return buf.getvalue()


def parse_3mf(data: bytes) -> Mesh:
    """Parse the limited single-object 3MF subset emitted by export_3mf."""
    if len(data) > 25_000_000:
        raise ValueError("3MF package too large")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            info = zf.getinfo("3D/3dmodel.model")
            if info.file_size > 10_000_000:
                raise ValueError("3MF model too large")
            root = ET.fromstring(zf.read(info))
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        objects = root.findall("./m:resources/m:object/m:mesh", ns)
        if len(objects) != 1:
            raise ValueError("only one mesh object is supported")
        m = objects[0]
        vertices = [Vec3(float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"]))
                    for v in m.findall("./m:vertices/m:vertex", ns)]
        faces = [(int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"]))
                 for t in m.findall("./m:triangles/m:triangle", ns)]
        if len(vertices) > 300000 or len(faces) > 100000 or not faces or any(
                not math.isfinite(c) for v in vertices for c in v.to_list()) or any(
                i < 0 or i >= len(vertices) for f in faces for i in f):
            raise ValueError("invalid 3MF mesh")
        return Mesh(name="3mf_mesh", vertices=vertices, faces=faces)
    except (zipfile.BadZipFile, KeyError, ET.ParseError, TypeError) as exc:
        raise ValueError("invalid 3MF package") from exc
