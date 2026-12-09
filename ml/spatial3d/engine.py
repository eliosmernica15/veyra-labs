#!/usr/bin/env python3
"""VEYRA spatial intelligence — deterministic 3D mathematics & meshes.

Separates *mathematical spatial computation* (vectors, matrices,
quaternions, transforms, mesh verification, procedural geometry,
Blender/CadQuery script generation) from *visual 3D understanding*
(a VLM/3D-generator specialist, registered separately and never
claimed when its weights are absent). Stdlib-only core so it runs
anywhere, including the $0 CPU box.
"""
from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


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
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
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
        bpy.ops.mesh.primitive_cube_add(size=2)  # placeholder removed if object exists
        bpy.ops.object.select_all(action='DESELECT')
        mesh = bpy.data.meshes.new("{mesh.name}")
        verts = [{verts}]
        faces = [{faces}]
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new("{mesh.name}", mesh)
        bpy.context.collection.objects.link(obj)
        mat = bpy.data.materials.new(name="VeyraMaterial")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = ({r}, {g}, {b}, 1.0)
        obj.data.materials.append(mat)
        # Remove the placeholder cube
        for o in list(bpy.data.objects):
            if o.name.startswith("Cube") and o is not obj:
                bpy.data.objects.remove(o, do_unlink=True)
        print("Veyra mesh created:", obj.name, "vertices:", len(verts), "faces:", len(faces))
        """).replace("bpy.ops.mesh.primitive_cube_add(size=2)  # placeholder removed if object exists\n", "")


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
