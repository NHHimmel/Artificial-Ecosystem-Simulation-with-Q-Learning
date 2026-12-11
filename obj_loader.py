"""
obj_loader.py — Wavefront .obj and .mtl mesh loader for PyOpenGL.

Supports multi-material .obj files, smooth/flat normals (with automatic fallback normal
computation), fan triangulation of polygons, and compiled OpenGL display lists for fast
rendering at 60 FPS.
"""

import math
import os
from OpenGL.GL import *


def _parse_mtl(mtl_path):
    """Parses a Wavefront .mtl material file into a dict of material properties."""
    materials = {}
    if not os.path.exists(mtl_path):
        return materials

    current = None
    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0]
            if key == "newmtl" and len(parts) >= 2:
                mat_name = " ".join(parts[1:])
                current = {
                    "Ka": (0.2, 0.2, 0.2),
                    "Kd": (0.75, 0.75, 0.75),
                    "Ks": (0.15, 0.15, 0.15),
                    "Ns": 24.0,
                    "d": 1.0,
                }
                materials[mat_name] = current
            elif current is not None:
                if key in ("Ka", "Kd", "Ks") and len(parts) >= 4:
                    current[key] = (float(parts[1]), float(parts[2]), float(parts[3]))
                elif key == "Ns" and len(parts) >= 2:
                    current["Ns"] = max(1.0, min(128.0, float(parts[1])))
                elif key == "d" and len(parts) >= 2:
                    current["d"] = float(parts[1])
    return materials


def _compute_face_normal(p0, p1, p2):
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-8:
        return (0.0, 1.0, 0.0)
    return (nx / length, ny / length, nz / length)


class OBJMesh:
    """Represents a loaded Wavefront .obj mesh with materials and a cached GL display list."""

    def __init__(self, filepath):
        self.filepath = filepath
        self.vertices = []
        self.normals = []
        self.materials = {}
        # List of (material_name, [(v_idx, n_idx_or_None), ...]) triangulated faces
        self.triangles = []
        self.bounds_min = [0.0, 0.0, 0.0]
        self.bounds_max = [0.0, 0.0, 0.0]
        self._gl_list = None
        self._gl_list_override_color = None
        self._load(filepath)

    def _load(self, filepath):
        base_dir = os.path.dirname(filepath)
        current_mat = None

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                tag = parts[0]

                if tag == "mtllib" and len(parts) >= 2:
                    mtl_file = " ".join(parts[1:])
                    mtl_path = os.path.join(base_dir, mtl_file)
                    self.materials.update(_parse_mtl(mtl_path))
                elif tag == "usemtl" and len(parts) >= 2:
                    current_mat = " ".join(parts[1:])
                elif tag == "v" and len(parts) >= 4:
                    self.vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif tag == "vn" and len(parts) >= 4:
                    self.normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif tag == "f" and len(parts) >= 4:
                    face_verts = []
                    n_verts = len(self.vertices)
                    n_norms = len(self.normals)
                    for token in parts[1:]:
                        vals = token.split("/")
                        vi = int(vals[0])
                        vi = (n_verts + vi) if vi < 0 else (vi - 1)
                        ni = None
                        if len(vals) >= 3 and vals[2]:
                            ni_raw = int(vals[2])
                            ni = (n_norms + ni_raw) if ni_raw < 0 else (ni_raw - 1)
                        face_verts.append((vi, ni))

                    # Fan triangulate polygons (triangles, quads, n-gons)
                    for i in range(1, len(face_verts) - 1):
                        self.triangles.append((current_mat, (face_verts[0], face_verts[i], face_verts[i + 1])))

        if self.vertices:
            xs = [v[0] for v in self.vertices]
            ys = [v[1] for v in self.vertices]
            zs = [v[2] for v in self.vertices]
            self.bounds_min = [min(xs), min(ys), min(zs)]
            self.bounds_max = [max(xs), max(ys), max(zs)]

    def _emit_geometry(self, use_materials=True):
        """Issues immediate-mode OpenGL commands (called once to compile into a display list)."""
        last_mat = "__unset__"
        glBegin(GL_TRIANGLES)
        for mat_name, tri in self.triangles:
            if use_materials and mat_name != last_mat:
                glEnd()
                mat = self.materials.get(mat_name)
                if mat:
                    ka = mat["Ka"]
                    kd = mat["Kd"]
                    ks = mat["Ks"]
                    ns = mat["Ns"]
                    # With GL_COLOR_MATERIAL enabled on ambient+diffuse, set glColor + specular
                    glColor3f(kd[0], kd[1], kd[2])
                    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, [ka[0], ka[1], ka[2], 1.0])
                    glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, [kd[0], kd[1], kd[2], 1.0])
                    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [ks[0], ks[1], ks[2], 1.0])
                    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, ns)
                else:
                    glColor3f(0.75, 0.75, 0.75)
                last_mat = mat_name
                glBegin(GL_TRIANGLES)

            # Compute fallback face normal if any vertex lacks vn
            fallback_n = None
            if any(ni is None for _, ni in tri):
                p0 = self.vertices[tri[0][0]]
                p1 = self.vertices[tri[1][0]]
                p2 = self.vertices[tri[2][0]]
                fallback_n = _compute_face_normal(p0, p1, p2)

            for vi, ni in tri:
                if ni is not None and 0 <= ni < len(self.normals):
                    nx, ny, nz = self.normals[ni]
                    glNormal3f(nx, ny, nz)
                elif fallback_n is not None:
                    glNormal3f(fallback_n[0], fallback_n[1], fallback_n[2])
                vx, vy, vz = self.vertices[vi]
                glVertex3f(vx, vy, vz)
        glEnd()

    def compile(self):
        """Compiles mesh geometry into an OpenGL display list (requires an active GL context)."""
        if self._gl_list is None:
            self._gl_list = glGenLists(1)
            glNewList(self._gl_list, GL_COMPILE)
            self._emit_geometry(use_materials=True)
            glEndList()
        if self._gl_list_override_color is None:
            self._gl_list_override_color = glGenLists(1)
            glNewList(self._gl_list_override_color, GL_COMPILE)
            self._emit_geometry(use_materials=False)
            glEndList()

    def draw(self, use_materials=True):
        """Renders the mesh using its compiled OpenGL display list."""
        if self._gl_list is None:
            self.compile()
        if use_materials:
            glCallList(self._gl_list)
        else:
            glCallList(self._gl_list_override_color)


class MeshLibrary:
    """Central cache for all loaded .obj meshes in the scene."""

    def __init__(self, models_dir):
        self.models_dir = models_dir
        self._meshes = {}

    def get(self, name):
        """Loads (if needed) and returns an OBJMesh for '<name>.obj'."""
        if name not in self._meshes:
            filename = name if name.endswith(".obj") else f"{name}.obj"
            path = os.path.join(self.models_dir, filename)
            self._meshes[name] = OBJMesh(path)
        return self._meshes[name]

    def preload(self, names):
        """Loads and compiles all named meshes into OpenGL display lists."""
        for name in names:
            mesh = self.get(name)
            mesh.compile()
