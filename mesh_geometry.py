"""
mesh_geometry.py — Pure-Python procedural 3D triangle-mesh builder.

Generates sculpted, low-poly multi-part 3D triangle meshes (wolves, deer, pine/oak trees,
mossy boulders, berry bushes, grass tufts) directly in memory using parametric math.
Tuned for smooth real-time rendering using standard OpenGL GL_TRIANGLES primitives.
"""

import math
import random
import numpy as np


class MeshData:
    """Immutable triangle mesh stored as contiguous NumPy arrays for fast software shading & sorting."""

    def __init__(self, tris, normals, colors, shininess):
        self.tris = np.ascontiguousarray(tris, dtype=np.float32)       # (M, 3, 3)
        self.normals = np.ascontiguousarray(normals, dtype=np.float32) # (M, 3)
        self.colors = np.ascontiguousarray(colors, dtype=np.float32)   # (M, 3)
        self.shininess = np.ascontiguousarray(shininess, dtype=np.float32)
        self.count = len(self.tris)


class TriangleMeshBuilder:
    """Accumulates triangles, outward normals, and per-face base colors."""

    def __init__(self):
        self._tris = []
        self._normals = []
        self._colors = []
        self._shininess = []

    @staticmethod
    def _sub(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    @staticmethod
    def _cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @staticmethod
    def _dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def _normalize(v):
        l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if l < 1e-8:
            return (0.0, 1.0, 0.0)
        return (v[0] / l, v[1] / l, v[2] / l)

    def add_triangle(self, p0, p1, p2, color, shininess=0.15, outward_from=None):
        n = self._normalize(self._cross(self._sub(p1, p0), self._sub(p2, p0)))
        if outward_from is not None:
            cx = (p0[0] + p1[0] + p2[0]) / 3.0 - outward_from[0]
            cy = (p0[1] + p1[1] + p2[1]) / 3.0 - outward_from[1]
            cz = (p0[2] + p1[2] + p2[2]) / 3.0 - outward_from[2]
            if self._dot(n, (cx, cy, cz)) < 0.0:
                p1, p2 = p2, p1
                n = (-n[0], -n[1], -n[2])
        self._tris.append((p0, p1, p2))
        self._normals.append(n)
        self._colors.append(color)
        self._shininess.append(shininess)

    def add_octahedron(self, center, radii, color, shininess=0.15):
        """Compact 8-triangle sculpted diamond/ellipsoid — crisp low-poly look at minimal cost."""
        cx, cy, cz = center
        rx, ry, rz = radii
        top = (cx, cy + ry, cz)
        bot = (cx, cy - ry, cz)
        px = (cx + rx, cy, cz)
        nx = (cx - rx, cy, cz)
        pz = (cx, cy, cz + rz)
        nz = (cx, cy, cz - rz)
        ring = [px, pz, nx, nz]
        for i in range(4):
            a, b = ring[i], ring[(i + 1) % 4]
            self.add_triangle(top, b, a, color, shininess, outward_from=center)
            self.add_triangle(bot, a, b, color, shininess, outward_from=center)

    def add_ellipsoid(self, center, radii, color, slices=5, stacks=3, rot_z=0.0, rot_y=0.0, shininess=0.15):
        cx, cy, cz = center
        rx, ry, rz = radii
        cz_r, sz_r = math.cos(rot_z), math.sin(rot_z)
        cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)

        verts = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices):
                theta = 2.0 * math.pi * j / slices
                lx, ly, lz = rx * sp * math.cos(theta), ry * cp, rz * sp * math.sin(theta)
                x1, y1, z1 = lx * cz_r - ly * sz_r, lx * sz_r + ly * cz_r, lz
                x2, y2, z2 = x1 * cy_r + z1 * sy_r, y1, -x1 * sy_r + z1 * cy_r
                verts.append((cx + x2, cy + y2, cz + z2))

        for i in range(stacks):
            for j in range(slices):
                jn = (j + 1) % slices
                a = verts[i * slices + j]
                b = verts[i * slices + jn]
                c = verts[(i + 1) * slices + j]
                d = verts[(i + 1) * slices + jn]
                if i > 0:
                    self.add_triangle(a, b, d, color, shininess, outward_from=center)
                if i < stacks - 1:
                    self.add_triangle(a, d, c, color, shininess, outward_from=center)

    def add_loft_x(self, sections, color, sides=5, cap_start=True, cap_end=True, shininess=0.15):
        rings = []
        for x, yc, zc, ry, rz in sections:
            ring = []
            for j in range(sides):
                a = 2.0 * math.pi * j / sides
                ring.append((x, yc + ry * math.sin(a), zc + rz * math.cos(a)))
            rings.append(ring)

        for i in range(len(sections) - 1):
            r0, r1 = rings[i], rings[i + 1]
            mid = (
                0.5 * (sections[i][0] + sections[i + 1][0]),
                0.5 * (sections[i][1] + sections[i + 1][1]),
                0.5 * (sections[i][2] + sections[i + 1][2]),
            )
            for j in range(sides):
                jn = (j + 1) % sides
                self.add_triangle(r0[j], r1[j], r1[jn], color, shininess, outward_from=mid)
                self.add_triangle(r0[j], r1[jn], r0[jn], color, shininess, outward_from=mid)

        if cap_start:
            x0, yc0, zc0, _, _ = sections[0]
            center = (x0, yc0, zc0)
            inner = (x0 + 0.1, yc0, zc0)
            for j in range(sides):
                self.add_triangle(center, rings[0][j], rings[0][(j + 1) % sides], color, shininess, outward_from=inner)

        if cap_end:
            xe, yce, zce, _, _ = sections[-1]
            center = (xe, yce, zce)
            inner = (xe - 0.1, yce, zce)
            for j in range(sides):
                self.add_triangle(center, rings[-1][(j + 1) % sides], rings[-1][j], color, shininess, outward_from=inner)

    def add_loft_y(self, sections, color, sides=5, cap_bottom=False, cap_top=False, twist=0.0, shininess=0.15):
        rings = []
        for idx, (y, xc, zc, rx, rz) in enumerate(sections):
            ang_off = twist * idx
            ring = []
            for j in range(sides):
                a = 2.0 * math.pi * j / sides + ang_off
                ring.append((xc + rx * math.cos(a), y, zc + rz * math.sin(a)))
            rings.append(ring)

        for i in range(len(sections) - 1):
            r0, r1 = rings[i], rings[i + 1]
            mid = (
                0.5 * (sections[i][1] + sections[i + 1][1]),
                0.5 * (sections[i][0] + sections[i + 1][0]),
                0.5 * (sections[i][2] + sections[i + 1][2]),
            )
            for j in range(sides):
                jn = (j + 1) % sides
                self.add_triangle(r0[j], r1[jn], r1[j], color, shininess, outward_from=mid)
                self.add_triangle(r0[j], r0[jn], r1[jn], color, shininess, outward_from=mid)

        if cap_bottom:
            y0, xc0, zc0, _, _ = sections[0]
            center = (xc0, y0, zc0)
            inner = (xc0, y0 + 0.1, zc0)
            for j in range(sides):
                self.add_triangle(center, rings[0][(j + 1) % sides], rings[0][j], color, shininess, outward_from=inner)

        if cap_top:
            ye, xce, zce, _, _ = sections[-1]
            center = (xce, ye, zce)
            inner = (xce, ye - 0.1, zce)
            for j in range(sides):
                self.add_triangle(center, rings[-1][j], rings[-1][(j + 1) % sides], color, shininess, outward_from=inner)

    def add_cone_y(self, y_bot, y_top, radius, color, sides=6, twist=0.0, cap_bottom=True):
        apex = (0.0, y_top, 0.0)
        ring = []
        for j in range(sides):
            a = 2.0 * math.pi * j / sides + twist
            ring.append((radius * math.cos(a), y_bot, radius * math.sin(a)))
        mid = (0.0, (y_bot + y_top) * 0.4, 0.0)
        for j in range(sides):
            jn = (j + 1) % sides
            self.add_triangle(ring[j], apex, ring[jn], color, 0.12, outward_from=mid)
        if cap_bottom:
            c = (0.0, y_bot, 0.0)
            for j in range(sides):
                self.add_triangle(c, ring[(j + 1) % sides], ring[j], color, 0.10, outward_from=mid)

    def add_pyramid(self, base_pts, apex, color, shininess=0.15):
        bx = sum(p[0] for p in base_pts) / len(base_pts)
        by = sum(p[1] for p in base_pts) / len(base_pts)
        bz = sum(p[2] for p in base_pts) / len(base_pts)
        mid = ((bx + apex[0]) * 0.5, (by + apex[1]) * 0.5, (bz + apex[2]) * 0.5)
        n = len(base_pts)
        for i in range(n):
            self.add_triangle(base_pts[i], base_pts[(i + 1) % n], apex, color, shininess, outward_from=mid)

    def build(self):
        return MeshData(self._tris, self._normals, self._colors, self._shininess)


def _build_predator_parts():
    fur = (0.78, 0.28, 0.15)
    belly = (0.92, 0.84, 0.72)
    dark = (0.36, 0.12, 0.08)
    nose = (0.08, 0.07, 0.07)
    eye = (1.00, 0.82, 0.15)
    paw = (0.20, 0.13, 0.11)
    tip = (0.95, 0.92, 0.86)

    # Body (~46 tris)
    b = TriangleMeshBuilder()
    b.add_loft_x(
        [
            (-0.74, 0.02, 0.0, 0.10, 0.10),
            (-0.48, 0.06, 0.0, 0.27, 0.24),
            (0.02, 0.03, 0.0, 0.24, 0.22),
            (0.46, 0.08, 0.0, 0.31, 0.27),
            (0.70, 0.13, 0.0, 0.19, 0.17),
        ],
        fur,
        sides=5,
        cap_start=True,
        cap_end=True,
    )
    b.add_octahedron((0.22, -0.13, 0.0), (0.38, 0.12, 0.18), belly)
    b.add_octahedron((0.18, 0.30, 0.0), (0.44, 0.07, 0.12), dark)
    body_mesh = b.build()

    # Head (~48 tris)
    h = TriangleMeshBuilder()
    h.add_loft_x(
        [
            (-0.04, 0.0, 0.0, 0.17, 0.16),
            (0.28, 0.17, 0.0, 0.21, 0.20),
            (0.50, 0.16, 0.0, 0.15, 0.14),
            (0.84, 0.11, 0.0, 0.06, 0.06),
        ],
        fur,
        sides=5,
        cap_start=False,
        cap_end=True,
    )
    h.add_octahedron((0.86, 0.12, 0.0), (0.055, 0.05, 0.055), nose, shininess=0.65)
    h.add_octahedron((0.50, 0.24, 0.13), (0.048, 0.045, 0.045), eye, shininess=0.80)
    h.add_octahedron((0.50, 0.24, -0.13), (0.048, 0.045, 0.045), eye, shininess=0.80)
    # Pointed triangular ears
    for s in (-1.0, 1.0):
        base = [
            (0.20, 0.30, s * 0.08),
            (0.36, 0.30, s * 0.10),
            (0.28, 0.30, s * 0.20),
        ]
        h.add_pyramid(base, (0.26, 0.60, s * 0.16), dark)
    head_mesh = h.build()

    # Leg (~16 tris each)
    l = TriangleMeshBuilder()
    l.add_loft_y(
        [(-0.62, 0.02, 0.0, 0.065, 0.06), (0.02, 0.0, 0.0, 0.105, 0.095)],
        (0.64, 0.22, 0.13),
        sides=4,
    )
    l.add_octahedron((0.05, -0.64, 0.0), (0.10, 0.055, 0.075), paw)
    leg_mesh = l.build()

    # Tail (~16 tris)
    t = TriangleMeshBuilder()
    t.add_loft_x([(-0.52, -0.12, 0.0, 0.11, 0.11), (0.02, 0.0, 0.0, 0.07, 0.07)], fur, sides=4, cap_start=False, cap_end=False)
    t.add_loft_x([(-0.78, -0.10, 0.0, 0.02, 0.02), (-0.51, -0.12, 0.0, 0.105, 0.105)], tip, sides=4, cap_start=False, cap_end=False)
    tail_mesh = t.build()

    return {
        "predator_body": body_mesh,
        "predator_head": head_mesh,
        "predator_leg": leg_mesh,
        "predator_tail": tail_mesh,
    }


def _build_prey_parts():
    coat = (0.80, 0.60, 0.35)
    belly = (0.96, 0.92, 0.85)
    nose = (0.12, 0.10, 0.09)
    antler = (0.90, 0.84, 0.72)
    hoof = (0.15, 0.13, 0.12)

    # Body (~52 tris)
    b = TriangleMeshBuilder()
    b.add_loft_x(
        [
            (-0.64, 0.03, 0.0, 0.09, 0.09),
            (-0.40, 0.06, 0.0, 0.25, 0.22),
            (0.18, 0.05, 0.0, 0.25, 0.21),
            (0.56, 0.13, 0.0, 0.17, 0.15),
        ],
        coat,
        sides=5,
        cap_start=True,
        cap_end=True,
    )
    b.add_octahedron((-0.54, 0.04, 0.0), (0.14, 0.17, 0.16), belly)
    b.add_octahedron((0.0, -0.10, 0.0), (0.38, 0.11, 0.14), belly)
    body_mesh = b.build()

    # Head + Neck + Ears + Antlers (~54 tris)
    h = TriangleMeshBuilder()
    h.add_loft_y(
        [(-0.04, 0.0, 0.0, 0.13, 0.12), (0.52, 0.18, 0.0, 0.11, 0.10)],
        coat,
        sides=4,
    )
    h.add_loft_x(
        [(0.12, 0.56, 0.0, 0.15, 0.14), (0.40, 0.55, 0.0, 0.12, 0.11), (0.66, 0.50, 0.0, 0.055, 0.055)],
        coat,
        sides=5,
        cap_start=True,
        cap_end=True,
    )
    h.add_octahedron((0.68, 0.50, 0.0), (0.045, 0.04, 0.045), nose, shininess=0.55)
    # Ears + antlers (compact triangular spikes)
    for s in (-1.0, 1.0):
        ebase = [(0.14, 0.64, s * 0.10), (0.24, 0.64, s * 0.10), (0.18, 0.62, s * 0.20)]
        h.add_pyramid(ebase, (0.14, 0.84, s * 0.24), coat)
        abase = [(0.20, 0.68, s * 0.04), (0.27, 0.68, s * 0.04), (0.24, 0.68, s * 0.10)]
        h.add_pyramid(abase, (0.30, 1.12, s * 0.22), antler, shininess=0.30)
        tbase = [(0.24, 0.86, s * 0.10), (0.29, 0.86, s * 0.10), (0.26, 0.86, s * 0.15)]
        h.add_pyramid(tbase, (0.40, 1.04, s * 0.16), antler, shininess=0.30)
    head_mesh = h.build()

    # Leg (~14 tris)
    l = TriangleMeshBuilder()
    l.add_loft_y([(-0.62, 0.01, 0.0, 0.045, 0.045), (0.02, 0.0, 0.0, 0.082, 0.078)], (0.72, 0.52, 0.30), sides=4)
    l.add_octahedron((0.02, -0.65, 0.0), (0.055, 0.045, 0.055), hoof)
    leg_mesh = l.build()

    # Tail (~8 tris)
    t = TriangleMeshBuilder()
    t.add_octahedron((-0.11, 0.06, 0.0), (0.14, 0.09, 0.08), belly)
    tail_mesh = t.build()

    return {
        "prey_body": body_mesh,
        "prey_head": head_mesh,
        "prey_leg": leg_mesh,
        "prey_tail": tail_mesh,
    }


def _build_environment_parts():
    # Pine Tree (~46 tris)
    pine = TriangleMeshBuilder()
    pine.add_loft_y([(0.0, 0.0, 0.0, 0.26, 0.26), (2.20, 0.0, 0.0, 0.13, 0.13)], (0.38, 0.24, 0.14), sides=5)
    pine.add_cone_y(1.05, 2.35, 1.18, (0.10, 0.35, 0.14), sides=6, twist=0.0, cap_bottom=False)
    pine.add_cone_y(1.95, 3.25, 0.92, (0.14, 0.46, 0.18), sides=6, twist=0.3, cap_bottom=False)
    pine.add_cone_y(2.80, 4.30, 0.62, (0.20, 0.56, 0.22), sides=6, twist=0.6, cap_bottom=False)

    # Oak Tree (~54 tris)
    oak = TriangleMeshBuilder()
    oak.add_loft_y([(0.0, 0.0, 0.0, 0.30, 0.28), (2.15, 0.0, 0.0, 0.14, 0.14)], (0.42, 0.28, 0.16), sides=5)
    oak.add_ellipsoid((0.0, 2.75, 0.0), (0.98, 0.74, 0.92), (0.17, 0.46, 0.16), slices=5, stacks=3)
    oak.add_octahedron((0.55, 2.50, 0.30), (0.64, 0.52, 0.60), (0.25, 0.58, 0.20))
    oak.add_octahedron((-0.52, 2.54, -0.26), (0.64, 0.52, 0.60), (0.18, 0.50, 0.16))
    oak.add_octahedron((0.08, 3.28, 0.05), (0.66, 0.46, 0.64), (0.35, 0.66, 0.22))

    # Mossy Boulder (~42 tris)
    rock = TriangleMeshBuilder()
    rng = random.Random(42)
    slices, stacks = 6, 3
    verts = []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(slices):
            theta = 2.0 * math.pi * j / slices
            nx, ny, nz = sp * math.cos(theta), cp, sp * math.sin(theta)
            noise = 1.0 + 0.16 * math.sin(nx * 3.7 + nz * 2.9) + 0.08 * rng.uniform(-1.0, 1.0)
            verts.append((nx * 0.98 * noise, max(0.0, (ny * 0.66 + 0.42) * noise), nz * 0.90 * noise))

    center = (0.0, 0.35, 0.0)
    for i in range(stacks):
        for j in range(slices):
            jn = (j + 1) % slices
            a, b = verts[i * slices + j], verts[i * slices + jn]
            c, d = verts[(i + 1) * slices + j], verts[(i + 1) * slices + jn]
            tris = []
            if i > 0:
                tris.append((a, b, d))
            if i < stacks - 1:
                tris.append((a, d, c))
            for p0, p1, p2 in tris:
                ay = (p0[1] + p1[1] + p2[1]) / 3.0
                ax = (p0[0] + p1[0] + p2[0]) / 3.0
                if ay > 0.72 and ax > -0.25:
                    col = (0.25, 0.50, 0.20)
                elif (i + j) % 2 == 0:
                    col = (0.54, 0.51, 0.47)
                else:
                    col = (0.45, 0.46, 0.48)
                rock.add_triangle(p0, p1, p2, col, 0.12, outward_from=center)
    rock.add_octahedron((0.68, 0.22, 0.36), (0.34, 0.24, 0.28), (0.50, 0.48, 0.45))

    # Berry Bush (~44 tris)
    bush = TriangleMeshBuilder()
    bush.add_ellipsoid((0.0, 0.32, 0.0), (0.50, 0.36, 0.48), (0.16, 0.52, 0.19), slices=5, stacks=3)
    for pos, col in [
        ((0.02, 0.64, 0.04), (0.98, 0.80, 0.14)),
        ((0.28, 0.46, 0.20), (0.96, 0.26, 0.18)),
        ((-0.26, 0.48, 0.12), (0.98, 0.80, 0.14)),
        ((0.14, 0.50, -0.24), (0.96, 0.26, 0.18)),
    ]:
        bush.add_octahedron(pos, (0.13, 0.12, 0.13), col, shininess=0.70)

    # Grass Tuft (6 double-sided blades)
    grass = TriangleMeshBuilder()
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        px, pz = -sa * 0.08, ca * 0.08
        h = 0.46 + (k % 2) * 0.12
        tip = (ca * 0.22, h, sa * 0.22)
        p0 = (ca * 0.04 - px, 0.0, sa * 0.04 - pz)
        p1 = (ca * 0.04 + px, 0.0, sa * 0.04 + pz)
        col = (0.30, 0.62, 0.22) if k % 2 == 0 else (0.20, 0.52, 0.18)
        grass.add_triangle(p0, p1, tip, col, 0.10)
        grass.add_triangle(p1, p0, tip, col, 0.10)

    return {
        "pine_tree": pine.build(),
        "oak_tree": oak.build(),
        "rock": rock.build(),
        "bush_food": bush.build(),
        "grass_tuft": grass.build(),
    }


_MESH_CACHE = None


def get_mesh_library():
    """Returns dict of all procedurally generated MeshData objects (built once in memory)."""
    global _MESH_CACHE
    if _MESH_CACHE is None:
        _MESH_CACHE = {}
        _MESH_CACHE.update(_build_predator_parts())
        _MESH_CACHE.update(_build_prey_parts())
        _MESH_CACHE.update(_build_environment_parts())
    return _MESH_CACHE
