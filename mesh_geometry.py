import math
import random
import numpy as np


class MeshData:
    def __init__(self, tris, normals, colors, shininess):
        self.tris = np.ascontiguousarray(tris, dtype=np.float32)
        self.normals = np.ascontiguousarray(normals, dtype=np.float32)
        self.colors = np.ascontiguousarray(colors, dtype=np.float32)
        self.shininess = np.ascontiguousarray(shininess, dtype=np.float32)


class TriangleMeshBuilder:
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
        length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if length < 1e-8:
            return (0.0, 1.0, 0.0)
        return (v[0] / length, v[1] / length, v[2] / length)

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
        cx, cy, cz = center
        rx, ry, rz = radii
        top = (cx, cy + ry, cz)
        bot = (cx, cy - ry, cz)
        ring = [
            (cx + rx, cy, cz),
            (cx, cy, cz + rz),
            (cx - rx, cy, cz),
            (cx, cy, cz - rz),
        ]
        for i in range(4):
            a, b = ring[i], ring[(i + 1) % 4]
            self.add_triangle(top, b, a, color, shininess, outward_from=center)
            self.add_triangle(bot, a, b, color, shininess, outward_from=center)

    def add_ellipsoid(self, center, radii, color, slices=5, stacks=3, shininess=0.15):
        cx, cy, cz = center
        rx, ry, rz = radii
        verts = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices):
                theta = 2.0 * math.pi * j / slices
                verts.append((
                    cx + rx * sp * math.cos(theta),
                    cy + ry * cp,
                    cz + rz * sp * math.sin(theta),
                ))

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
            rings.append([
                (x, yc + ry * math.sin(2.0 * math.pi * j / sides), zc + rz * math.cos(2.0 * math.pi * j / sides))
                for j in range(sides)
            ])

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

    def add_loft_y(self, sections, color, sides=5, shininess=0.15):
        rings = []
        for y, xc, zc, rx, rz in sections:
            rings.append([
                (xc + rx * math.cos(2.0 * math.pi * j / sides), y, zc + rz * math.sin(2.0 * math.pi * j / sides))
                for j in range(sides)
            ])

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

    def add_cone_y(self, y_bot, y_top, radius, color, sides=6, twist=0.0):
        apex = (0.0, y_top, 0.0)
        ring = [
            (radius * math.cos(2.0 * math.pi * j / sides + twist), y_bot, radius * math.sin(2.0 * math.pi * j / sides + twist))
            for j in range(sides)
        ]
        mid = (0.0, (y_bot + y_top) * 0.4, 0.0)
        for j in range(sides):
            self.add_triangle(ring[j], apex, ring[(j + 1) % sides], color, 0.12, outward_from=mid)

    def add_pyramid(self, base_pts, apex, color, shininess=0.15):
        n = len(base_pts)
        bx = sum(p[0] for p in base_pts) / n
        by = sum(p[1] for p in base_pts) / n
        bz = sum(p[2] for p in base_pts) / n
        mid = ((bx + apex[0]) * 0.5, (by + apex[1]) * 0.5, (bz + apex[2]) * 0.5)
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

    body = TriangleMeshBuilder()
    body.add_loft_x(
        [
            (-0.74, 0.02, 0.0, 0.10, 0.10),
            (-0.48, 0.06, 0.0, 0.27, 0.24),
            (0.02, 0.03, 0.0, 0.24, 0.22),
            (0.46, 0.08, 0.0, 0.31, 0.27),
            (0.70, 0.13, 0.0, 0.19, 0.17),
        ],
        fur,
    )
    body.add_octahedron((0.22, -0.13, 0.0), (0.38, 0.12, 0.18), belly)
    body.add_octahedron((0.18, 0.30, 0.0), (0.44, 0.07, 0.12), dark)

    head = TriangleMeshBuilder()
    head.add_loft_x(
        [
            (-0.04, 0.0, 0.0, 0.17, 0.16),
            (0.28, 0.17, 0.0, 0.21, 0.20),
            (0.50, 0.16, 0.0, 0.15, 0.14),
            (0.84, 0.11, 0.0, 0.06, 0.06),
        ],
        fur,
        cap_start=False,
    )
    head.add_octahedron((0.86, 0.12, 0.0), (0.055, 0.05, 0.055), nose, shininess=0.65)
    head.add_octahedron((0.50, 0.24, 0.13), (0.048, 0.045, 0.045), eye, shininess=0.80)
    head.add_octahedron((0.50, 0.24, -0.13), (0.048, 0.045, 0.045), eye, shininess=0.80)
    for s in (-1.0, 1.0):
        head.add_pyramid(
            [(0.20, 0.30, s * 0.08), (0.36, 0.30, s * 0.10), (0.28, 0.30, s * 0.20)],
            (0.26, 0.60, s * 0.16),
            dark,
        )

    leg = TriangleMeshBuilder()
    leg.add_loft_y([(-0.62, 0.02, 0.0, 0.065, 0.06), (0.02, 0.0, 0.0, 0.105, 0.095)], (0.64, 0.22, 0.13), sides=4)
    leg.add_octahedron((0.05, -0.64, 0.0), (0.10, 0.055, 0.075), paw)

    tail = TriangleMeshBuilder()
    tail.add_loft_x([(-0.52, -0.12, 0.0, 0.11, 0.11), (0.02, 0.0, 0.0, 0.07, 0.07)], fur, sides=4, cap_start=False, cap_end=False)
    tail.add_loft_x([(-0.78, -0.10, 0.0, 0.02, 0.02), (-0.51, -0.12, 0.0, 0.105, 0.105)], tip, sides=4, cap_start=False, cap_end=False)

    return {
        "predator_body": body.build(),
        "predator_head": head.build(),
        "predator_leg": leg.build(),
        "predator_tail": tail.build(),
    }


def _build_prey_parts():
    coat = (0.80, 0.60, 0.35)
    belly = (0.96, 0.92, 0.85)
    nose = (0.12, 0.10, 0.09)
    antler = (0.90, 0.84, 0.72)
    hoof = (0.15, 0.13, 0.12)

    body = TriangleMeshBuilder()
    body.add_loft_x(
        [
            (-0.64, 0.03, 0.0, 0.09, 0.09),
            (-0.40, 0.06, 0.0, 0.25, 0.22),
            (0.18, 0.05, 0.0, 0.25, 0.21),
            (0.56, 0.13, 0.0, 0.17, 0.15),
        ],
        coat,
    )
    body.add_octahedron((-0.54, 0.04, 0.0), (0.14, 0.17, 0.16), belly)
    body.add_octahedron((0.0, -0.10, 0.0), (0.38, 0.11, 0.14), belly)

    head = TriangleMeshBuilder()
    head.add_loft_y([(-0.04, 0.0, 0.0, 0.13, 0.12), (0.52, 0.18, 0.0, 0.11, 0.10)], coat, sides=4)
    head.add_loft_x([(0.12, 0.56, 0.0, 0.15, 0.14), (0.40, 0.55, 0.0, 0.12, 0.11), (0.66, 0.50, 0.0, 0.055, 0.055)], coat)
    head.add_octahedron((0.68, 0.50, 0.0), (0.045, 0.04, 0.045), nose, shininess=0.55)
    for s in (-1.0, 1.0):
        head.add_pyramid([(0.14, 0.64, s * 0.10), (0.24, 0.64, s * 0.10), (0.18, 0.62, s * 0.20)], (0.14, 0.84, s * 0.24), coat)
        head.add_pyramid([(0.20, 0.68, s * 0.04), (0.27, 0.68, s * 0.04), (0.24, 0.68, s * 0.10)], (0.30, 1.12, s * 0.22), antler, shininess=0.30)
        head.add_pyramid([(0.24, 0.86, s * 0.10), (0.29, 0.86, s * 0.10), (0.26, 0.86, s * 0.15)], (0.40, 1.04, s * 0.16), antler, shininess=0.30)

    leg = TriangleMeshBuilder()
    leg.add_loft_y([(-0.62, 0.01, 0.0, 0.045, 0.045), (0.02, 0.0, 0.0, 0.082, 0.078)], (0.72, 0.52, 0.30), sides=4)
    leg.add_octahedron((0.02, -0.65, 0.0), (0.055, 0.045, 0.055), hoof)

    tail = TriangleMeshBuilder()
    tail.add_octahedron((-0.11, 0.06, 0.0), (0.14, 0.09, 0.08), belly)

    return {
        "prey_body": body.build(),
        "prey_head": head.build(),
        "prey_leg": leg.build(),
        "prey_tail": tail.build(),
    }


def _build_environment_parts():
    pine = TriangleMeshBuilder()
    pine.add_loft_y([(0.0, 0.0, 0.0, 0.26, 0.26), (2.20, 0.0, 0.0, 0.13, 0.13)], (0.38, 0.24, 0.14), sides=5)
    pine.add_cone_y(1.05, 2.35, 1.18, (0.10, 0.35, 0.14), sides=6, twist=0.0)
    pine.add_cone_y(1.95, 3.25, 0.92, (0.14, 0.46, 0.18), sides=6, twist=0.3)
    pine.add_cone_y(2.80, 4.30, 0.62, (0.20, 0.56, 0.22), sides=6, twist=0.6)

    oak = TriangleMeshBuilder()
    oak.add_loft_y([(0.0, 0.0, 0.0, 0.30, 0.28), (2.15, 0.0, 0.0, 0.14, 0.14)], (0.42, 0.28, 0.16), sides=5)
    oak.add_ellipsoid((0.0, 2.75, 0.0), (0.98, 0.74, 0.92), (0.17, 0.46, 0.16))
    oak.add_octahedron((0.55, 2.50, 0.30), (0.64, 0.52, 0.60), (0.25, 0.58, 0.20))
    oak.add_octahedron((-0.52, 2.54, -0.26), (0.64, 0.52, 0.60), (0.18, 0.50, 0.16))
    oak.add_octahedron((0.08, 3.28, 0.05), (0.66, 0.46, 0.64), (0.35, 0.66, 0.22))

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

    bush = TriangleMeshBuilder()
    bush.add_ellipsoid((0.0, 0.32, 0.0), (0.50, 0.36, 0.48), (0.16, 0.52, 0.19))
    for pos, col in [
        ((0.02, 0.64, 0.04), (0.98, 0.80, 0.14)),
        ((0.28, 0.46, 0.20), (0.96, 0.26, 0.18)),
        ((-0.26, 0.48, 0.12), (0.98, 0.80, 0.14)),
        ((0.14, 0.50, -0.24), (0.96, 0.26, 0.18)),
    ]:
        bush.add_octahedron(pos, (0.13, 0.12, 0.13), col, shininess=0.70)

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
    global _MESH_CACHE
    if _MESH_CACHE is None:
        _MESH_CACHE = {}
        _MESH_CACHE.update(_build_predator_parts())
        _MESH_CACHE.update(_build_prey_parts())
        _MESH_CACHE.update(_build_environment_parts())
    return _MESH_CACHE
