"""
generate_meshes.py — Procedurally generates realistic Wavefront (.obj + .mtl) 3D meshes
for the Artificial Ecosystem Simulation.

Run once (or automatically if assets/models is missing) to produce standard .obj/.mtl files
with smooth normals and multi-material shading in assets/models/.
"""

import math
import os
import random

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "models")


class MeshBuilder:
    """Builds multi-material triangle meshes and exports standard Wavefront .obj + .mtl."""

    def __init__(self, name):
        self.name = name
        self.vertices = []   # list of (x, y, z)
        self.normals = []    # list of (nx, ny, nz)
        self.materials = {}  # mat_name -> dict(Ka, Kd, Ks, Ns)
        self.faces = []      # list of (mat_name, [(v_idx, n_idx), ...])  (1-based indices)

    def add_material(self, mat_name, kd, ka=None, ks=(0.15, 0.15, 0.15), ns=24.0):
        if ka is None:
            ka = (kd[0] * 0.35, kd[1] * 0.35, kd[2] * 0.35)
        self.materials[mat_name] = {"Ka": ka, "Kd": kd, "Ks": ks, "Ns": ns}

    @staticmethod
    def _normalize(v):
        length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if length < 1e-8:
            return (0.0, 1.0, 0.0)
        return (v[0] / length, v[1] / length, v[2] / length)

    @staticmethod
    def _cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @staticmethod
    def _sub(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _add_part(self, verts, tris, mat_name, smooth=True):
        """Adds a list of local vertices and triangle index tuples (0-based) with computed normals."""
        base_v = len(self.vertices)
        for v in verts:
            self.vertices.append(v)

        if smooth:
            accum = [[0.0, 0.0, 0.0] for _ in verts]
            for i0, i1, i2 in tris:
                p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                fn = self._cross(self._sub(p1, p0), self._sub(p2, p0))
                for idx in (i0, i1, i2):
                    accum[idx][0] += fn[0]
                    accum[idx][1] += fn[1]
                    accum[idx][2] += fn[2]
            base_n = len(self.normals)
            for n in accum:
                self.normals.append(self._normalize(n))
            for i0, i1, i2 in tris:
                self.faces.append((
                    mat_name,
                    [
                        (base_v + i0 + 1, base_n + i0 + 1),
                        (base_v + i1 + 1, base_n + i1 + 1),
                        (base_v + i2 + 1, base_n + i2 + 1),
                    ],
                ))
        else:
            for i0, i1, i2 in tris:
                p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                fn = self._normalize(self._cross(self._sub(p1, p0), self._sub(p2, p0)))
                n_idx = len(self.normals) + 1
                self.normals.append(fn)
                self.faces.append((
                    mat_name,
                    [
                        (base_v + i0 + 1, n_idx),
                        (base_v + i1 + 1, n_idx),
                        (base_v + i2 + 1, n_idx),
                    ],
                ))

    def add_ellipsoid(self, center, radii, mat_name, slices=14, stacks=10, rot_z=0.0, rot_y=0.0, smooth=True):
        cx, cy, cz = center
        rx, ry, rz = radii
        cz_r, sz_r = math.cos(rot_z), math.sin(rot_z)
        cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)

        verts = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks  # 0 (top) to pi (bottom)
            sp = math.sin(phi)
            cp = math.cos(phi)
            for j in range(slices):
                theta = 2.0 * math.pi * j / slices
                lx = rx * sp * math.cos(theta)
                ly = ry * cp
                lz = rz * sp * math.sin(theta)
                # Rotate Z then Y
                x1 = lx * cz_r - ly * sz_r
                y1 = lx * sz_r + ly * cz_r
                z1 = lz
                x2 = x1 * cy_r + z1 * sy_r
                y2 = y1
                z2 = -x1 * sy_r + z1 * cy_r
                verts.append((cx + x2, cy + y2, cz + z2))

        tris = []
        for i in range(stacks):
            for j in range(slices):
                jn = (j + 1) % slices
                a = i * slices + j
                b = i * slices + jn
                c = (i + 1) * slices + j
                d = (i + 1) * slices + jn
                if i > 0:
                    tris.append((a, b, d))
                if i < stacks - 1:
                    tris.append((a, d, c))

        self._add_part(verts, tris, mat_name, smooth=smooth)

    def add_loft_x(self, sections, mat_name, sides=12, cap_start=True, cap_end=True, smooth=True):
        """
        Lofts a sculpted organic tube along X.
        sections: list of (x, y_center, z_center, ry, rz)
        """
        verts = []
        for x, yc, zc, ry, rz in sections:
            for j in range(sides):
                a = 2.0 * math.pi * j / sides
                vy = yc + ry * math.sin(a)
                vz = zc + rz * math.cos(a)
                verts.append((x, vy, vz))

        tris = []
        n_sec = len(sections)
        for i in range(n_sec - 1):
            for j in range(sides):
                jn = (j + 1) % sides
                a = i * sides + j
                b = i * sides + jn
                c = (i + 1) * sides + j
                d = (i + 1) * sides + jn
                tris.append((a, c, d))
                tris.append((a, d, b))

        if cap_start:
            x0, yc0, zc0, _, _ = sections[0]
            c_idx = len(verts)
            verts.append((x0, yc0, zc0))
            for j in range(sides):
                jn = (j + 1) % sides
                tris.append((c_idx, j, jn))

        if cap_end:
            xe, yce, zce, _, _ = sections[-1]
            c_idx = len(verts)
            verts.append((xe, yce, zce))
            base = (n_sec - 1) * sides
            for j in range(sides):
                jn = (j + 1) % sides
                tris.append((c_idx, base + jn, base + j))

        self._add_part(verts, tris, mat_name, smooth=smooth)

    def add_loft_y(self, sections, mat_name, sides=12, cap_bottom=True, cap_top=True, smooth=True, twist=0.0):
        """
        Lofts a sculpted vertical shape along Y (legs, trunks, pine boughs, etc.).
        sections: list of (y, x_center, z_center, rx, rz)
        """
        verts = []
        for idx, (y, xc, zc, rx, rz) in enumerate(sections):
            ang_off = twist * idx
            for j in range(sides):
                a = 2.0 * math.pi * j / sides + ang_off
                vx = xc + rx * math.cos(a)
                vz = zc + rz * math.sin(a)
                verts.append((vx, y, vz))

        tris = []
        n_sec = len(sections)
        for i in range(n_sec - 1):
            for j in range(sides):
                jn = (j + 1) % sides
                a = i * sides + j
                b = i * sides + jn
                c = (i + 1) * sides + j
                d = (i + 1) * sides + jn
                tris.append((a, d, c))
                tris.append((a, b, d))

        if cap_bottom:
            y0, xc0, zc0, _, _ = sections[0]
            c_idx = len(verts)
            verts.append((xc0, y0, zc0))
            for j in range(sides):
                jn = (j + 1) % sides
                tris.append((c_idx, jn, j))

        if cap_top:
            ye, xce, zce, _, _ = sections[-1]
            c_idx = len(verts)
            verts.append((xce, ye, zce))
            base = (n_sec - 1) * sides
            for j in range(sides):
                jn = (j + 1) % sides
                tris.append((c_idx, base + j, base + jn))

        self._add_part(verts, tris, mat_name, smooth=smooth)

    def add_tube_path(self, points, radii, mat_name, sides=8, smooth=True):
        """Creates a smooth tube following an arbitrary 3D polyline (for antlers, branches, etc.)."""
        if len(points) < 2:
            return
        verts = []
        for idx, pt in enumerate(points):
            if idx == 0:
                tangent = self._sub(points[1], points[0])
            elif idx == len(points) - 1:
                tangent = self._sub(points[-1], points[-2])
            else:
                tangent = self._sub(points[idx + 1], points[idx - 1])
            tangent = self._normalize(tangent)
            up = (0.0, 1.0, 0.0) if abs(tangent[1]) < 0.9 else (1.0, 0.0, 0.0)
            side1 = self._normalize(self._cross(tangent, up))
            side2 = self._normalize(self._cross(tangent, side1))
            r = radii[idx]
            for j in range(sides):
                a = 2.0 * math.pi * j / sides
                ca, sa = math.cos(a) * r, math.sin(a) * r
                verts.append((
                    pt[0] + side1[0] * ca + side2[0] * sa,
                    pt[1] + side1[1] * ca + side2[1] * sa,
                    pt[2] + side1[2] * ca + side2[2] * sa,
                ))

        tris = []
        for i in range(len(points) - 1):
            for j in range(sides):
                jn = (j + 1) % sides
                a = i * sides + j
                b = i * sides + jn
                c = (i + 1) * sides + j
                d = (i + 1) * sides + jn
                tris.append((a, c, d))
                tris.append((a, d, b))

        # Cap tip
        tip_idx = len(verts)
        verts.append(points[-1])
        base = (len(points) - 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((tip_idx, base + jn, base + j))

        self._add_part(verts, tris, mat_name, smooth=smooth)

    def add_box(self, center, size, mat_name):
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        verts = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
        tris = [
            (0, 2, 1), (0, 3, 2),  # -Z
            (4, 5, 6), (4, 6, 7),  # +Z
            (0, 1, 5), (0, 5, 4),  # -Y
            (3, 7, 6), (3, 6, 2),  # +Y
            (0, 4, 7), (0, 7, 3),  # -X
            (1, 2, 6), (1, 6, 5),  # +X
        ]
        self._add_part(verts, tris, mat_name, smooth=False)

    def export(self, directory=MODELS_DIR):
        os.makedirs(directory, exist_ok=True)
        mtl_filename = f"{self.name}.mtl"
        obj_filename = f"{self.name}.obj"
        mtl_path = os.path.join(directory, mtl_filename)
        obj_path = os.path.join(directory, obj_filename)

        with open(mtl_path, "w", encoding="utf-8") as mf:
            mf.write(f"# Material library for {self.name}\n")
            for mat_name, props in self.materials.items():
                mf.write(f"\nnewmtl {mat_name}\n")
                mf.write(f"Ka {props['Ka'][0]:.4f} {props['Ka'][1]:.4f} {props['Ka'][2]:.4f}\n")
                mf.write(f"Kd {props['Kd'][0]:.4f} {props['Kd'][1]:.4f} {props['Kd'][2]:.4f}\n")
                mf.write(f"Ks {props['Ks'][0]:.4f} {props['Ks'][1]:.4f} {props['Ks'][2]:.4f}\n")
                mf.write(f"Ns {props['Ns']:.2f}\n")
                mf.write("d 1.0\n")
                mf.write("illum 2\n")

        with open(obj_path, "w", encoding="utf-8") as of:
            of.write(f"# Wavefront OBJ for {self.name}\n")
            of.write(f"mtllib {mtl_filename}\n")
            of.write(f"o {self.name}\n")
            for vx, vy, vz in self.vertices:
                of.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
            for nx, ny, nz in self.normals:
                of.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")

            current_mat = None
            for mat_name, face_verts in self.faces:
                if mat_name != current_mat:
                    of.write(f"usemtl {mat_name}\n")
                    current_mat = mat_name
                parts = [f"{vi}//{ni}" for vi, ni in face_verts]
                of.write(f"f {' '.join(parts)}\n")

        return obj_path, mtl_path


# ---------------------------------------------------------------------------
# 1. PREDATOR (Wolf / Wild Fox-Canid) — Facing +X, origin at torso center
# ---------------------------------------------------------------------------
def build_predator_meshes():
    # Body
    body = MeshBuilder("predator_body")
    body.add_material("fur_coat", (0.68, 0.24, 0.14), ks=(0.12, 0.10, 0.08), ns=18.0)
    body.add_material("fur_belly", (0.86, 0.78, 0.68), ks=(0.08, 0.08, 0.08), ns=12.0)
    body.add_material("fur_dark", (0.36, 0.13, 0.09), ks=(0.14, 0.12, 0.10), ns=22.0)

    # Muscular wolf torso: rump -> waist -> deep chest -> shoulder mane
    body.add_loft_x(
        [
            (-0.78, 0.02, 0.0, 0.10, 0.10),
            (-0.62, 0.06, 0.0, 0.27, 0.25),
            (-0.35, 0.04, 0.0, 0.28, 0.25),
            (-0.08, 0.02, 0.0, 0.24, 0.22),  # tucked waist
            (0.22, 0.04, 0.0, 0.31, 0.28),   # broad ribcage
            (0.52, 0.08, 0.0, 0.32, 0.29),   # muscular shoulders
            (0.74, 0.15, 0.0, 0.22, 0.20),   # neck base
        ],
        "fur_coat",
        sides=14,
    )
    # Pale chest & belly tuft
    body.add_ellipsoid((0.36, -0.10, 0.0), (0.32, 0.18, 0.21), "fur_belly", slices=12, stacks=8)
    body.add_ellipsoid((-0.05, -0.12, 0.0), (0.34, 0.12, 0.16), "fur_belly", slices=10, stacks=8)
    # Dark dorsal ridge / mane stripe along the spine
    body.add_loft_x(
        [
            (-0.55, 0.27, 0.0, 0.06, 0.10),
            (0.05, 0.28, 0.0, 0.07, 0.13),
            (0.45, 0.36, 0.0, 0.09, 0.16),
            (0.70, 0.31, 0.0, 0.07, 0.12),
        ],
        "fur_dark",
        sides=10,
    )
    body.export()

    # Head (pivoted at neck base (0, 0, 0), pointing +X)
    head = MeshBuilder("predator_head")
    head.add_material("fur_coat", (0.72, 0.26, 0.15), ks=(0.12, 0.10, 0.08), ns=18.0)
    head.add_material("fur_cheek", (0.88, 0.80, 0.70), ks=(0.08, 0.08, 0.08), ns=12.0)
    head.add_material("fur_dark", (0.28, 0.10, 0.07), ks=(0.14, 0.12, 0.10), ns=24.0)
    head.add_material("nose", (0.08, 0.07, 0.07), ks=(0.65, 0.65, 0.65), ns=64.0)
    head.add_material("eye", (0.98, 0.78, 0.12), ks=(0.90, 0.90, 0.80), ns=96.0)

    # Neck
    head.add_loft_x(
        [
            (-0.08, -0.02, 0.0, 0.19, 0.18),
            (0.14, 0.10, 0.0, 0.18, 0.17),
            (0.28, 0.16, 0.0, 0.19, 0.19),
        ],
        "fur_coat",
        sides=12,
    )
    # Cranium
    head.add_ellipsoid((0.36, 0.19, 0.0), (0.25, 0.21, 0.22), "fur_coat", slices=14, stacks=10)
    # Cheek fur flares
    head.add_ellipsoid((0.34, 0.12, 0.16), (0.14, 0.11, 0.10), "fur_cheek", slices=10, stacks=8)
    head.add_ellipsoid((0.34, 0.12, -0.16), (0.14, 0.11, 0.10), "fur_cheek", slices=10, stacks=8)
    # Snout / muzzle
    head.add_loft_x(
        [
            (0.46, 0.15, 0.0, 0.14, 0.14),
            (0.68, 0.12, 0.0, 0.10, 0.10),
            (0.84, 0.11, 0.0, 0.07, 0.07),
        ],
        "fur_coat",
        sides=12,
    )
    # Lower jaw
    head.add_loft_x(
        [
            (0.42, 0.06, 0.0, 0.07, 0.10),
            (0.66, 0.05, 0.0, 0.05, 0.07),
            (0.79, 0.06, 0.0, 0.035, 0.05),
        ],
        "fur_cheek",
        sides=10,
    )
    # Shiny black nose
    head.add_ellipsoid((0.86, 0.12, 0.0), (0.055, 0.048, 0.055), "nose", slices=10, stacks=8)
    # Amber eyes
    head.add_ellipsoid((0.52, 0.24, 0.13), (0.048, 0.045, 0.042), "eye", slices=10, stacks=8)
    head.add_ellipsoid((0.52, 0.24, -0.13), (0.048, 0.045, 0.042), "eye", slices=10, stacks=8)
    # Pointed ears (left & right)
    for sign in (-1.0, 1.0):
        head.add_loft_y(
            [
                (0.32, 0.28, sign * 0.13, 0.08, 0.065),
                (0.46, 0.26, sign * 0.15, 0.055, 0.045),
                (0.58, 0.25, sign * 0.16, 0.015, 0.015),
            ],
            "fur_dark",
            sides=8,
        )
    head.export()

    # Leg (pivoted at hip/shoulder (0, 0, 0), hanging down to y = -0.68)
    leg = MeshBuilder("predator_leg")
    leg.add_material("fur_leg", (0.58, 0.20, 0.12), ks=(0.10, 0.08, 0.08), ns=16.0)
    leg.add_material("paw", (0.18, 0.12, 0.10), ks=(0.15, 0.15, 0.15), ns=24.0)

    leg.add_loft_y(
        [
            (-0.60, 0.02, 0.0, 0.065, 0.060),
            (-0.42, -0.02, 0.0, 0.072, 0.068),
            (-0.22, 0.01, 0.0, 0.095, 0.085),
            (0.02, 0.0, 0.0, 0.115, 0.105),
        ],
        "fur_leg",
        sides=10,
    )
    leg.add_ellipsoid((0.05, -0.63, 0.0), (0.10, 0.055, 0.075), "paw", slices=10, stacks=8)
    leg.export()

    # Tail (pivoted at tail base (0, 0, 0), extending toward -X)
    tail = MeshBuilder("predator_tail")
    tail.add_material("fur_coat", (0.68, 0.24, 0.14), ks=(0.10, 0.08, 0.08), ns=16.0)
    tail.add_material("tail_tip", (0.90, 0.85, 0.78), ks=(0.08, 0.08, 0.08), ns=12.0)

    tail.add_loft_x(
        [
            (-0.56, -0.14, 0.0, 0.11, 0.11),
            (-0.34, -0.08, 0.0, 0.13, 0.13),
            (-0.14, -0.02, 0.0, 0.10, 0.10),
            (0.02, 0.0, 0.0, 0.07, 0.07),
        ],
        "fur_coat",
        sides=10,
    )
    tail.add_loft_x(
        [
            (-0.78, -0.10, 0.0, 0.025, 0.025),
            (-0.66, -0.13, 0.0, 0.085, 0.085),
            (-0.54, -0.14, 0.0, 0.105, 0.105),
        ],
        "tail_tip",
        sides=10,
    )
    tail.export()


# ---------------------------------------------------------------------------
# 2. PREY (Deer / Gazelle) — Facing +X, origin at torso center
# ---------------------------------------------------------------------------
def build_prey_meshes():
    # Body
    body = MeshBuilder("prey_body")
    body.add_material("fawn_coat", (0.76, 0.56, 0.32), ks=(0.14, 0.12, 0.10), ns=20.0)
    body.add_material("fawn_belly", (0.94, 0.90, 0.82), ks=(0.08, 0.08, 0.08), ns=12.0)
    body.add_material("fawn_spot", (0.95, 0.91, 0.82), ks=(0.10, 0.10, 0.10), ns=14.0)

    body.add_loft_x(
        [
            (-0.68, 0.03, 0.0, 0.09, 0.09),
            (-0.52, 0.06, 0.0, 0.25, 0.22),
            (-0.22, 0.04, 0.0, 0.26, 0.22),
            (0.12, 0.03, 0.0, 0.25, 0.21),
            (0.42, 0.07, 0.0, 0.26, 0.22),
            (0.60, 0.14, 0.0, 0.18, 0.16),
        ],
        "fawn_coat",
        sides=14,
    )
    # Cream underbelly & white rump patch
    body.add_ellipsoid((0.02, -0.11, 0.0), (0.44, 0.12, 0.15), "fawn_belly", slices=12, stacks=8)
    body.add_ellipsoid((-0.56, 0.03, 0.0), (0.14, 0.18, 0.17), "fawn_belly", slices=10, stacks=8)
    # Subtle fawn dorsal spots
    for sx, sy, sz in [(-0.28, 0.21, 0.12), (-0.28, 0.21, -0.12), (-0.06, 0.22, 0.13), (-0.06, 0.22, -0.13), (0.16, 0.21, 0.12), (0.16, 0.21, -0.12)]:
        body.add_ellipsoid((sx, sy, sz), (0.055, 0.032, 0.042), "fawn_spot", slices=8, stacks=6)
    body.export()

    # Head + graceful neck + small branched antlers (pivoted at neck base (0, 0, 0))
    head = MeshBuilder("prey_head")
    head.add_material("fawn_coat", (0.78, 0.58, 0.34), ks=(0.14, 0.12, 0.10), ns=20.0)
    head.add_material("fawn_belly", (0.94, 0.90, 0.82), ks=(0.08, 0.08, 0.08), ns=12.0)
    head.add_material("nose", (0.12, 0.10, 0.09), ks=(0.55, 0.55, 0.55), ns=48.0)
    head.add_material("eye", (0.08, 0.06, 0.05), ks=(0.95, 0.95, 0.95), ns=110.0)
    head.add_material("antler", (0.86, 0.80, 0.68), ks=(0.25, 0.24, 0.20), ns=32.0)

    # Graceful upright deer neck
    head.add_loft_y(
        [
            (-0.04, 0.00, 0.0, 0.15, 0.13),
            (0.16, 0.08, 0.0, 0.13, 0.11),
            (0.38, 0.16, 0.0, 0.12, 0.10),
            (0.54, 0.20, 0.0, 0.12, 0.11),
        ],
        "fawn_coat",
        sides=12,
    )
    # Pale throat
    head.add_ellipsoid((0.18, 0.22, 0.0), (0.09, 0.20, 0.08), "fawn_belly", slices=10, stacks=8)
    # Head cranium
    head.add_ellipsoid((0.28, 0.58, 0.0), (0.19, 0.16, 0.15), "fawn_coat", slices=12, stacks=10)
    # Delicate deer muzzle
    head.add_loft_x(
        [
            (0.38, 0.55, 0.0, 0.11, 0.10),
            (0.56, 0.51, 0.0, 0.075, 0.070),
            (0.67, 0.50, 0.0, 0.055, 0.055),
        ],
        "fawn_coat",
        sides=10,
    )
    # Nose & eyes
    head.add_ellipsoid((0.68, 0.50, 0.0), (0.042, 0.038, 0.045), "nose", slices=8, stacks=6)
    head.add_ellipsoid((0.39, 0.61, 0.11), (0.038, 0.038, 0.032), "eye", slices=8, stacks=6)
    head.add_ellipsoid((0.39, 0.61, -0.11), (0.038, 0.038, 0.032), "eye", slices=8, stacks=6)

    # Large leaf-shaped deer ears
    for sign in (-1.0, 1.0):
        head.add_ellipsoid(
            (0.18, 0.72, sign * 0.19),
            (0.05, 0.14, 0.065),
            "fawn_coat",
            slices=8,
            stacks=6,
            rot_z=0.35,
            rot_y=sign * 0.3,
        )

    # Branched antlers
    for sign in (-1.0, 1.0):
        # Main beam
        head.add_tube_path(
            [
                (0.24, 0.70, sign * 0.06),
                (0.20, 0.86, sign * 0.14),
                (0.24, 1.00, sign * 0.20),
                (0.32, 1.12, sign * 0.18),
            ],
            [0.024, 0.020, 0.015, 0.007],
            "antler",
            sides=6,
        )
        # Forward tine
        head.add_tube_path(
            [
                (0.20, 0.86, sign * 0.14),
                (0.30, 0.94, sign * 0.18),
                (0.38, 1.02, sign * 0.16),
            ],
            [0.016, 0.012, 0.006],
            "antler",
            sides=6,
        )
    head.export()

    # Slender deer leg (pivoted at (0,0,0), hanging to y = -0.68)
    leg = MeshBuilder("prey_leg")
    leg.add_material("fawn_leg", (0.70, 0.50, 0.28), ks=(0.12, 0.10, 0.08), ns=16.0)
    leg.add_material("hoof", (0.14, 0.12, 0.11), ks=(0.35, 0.35, 0.35), ns=48.0)

    leg.add_loft_y(
        [
            (-0.62, 0.01, 0.0, 0.042, 0.042),
            (-0.38, -0.02, 0.0, 0.048, 0.048),
            (-0.18, 0.01, 0.0, 0.068, 0.065),
            (0.02, 0.0, 0.0, 0.088, 0.082),
        ],
        "fawn_leg",
        sides=10,
    )
    leg.add_loft_y(
        [
            (-0.68, 0.02, 0.0, 0.048, 0.046),
            (-0.61, 0.01, 0.0, 0.042, 0.042),
        ],
        "hoof",
        sides=8,
    )
    leg.export()

    # Short fluffy white-tipped deer tail
    tail = MeshBuilder("prey_tail")
    tail.add_material("fawn_coat", (0.76, 0.56, 0.32), ks=(0.10, 0.08, 0.08), ns=14.0)
    tail.add_material("fawn_belly", (0.96, 0.95, 0.92), ks=(0.08, 0.08, 0.08), ns=12.0)

    tail.add_ellipsoid((-0.11, 0.05, 0.0), (0.14, 0.09, 0.08), "fawn_belly", slices=10, stacks=8, rot_z=0.35)
    tail.add_ellipsoid((-0.09, 0.09, 0.0), (0.10, 0.05, 0.06), "fawn_coat", slices=8, stacks=6, rot_z=0.35)
    tail.export()


# ---------------------------------------------------------------------------
# 3. ENVIRONMENT MESHES (Pine Tree, Oak Tree, Mossy Rock, Berry Bush, Grass, Fence)
# ---------------------------------------------------------------------------
def build_environment_meshes():
    # Pine Tree (unit radius ~ 1.0, height ~ 4.4)
    pine = MeshBuilder("pine_tree")
    pine.add_material("bark", (0.36, 0.23, 0.13), ks=(0.08, 0.06, 0.04), ns=10.0)
    pine.add_material("needles_dark", (0.09, 0.32, 0.13), ks=(0.08, 0.12, 0.08), ns=14.0)
    pine.add_material("needles_mid", (0.13, 0.42, 0.17), ks=(0.10, 0.14, 0.08), ns=16.0)
    pine.add_material("needles_tip", (0.18, 0.50, 0.21), ks=(0.12, 0.16, 0.10), ns=18.0)

    # Flared trunk
    pine.add_loft_y(
        [
            (0.0, 0.0, 0.0, 0.30, 0.28),
            (0.35, 0.01, -0.01, 0.21, 0.20),
            (1.30, -0.02, 0.01, 0.16, 0.16),
            (2.80, 0.0, 0.0, 0.09, 0.09),
        ],
        "bark",
        sides=10,
    )
    # 4 tiered drooping pine bough cones
    tiers = [
        (1.05, 2.25, 1.18, "needles_dark"),
        (1.85, 3.05, 0.96, "needles_mid"),
        (2.60, 3.75, 0.72, "needles_mid"),
        (3.30, 4.45, 0.46, "needles_tip"),
    ]
    for idx, (y_bot, y_top, rad, mat) in enumerate(tiers):
        pine.add_loft_y(
            [
                (y_bot - 0.10, 0.0, 0.0, rad * 0.85, rad * 0.85),
                (y_bot + 0.08, 0.0, 0.0, rad, rad),
                ((y_bot + y_top) * 0.5, 0.0, 0.0, rad * 0.55, rad * 0.55),
                (y_top, 0.0, 0.0, 0.02, 0.02),
            ],
            mat,
            sides=11,
            twist=0.18 + idx * 0.07,
            smooth=False,
        )
    pine.export()

    # Oak / Deciduous Tree
    oak = MeshBuilder("oak_tree")
    oak.add_material("bark", (0.40, 0.27, 0.16), ks=(0.08, 0.06, 0.05), ns=10.0)
    oak.add_material("leaf_deep", (0.15, 0.42, 0.14), ks=(0.10, 0.14, 0.08), ns=14.0)
    oak.add_material("leaf_bright", (0.24, 0.56, 0.19), ks=(0.12, 0.16, 0.10), ns=16.0)
    oak.add_material("leaf_sun", (0.34, 0.62, 0.20), ks=(0.12, 0.16, 0.10), ns=16.0)

    # Trunk with slight organic curve
    oak.add_loft_y(
        [
            (0.0, 0.0, 0.0, 0.34, 0.32),
            (0.45, 0.02, -0.02, 0.22, 0.21),
            (1.35, -0.03, 0.02, 0.18, 0.17),
            (2.05, 0.0, 0.0, 0.14, 0.14),
        ],
        "bark",
        sides=10,
    )
    # 3 visible boughs
    oak.add_tube_path([(0.0, 1.75, 0.0), (0.42, 2.25, 0.22)], [0.10, 0.06], "bark", sides=7)
    oak.add_tube_path([(0.0, 1.80, 0.0), (-0.40, 2.30, -0.18)], [0.10, 0.06], "bark", sides=7)
    oak.add_tube_path([(0.0, 1.85, 0.0), (0.05, 2.35, -0.38)], [0.09, 0.05], "bark", sides=7)

    # Multi-lobed foliage crown
    canopy_clusters = [
        ((0.0, 2.75, 0.0), (0.92, 0.72, 0.88), "leaf_deep"),
        ((0.58, 2.48, 0.34), (0.62, 0.52, 0.60), "leaf_bright"),
        ((-0.56, 2.52, -0.26), (0.64, 0.54, 0.58), "leaf_deep"),
        ((0.12, 2.55, -0.58), (0.58, 0.50, 0.56), "leaf_bright"),
        ((-0.26, 2.48, 0.52), (0.56, 0.48, 0.54), "leaf_bright"),
        ((0.10, 3.22, 0.08), (0.66, 0.48, 0.64), "leaf_sun"),
    ]
    for pos, rad, mat in canopy_clusters:
        oak.add_ellipsoid(pos, rad, mat, slices=10, stacks=7, smooth=False)
    oak.export()

    # Mossy Boulder Rock (organic faceted displacement)
    rock = MeshBuilder("rock")
    rock.add_material("stone_base", (0.44, 0.44, 0.46), ks=(0.14, 0.14, 0.15), ns=16.0)
    rock.add_material("stone_warm", (0.52, 0.49, 0.45), ks=(0.12, 0.12, 0.12), ns=14.0)
    rock.add_material("moss", (0.24, 0.44, 0.20), ks=(0.06, 0.08, 0.06), ns=10.0)

    rng = random.Random(42)
    # Build displaced sphere for main boulder
    slices, stacks = 12, 8
    verts = []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        sp = math.sin(phi)
        cp = math.cos(phi)
        for j in range(slices):
            theta = 2.0 * math.pi * j / slices
            # Deterministic craggy noise based on spherical direction
            nx = sp * math.cos(theta)
            ny = cp
            nz = sp * math.sin(theta)
            noise = (
                1.0
                + 0.16 * math.sin(nx * 3.7 + nz * 2.9)
                + 0.10 * math.cos(ny * 4.5 - nx * 3.1)
                + 0.06 * rng.uniform(-1.0, 1.0)
            )
            rx = nx * 0.98 * noise
            ry = max(0.0, (ny * 0.66 + 0.42) * noise)
            rz = nz * 0.90 * noise
            verts.append((rx, ry, rz))

    tris_stone = []
    tris_warm = []
    tris_moss = []
    for i in range(stacks):
        for j in range(slices):
            jn = (j + 1) % slices
            a = i * slices + j
            b = i * slices + jn
            c = (i + 1) * slices + j
            d = (i + 1) * slices + jn
            tri_list = []
            if i > 0:
                tri_list.append((a, b, d))
            if i < stacks - 1:
                tri_list.append((a, d, c))
            for t in tri_list:
                avg_y = (verts[t[0]][1] + verts[t[1]][1] + verts[t[2]][1]) / 3.0
                avg_x = (verts[t[0]][0] + verts[t[1]][0] + verts[t[2]][0]) / 3.0
                if avg_y > 0.78 and avg_x > -0.25:
                    tris_moss.append(t)
                elif (i + j) % 3 == 0:
                    tris_warm.append(t)
                else:
                    tris_stone.append(t)

    rock._add_part(verts, tris_stone, "stone_base", smooth=False)
    rock._add_part(verts, tris_warm, "stone_warm", smooth=False)
    rock._add_part(verts, tris_moss, "moss", smooth=False)
    # Companion smaller pebble alongside boulder
    rock.add_ellipsoid((0.68, 0.22, 0.36), (0.34, 0.24, 0.28), "stone_warm", slices=8, stacks=6, smooth=False)
    rock.export()

    # Berry / Plant Food Bush (unit radius ~ 0.55)
    bush = MeshBuilder("bush_food")
    bush.add_material("bush_leaf", (0.14, 0.48, 0.18), ks=(0.12, 0.16, 0.10), ns=16.0)
    bush.add_material("bush_leaf_light", (0.24, 0.62, 0.22), ks=(0.14, 0.18, 0.12), ns=18.0)
    bush.add_material("berry_gold", (0.98, 0.74, 0.12), ks=(0.75, 0.68, 0.35), ns=64.0)
    bush.add_material("berry_red", (0.95, 0.26, 0.18), ks=(0.75, 0.45, 0.35), ns=64.0)

    # Leafy shrub clusters
    bush.add_ellipsoid((0.0, 0.32, 0.0), (0.46, 0.34, 0.44), "bush_leaf", slices=10, stacks=7, smooth=False)
    bush.add_ellipsoid((0.26, 0.26, 0.18), (0.30, 0.24, 0.28), "bush_leaf_light", slices=8, stacks=6, smooth=False)
    bush.add_ellipsoid((-0.24, 0.28, -0.16), (0.30, 0.25, 0.28), "bush_leaf_light", slices=8, stacks=6, smooth=False)
    bush.add_ellipsoid((-0.14, 0.26, 0.26), (0.26, 0.22, 0.26), "bush_leaf", slices=8, stacks=6, smooth=False)

    # Bright ripe berries on top and sides
    berry_spots = [
        ((0.02, 0.64, 0.05), "berry_gold"),
        ((0.28, 0.48, 0.24), "berry_red"),
        ((-0.26, 0.50, 0.14), "berry_gold"),
        ((0.18, 0.52, -0.24), "berry_red"),
        ((-0.18, 0.46, -0.26), "berry_gold"),
        ((0.40, 0.32, -0.02), "berry_gold"),
        ((-0.36, 0.34, 0.22), "berry_red"),
    ]
    for pos, mat in berry_spots:
        bush.add_ellipsoid(pos, (0.11, 0.10, 0.11), mat, slices=8, stacks=6)
    bush.export()

    # Grass Tuft (decorative swaying meadow blades)
    grass = MeshBuilder("grass_tuft")
    grass.add_material("grass_blade", (0.22, 0.54, 0.20), ks=(0.08, 0.12, 0.06), ns=12.0)
    grass.add_material("grass_tip", (0.38, 0.66, 0.24), ks=(0.10, 0.14, 0.08), ns=14.0)

    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        ca, sa = math.cos(ang), math.sin(ang)
        h = 0.42 + (k % 3) * 0.11
        lean = 0.16 + (k % 2) * 0.07
        mat = "grass_tip" if k % 2 == 0 else "grass_blade"
        grass.add_tube_path(
            [
                (ca * 0.05, 0.0, sa * 0.05),
                (ca * (0.08 + lean * 0.45), h * 0.55, sa * (0.08 + lean * 0.45)),
                (ca * (0.08 + lean), h, sa * (0.08 + lean)),
            ],
            [0.045, 0.030, 0.006],
            mat,
            sides=4,
            smooth=False,
        )
    grass.export()

    # Wooden Fence Post (for realistic perimeter boundary)
    fence = MeshBuilder("fence_post")
    fence.add_material("wood", (0.46, 0.30, 0.17), ks=(0.08, 0.06, 0.04), ns=10.0)
    fence.add_material("wood_cap", (0.56, 0.38, 0.22), ks=(0.10, 0.08, 0.06), ns=14.0)

    fence.add_loft_y(
        [
            (0.0, 0.0, 0.0, 0.15, 0.15),
            (1.15, 0.0, 0.0, 0.13, 0.13),
        ],
        "wood",
        sides=8,
        smooth=False,
    )
    fence.add_loft_y(
        [
            (1.15, 0.0, 0.0, 0.15, 0.15),
            (1.32, 0.0, 0.0, 0.02, 0.02),
        ],
        "wood_cap",
        sides=8,
        smooth=False,
    )
    fence.export()


def ensure_all_meshes():
    """Generates all .obj/.mtl files if not already present."""
    required = [
        "predator_body.obj",
        "predator_head.obj",
        "predator_leg.obj",
        "predator_tail.obj",
        "prey_body.obj",
        "prey_head.obj",
        "prey_leg.obj",
        "prey_tail.obj",
        "pine_tree.obj",
        "oak_tree.obj",
        "rock.obj",
        "bush_food.obj",
        "grass_tuft.obj",
        "fence_post.obj",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        build_predator_meshes()
        build_prey_meshes()
        build_environment_meshes()


if __name__ == "__main__":
    build_predator_meshes()
    build_prey_meshes()
    build_environment_meshes()
    print(f"Generated Wavefront .obj and .mtl meshes in: {MODELS_DIR}")
