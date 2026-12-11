# renderer.py — Pure-Python procedural mesh renderer strictly using 3D_OpenGL_Intro.py GL calls
# Uses software Lambertian + specular lighting, backface culling, and Painter's depth sorting
# so realistic 3D scenes render accurately using only glBegin(GL_TRIANGLES/GL_QUADS), glColor3f, glVertex3f.
import math
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

import config
import mesh_geometry

_meshes = None


def init_renderer():
    """Builds all procedural 3D triangle meshes in memory."""
    global _meshes
    if _meshes is None:
        _meshes = mesh_geometry.get_mesh_library()


# ---------------------------------------------------------------------------
# Pure-Python 3D Math Helpers (Rotation matrices & camera basis)
# ---------------------------------------------------------------------------
def _rot_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def compute_camera_basis(cam_pos, target):
    """Computes orthonormal (forward, right, up) vectors matching gluLookAt(..., up=(0,1,0))."""
    fx = target[0] - cam_pos[0]
    fy = target[1] - cam_pos[1]
    fz = target[2] - cam_pos[2]
    fl = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fwd = (fx / fl, fy / fl, fz / fl)

    # right = normalize(fwd x world_up(0,1,0)) = (-fz, 0, fx)
    rx, ry, rz = -fwd[2], 0.0, fwd[0]
    rl = math.sqrt(rx * rx + rz * rz) or 1.0
    right = (rx / rl, 0.0, rz / rl)

    # up = right x fwd
    ux = right[1] * fwd[2] - right[2] * fwd[1]
    uy = right[2] * fwd[0] - right[0] * fwd[2]
    uz = right[0] * fwd[1] - right[1] * fwd[0]
    return fwd, right, (ux, uy, uz)


# ---------------------------------------------------------------------------
# Software Directional Sun + Sky Hemisphere Lighting
# ---------------------------------------------------------------------------
def compute_lighting(world):
    """Computes sun direction, diffuse/ambient colors, and sky gradient from time_of_day."""
    angle = world.time_of_day * 2.0 * math.pi
    sun_h = math.sin(angle)
    sx = math.cos(angle) * 0.72
    sy = max(0.28, sun_h * 0.92 + 0.15)
    sz = 0.42
    sl = math.sqrt(sx * sx + sy * sy + sz * sz)
    sun_dir = np.array([sx / sl, sy / sl, sz / sl], dtype=np.float32)

    day = max(0.0, min(1.0, (sun_h + 0.15) / 0.85))
    sunset = max(0.0, 1.0 - abs(sun_h - 0.12) * 3.2)

    sun_rgb = np.array([
        min(1.05, 0.42 + 0.62 * day + 0.16 * sunset),
        min(1.00, 0.44 + 0.54 * day - 0.12 * sunset),
        max(0.22, min(1.00, 0.56 + 0.34 * day - 0.28 * sunset)),
    ], dtype=np.float32)

    amb_rgb = np.array([
        0.24 + 0.20 * day + 0.06 * sunset,
        0.27 + 0.22 * day,
        0.34 + 0.22 * day - 0.05 * sunset,
    ], dtype=np.float32)

    sky_top = (
        max(0.04, min(0.92, 0.05 + 0.28 * day + 0.24 * sunset)),
        max(0.06, min(0.92, 0.08 + 0.50 * day + 0.08 * sunset)),
        max(0.14, min(0.98, 0.20 + 0.72 * day - 0.12 * sunset)),
    )
    sky_horizon = (
        max(0.08, min(0.98, 0.12 + 0.52 * day + 0.34 * sunset)),
        max(0.10, min(0.98, 0.14 + 0.66 * day + 0.16 * sunset)),
        max(0.16, min(0.98, 0.22 + 0.72 * day - 0.10 * sunset)),
    )

    return {
        "sun_dir": sun_dir,
        "sun_rgb": sun_rgb,
        "amb_rgb": amb_rgb,
        "sky_top": sky_top,
        "sky_horizon": sky_horizon,
        "day": day,
    }


def meadow_color(x, z, pond, lighting):
    """Computes organic meadow grass RGB with sandy pond shore and sun tinting."""
    n1 = math.sin(x * 0.17 + z * 0.13) * 0.5 + 0.5
    n2 = math.cos(x * 0.31 - z * 0.27) * 0.5 + 0.5
    blend = 0.6 * n1 + 0.4 * n2

    r = 0.20 + 0.11 * blend
    g = 0.44 + 0.15 * blend
    b = 0.16 + 0.06 * (1.0 - blend)

    if pond is not None:
        nx = (x - pond.x) / max(0.1, pond.rx)
        nz = (z - pond.z) / max(0.1, pond.rz)
        d = math.sqrt(nx * nx + nz * nz)
        if d < 1.38:
            t = max(0.0, min(1.0, (1.38 - d) / 0.45))
            r = r * (1.0 - t) + 0.52 * t
            g = g * (1.0 - t) + 0.46 * t
            b = b * (1.0 - t) + 0.30 * t

    edge = max(abs(x), abs(z)) / config.WORLD_HALF_SIZE
    if edge > 0.85:
        t = min(1.0, (edge - 0.85) / 0.15)
        r *= (1.0 - 0.16 * t)
        g *= (1.0 - 0.12 * t)
        b *= (1.0 - 0.08 * t)

    # Apply sun + ambient tint on upward normal (0, 1, 0)
    sy = float(lighting["sun_dir"][1])
    sr, sg, sb = lighting["sun_rgb"]
    ar, ag, ab = lighting["amb_rgb"]
    return (
        min(1.0, r * (ar + sr * sy * 0.78)),
        min(1.0, g * (ag + sg * sy * 0.78)),
        min(1.0, b * (ab + sb * sy * 0.78)),
    )


# ---------------------------------------------------------------------------
# Fast NumPy Triangle Shading, Backface Culling & Painter's Depth Sort
# ---------------------------------------------------------------------------
def _emit_shaded_triangles(world_tris, world_normals, base_colors, shininess, cam_pos_np, lighting, cull_back=True):
    """
    Backface-culls triangles facing away from cam_pos, computes Lambert + sky-fill + specular RGB,
    sorts remaining triangles back-to-front (Painter's Algorithm), and emits GL_TRIANGLES.
    """
    centroids = world_tris.mean(axis=1)  # (M, 3)
    view_vec = cam_pos_np - centroids    # (M, 3)

    if cull_back:
        facing = np.einsum("ij,ij->i", world_normals, view_vec)
        mask = facing > -0.02
        if not np.any(mask):
            return
        world_tris = world_tris[mask]
        world_normals = world_normals[mask]
        base_colors = base_colors[mask]
        shininess = shininess[mask]
        view_vec = view_vec[mask]

    dist_sq = np.einsum("ij,ij->i", view_vec, view_vec)
    order = np.argsort(-dist_sq)  # farthest first

    world_tris = world_tris[order]
    world_normals = world_normals[order]
    base_colors = base_colors[order]
    shininess = shininess[order]
    view_vec = view_vec[order]

    # Normalize view vector for specular highlight
    v_len = np.sqrt(np.maximum(1e-6, dist_sq[order]))[:, None]
    v_dir = view_vec / v_len

    # Directional sun Lambertian diffuse + cool opposite fill + sky hemisphere boost
    sun_dir = lighting["sun_dir"]
    ndotl = np.clip(world_normals @ sun_dir, 0.0, 1.0)
    fill_l = np.clip(world_normals[:, 1] * 0.45 + 0.55, 0.15, 1.0)

    lit = base_colors * (lighting["amb_rgb"] * fill_l[:, None] + lighting["sun_rgb"] * (ndotl[:, None] * 0.85))

    # Subtle specular gleam on eyes, noses, berries, hooves
    half_v = v_dir + sun_dir
    half_len = np.sqrt(np.maximum(1e-6, np.einsum("ij,ij->i", half_v, half_v)))[:, None]
    ndoth = np.clip(np.einsum("ij,ij->i", world_normals, half_v / half_len), 0.0, 1.0)
    spec = (ndoth ** 14) * shininess * 0.55
    lit = np.clip(lit + spec[:, None] * lighting["sun_rgb"], 0.0, 1.0)

    tri_list = world_tris.tolist()
    col_list = lit.tolist()
    _col = glColor3f
    _v3 = glVertex3f

    glBegin(GL_TRIANGLES)
    for c, tri in zip(col_list, tri_list):
        _col(c[0], c[1], c[2])
        v0, v1, v2 = tri
        _v3(v0[0], v0[1], v0[2])
        _v3(v1[0], v1[1], v1[2])
        _v3(v2[0], v2[1], v2[2])
    glEnd()


def _transform_mesh(mesh, rot_mat, scale_vec, trans_vec):
    """Transforms local MeshData triangles and normals into world space."""
    scaled = mesh.tris * scale_vec
    world_tris = scaled @ rot_mat.T + trans_vec
    world_normals = mesh.normals @ rot_mat.T
    return world_tris, world_normals, mesh.colors, mesh.shininess


# ---------------------------------------------------------------------------
# 1. Sky Gradient Backdrop (replaces glClearColor with a richer horizon gradient)
# ---------------------------------------------------------------------------
def draw_sky_backdrop(lighting, win_w, win_h):
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, win_w, 0, win_h)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    top = lighting["sky_top"]
    hor = lighting["sky_horizon"]
    glBegin(GL_QUADS)
    glColor3f(*hor)
    glVertex3f(0.0, 0.0, 0.0)
    glVertex3f(win_w, 0.0, 0.0)
    glColor3f(*top)
    glVertex3f(win_w, win_h, 0.0)
    glVertex3f(0.0, win_h, 0.0)
    glEnd()

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


# ---------------------------------------------------------------------------
# 2. Ground Meadow, Outer Hills, Animated Pond & Contact Shadows
# ---------------------------------------------------------------------------
def draw_ground_and_pond(world, lighting):
    s = config.WORLD_HALF_SIZE

    # Outer rolling hillside skirt (drawn first so meadow sits cleanly inside)
    outer_s = s + 26.0
    segs = 32
    day = lighting["day"]
    hor = lighting["sky_horizon"]
    glBegin(GL_QUADS)
    for r_idx in range(3):
        t0 = r_idx / 3.0
        t1 = (r_idx + 1) / 3.0
        rad0 = s * 0.995 + (outer_s - s) * t0
        rad1 = s * 0.995 + (outer_s - s) * t1
        # Aerial perspective mist blend toward sky horizon (replaces GL_FOG)
        fog0 = t0 * 0.45
        fog1 = t1 * 0.65
        c0 = (
            (0.16 + 0.08 * day) * (1.0 - fog0) + hor[0] * fog0,
            (0.32 + 0.14 * day) * (1.0 - fog0) + hor[1] * fog0,
            (0.14 + 0.06 * day) * (1.0 - fog0) + hor[2] * fog0,
        )
        c1 = (
            (0.14 + 0.07 * day) * (1.0 - fog1) + hor[0] * fog1,
            (0.28 + 0.12 * day) * (1.0 - fog1) + hor[1] * fog1,
            (0.13 + 0.06 * day) * (1.0 - fog1) + hor[2] * fog1,
        )
        for j in range(segs):
            a0 = 2.0 * math.pi * j / segs
            a1 = 2.0 * math.pi * (j + 1) / segs
            ca0, sa0 = math.cos(a0), math.sin(a0)
            ca1, sa1 = math.cos(a1), math.sin(a1)
            sq0 = 1.0 / max(abs(ca0), abs(sa0), 0.7071)
            sq1 = 1.0 / max(abs(ca1), abs(sa1), 0.7071)

            f0a = sq0 * (1.0 - t0) + t0 * 1.25
            f1a = sq0 * (1.0 - t1) + t1 * 1.25
            f0b = sq1 * (1.0 - t0) + t0 * 1.25
            f1b = sq1 * (1.0 - t1) + t1 * 1.25

            h0a = (t0 ** 1.6) * (2.4 + 1.5 * math.sin(a0 * 5.0)) - 0.04
            h1a = (t1 ** 1.6) * (2.4 + 1.5 * math.sin(a0 * 5.0)) - 0.04
            h0b = (t0 ** 1.6) * (2.4 + 1.5 * math.sin(a1 * 5.0)) - 0.04
            h1b = (t1 ** 1.6) * (2.4 + 1.5 * math.sin(a1 * 5.0)) - 0.04

            glColor3f(*c0)
            glVertex3f(ca0 * rad0 * f0a, h0a, sa0 * rad0 * f0a)
            glVertex3f(ca1 * rad0 * f0b, h0b, sa1 * rad0 * f0b)
            glColor3f(*c1)
            glVertex3f(ca1 * rad1 * f1b, h1b, sa1 * rad1 * f1b)
            glVertex3f(ca0 * rad1 * f1a, h1a, sa0 * rad1 * f1a)
    glEnd()

    # Playable meadow floor (12x12 smooth vertex-colored quads)
    grid = 12
    step = (2.0 * s) / grid
    _col = glColor3f
    _v3 = glVertex3f
    # Precompute (grid+1)x(grid+1) vertex colors once per frame instead of 4x per quad
    mc = [
        [meadow_color(-s + ix * step, -s + iz * step, world.pond, lighting) for iz in range(grid + 1)]
        for ix in range(grid + 1)
    ]
    glBegin(GL_QUADS)
    for ix in range(grid):
        x0 = -s + ix * step
        x1 = x0 + step
        row0 = mc[ix]
        row1 = mc[ix + 1]
        for iz in range(grid):
            z0 = -s + iz * step
            z1 = z0 + step
            c00 = row0[iz]
            c10 = row1[iz]
            c11 = row1[iz + 1]
            c01 = row0[iz + 1]
            _col(c00[0], c00[1], c00[2])
            _v3(x0, 0.0, z0)
            _col(c10[0], c10[1], c10[2])
            _v3(x1, 0.0, z0)
            _col(c11[0], c11[1], c11[2])
            _v3(x1, 0.0, z1)
            _col(c01[0], c01[1], c01[2])
            _v3(x0, 0.0, z1)
    glEnd()

    # Animated water pond + expanding ripple rings
    if world.pond is not None:
        p = world.pond
        segs = 24
        shimmer = 0.04 * math.sin(world.elapsed_time * 2.4)
        df = 0.45 + 0.55 * day
        center_col = ((0.12 + shimmer) * df, (0.48 + shimmer) * df, (0.64 + shimmer) * df)
        edge_col = (0.24 * df, 0.58 * df, 0.68 * df)

        glBegin(GL_TRIANGLES)
        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * (i + 1) / segs
            w0 = 1.0 + 0.03 * math.sin(a0 * 5.0 + world.elapsed_time * 1.8)
            w1 = 1.0 + 0.03 * math.sin(a1 * 5.0 + world.elapsed_time * 1.8)
            glColor3f(*center_col)
            glVertex3f(p.x, 0.02, p.z)
            glColor3f(*edge_col)
            glVertex3f(p.x + math.cos(a0) * p.rx * w0, 0.02, p.z + math.sin(a0) * p.rz * w0)
            glVertex3f(p.x + math.cos(a1) * p.rx * w1, 0.02, p.z + math.sin(a1) * p.rz * w1)
        glEnd()

        # Expanding ripple rings drawn as thin quads (no GL_LINE_LOOP needed)
        glBegin(GL_QUADS)
        for k in range(2):
            phase = (world.elapsed_time * 0.35 + k * 0.5) % 1.0
            fade = (1.0 - phase) * 0.45
            rc = (
                center_col[0] * (1.0 - fade) + 0.85 * fade,
                center_col[1] * (1.0 - fade) + 0.96 * fade,
                center_col[2] * (1.0 - fade) + 1.00 * fade,
            )
            glColor3f(*rc)
            r_in = max(0.05, 0.78 * phase - 0.03)
            r_out = 0.78 * phase
            for i in range(20):
                a0 = 2.0 * math.pi * i / 20
                a1 = 2.0 * math.pi * (i + 1) / 20
                c0, s0 = math.cos(a0), math.sin(a0)
                c1, s1 = math.cos(a1), math.sin(a1)
                glVertex3f(p.x + c0 * p.rx * r_in, 0.03, p.z + s0 * p.rz * r_in)
                glVertex3f(p.x + c0 * p.rx * r_out, 0.03, p.z + s0 * p.rz * r_out)
                glVertex3f(p.x + c1 * p.rx * r_out, 0.03, p.z + s1 * p.rz * r_out)
                glVertex3f(p.x + c1 * p.rx * r_in, 0.03, p.z + s1 * p.rz * r_in)
        glEnd()


def _draw_shadow_ellipse(cx, cz, rx, rz, angle, world, lighting):
    """Draws a soft ground contact shadow by blending dark shadow into the local meadow color."""
    base = meadow_color(cx, cz, world.pond, lighting)
    inner_c = (base[0] * 0.46, base[1] * 0.48, base[2] * 0.46)
    outer_c = (base[0] * 0.90, base[1] * 0.90, base[2] * 0.90)
    ca, sa = math.cos(angle), math.sin(angle)
    segs = 10
    glBegin(GL_TRIANGLES)
    for i in range(segs):
        t0 = 2.0 * math.pi * i / segs
        t1 = 2.0 * math.pi * (i + 1) / segs
        lx0, lz0 = math.cos(t0) * rx, math.sin(t0) * rz
        lx1, lz1 = math.cos(t1) * rx, math.sin(t1) * rz
        wx0, wz0 = cx + lx0 * ca - lz0 * sa, cz + lx0 * sa + lz0 * ca
        wx1, wz1 = cx + lx1 * ca - lz1 * sa, cz + lx1 * sa + lz1 * ca
        glColor3f(*inner_c)
        glVertex3f(cx, 0.025, cz)
        glColor3f(*outer_c)
        glVertex3f(wx0, 0.025, wz0)
        glVertex3f(wx1, 0.025, wz1)
    glEnd()


def draw_all_shadows(world, lighting):
    for obs in world.obstacles:
        r = obs.radius * (1.30 if obs.type == "tree" else 1.12)
        _draw_shadow_ellipse(obs.x + 0.25, obs.z + 0.15, r, r * 0.90, 0.0, world, lighting)
    for food in world.foods:
        r = food.radius * 1.45 * food.spawn_anim
        _draw_shadow_ellipse(food.x + 0.08, food.z + 0.05, r, r, 0.0, world, lighting)
    for agent in world.all_agents():
        s = agent.radius * 1.32 * agent.spawn_anim
        _draw_shadow_ellipse(agent.x, agent.z, s * 1.20, s * 0.70, agent.angle, world, lighting)


# ---------------------------------------------------------------------------
# 3. Articulated Quadruped Assembly & Rendering
# ---------------------------------------------------------------------------
def _draw_quadruped(agent, world, cam_pos_np, cam_right, cam_up, lighting):
    """Transforms all 7 articulated body-part meshes into world space, shades, sorts, and renders."""
    is_pred = (agent.species == "predator")
    body_m = _meshes["predator_body" if is_pred else "prey_body"]
    head_m = _meshes["predator_head" if is_pred else "prey_head"]
    leg_m = _meshes["predator_leg" if is_pred else "prey_leg"]
    tail_m = _meshes["predator_tail" if is_pred else "prey_tail"]

    scale = (agent.radius * 1.22 if is_pred else agent.radius * 1.32) * agent.spawn_anim
    phase = agent.anim_phase

    if agent.sprinting:
        fl_swing = math.radians(math.sin(phase) * 44.0)
        fr_swing = math.radians(math.sin(phase + 0.35) * 44.0)
        bl_swing = math.radians(-math.sin(phase) * 44.0)
        br_swing = math.radians(-math.sin(phase + 0.35) * 44.0)
        bob = abs(math.sin(phase)) * 0.16 * scale
        torso_pitch = math.radians(math.cos(phase) * 9.5)
    else:
        fl_swing = math.radians(math.sin(phase) * 30.0)
        br_swing = math.radians(math.sin(phase) * 30.0)
        fr_swing = math.radians(-math.sin(phase) * 30.0)
        bl_swing = math.radians(-math.sin(phase) * 30.0)
        bob = abs(math.sin(phase)) * 0.07 * scale
        torso_pitch = math.radians(math.sin(phase * 2.0) * 2.5)

    lunge_x = 0.0
    if agent.attack_anim_timer > 0.0:
        lunge = math.sin(agent.attack_anim_timer * math.pi)
        lunge_x = lunge * 0.42 * scale
        torso_pitch -= math.radians(lunge * 16.0)
        fl_swing += math.radians(lunge * 35.0)
        fr_swing += math.radians(lunge * 35.0)

    stand_h = 0.72 * scale
    root_rot = _rot_y(-agent.angle) @ _rot_x(math.radians(agent.turn_rate * 13.0)) @ _rot_z(torso_pitch)
    root_pos = np.array([
        agent.x + math.cos(agent.angle) * lunge_x,
        stand_h + bob,
        agent.z + math.sin(agent.angle) * lunge_x,
    ], dtype=np.float32)

    all_tris, all_norms, all_cols, all_shins = [], [], [], []

    def _add_part(mesh, local_pos, local_rot=None):
        if local_rot is None:
            r_mat = root_rot
        else:
            r_mat = root_rot @ local_rot
        world_offset = root_pos + (root_rot @ (np.array(local_pos, dtype=np.float32) * scale))
        wt, wn, wc, ws = _transform_mesh(mesh, r_mat, scale, world_offset)
        all_tris.append(wt)
        all_norms.append(wn)
        all_cols.append(wc)
        all_shins.append(ws)

    # 1. Body
    _add_part(body_m, (0.0, 0.0, 0.0))

    # 2. Head + Neck with target-tracking yaw & grazing pitch
    neck_pos = (0.62, 0.14, 0.0) if is_pred else (0.50, 0.13, 0.0)
    head_rot = _rot_y(-agent.head_yaw) @ _rot_z(agent.head_pitch)
    _add_part(head_m, neck_pos, head_rot)

    # 3. Four articulated legs
    if is_pred:
        leg_mounts = [
            ((0.44, -0.06, 0.21), fl_swing),
            ((0.44, -0.06, -0.21), fr_swing),
            ((-0.44, -0.06, 0.20), bl_swing),
            ((-0.44, -0.06, -0.20), br_swing),
        ]
    else:
        leg_mounts = [
            ((0.36, -0.05, 0.16), fl_swing),
            ((0.36, -0.05, -0.16), fr_swing),
            ((-0.38, -0.05, 0.16), bl_swing),
            ((-0.38, -0.05, -0.16), br_swing),
        ]
    for lpos, swing in leg_mounts:
        _add_part(leg_m, lpos, _rot_z(swing))

    # 4. Expressive Tail
    tail_pos = (-0.68, 0.07, 0.0) if is_pred else (-0.58, 0.07, 0.0)
    tail_wag = math.radians(math.sin(phase * 1.4 + agent.id) * (24.0 if agent.sprinting else 14.0))
    tail_lift = math.radians((18.0 if agent.sprinting else 4.0) if is_pred else (28.0 if agent.perception["nearest_predator"] else 6.0))
    _add_part(tail_m, tail_pos, _rot_y(tail_wag) @ _rot_z(-tail_lift))

    # Combine & depth-sort the entire animal's triangles together so parts never overlap wrongly!
    _emit_shaded_triangles(
        np.concatenate(all_tris, axis=0),
        np.concatenate(all_norms, axis=0),
        np.concatenate(all_cols, axis=0),
        np.concatenate(all_shins, axis=0),
        cam_pos_np,
        lighting,
        cull_back=True,
    )

    # Floating 3D Energy Bar (billboarded using pure-Python camera basis)
    if world.show_health_bars:
        is_sel = (world.selected_agent is agent)
        frac = max(0.0, min(1.0, agent.energy / config.MAX_ENERGY))
        w = 1.02 if is_sel else 0.78
        h = 0.14 if is_sel else 0.11
        cy = (agent.radius * 2.20) if is_pred else (agent.radius * 2.50)
        cx, cz = agent.x, agent.z
        rx, ry, rz = cam_right
        ux, uy, uz = cam_up
        hw, hh = w * 0.5, h * 0.5

        def _bar_quad(x0_f, x1_f, y_pad, col):
            glColor3f(*col)
            l = -hw + w * x0_f
            r = -hw + w * x1_f
            b = -hh + y_pad
            t = hh - y_pad
            glBegin(GL_QUADS)
            glVertex3f(cx + rx * l + ux * b, cy + ry * l + uy * b, cz + rz * l + uz * b)
            glVertex3f(cx + rx * r + ux * b, cy + ry * r + uy * b, cz + rz * r + uz * b)
            glVertex3f(cx + rx * r + ux * t, cy + ry * r + uy * t, cz + rz * r + uz * t)
            glVertex3f(cx + rx * l + ux * t, cy + ry * l + uy * t, cz + rz * l + uz * t)
            glEnd()

        _bar_quad(0.0, 1.0, 0.0, (0.08, 0.10, 0.12))
        if frac > 0.5:
            col = (0.25 + (1.0 - frac) * 1.5, 0.92, 0.30)
        else:
            col = (0.96, frac * 1.7, 0.18)
        _bar_quad(0.03, 0.03 + 0.94 * frac, 0.02, col)


def _draw_fence_segment(x0, z0, x1, z1, lighting):
    """Draws one wooden fence segment (2 posts + 2 rails) with software directional tint."""
    df = 0.45 + 0.55 * lighting["day"]
    wood = (0.48 * df, 0.31 * df, 0.18 * df)
    cap = (0.58 * df, 0.39 * df, 0.23 * df)

    dx, dz = x1 - x0, z1 - z0
    l = math.hypot(dx, dz) or 1.0
    nx, nz = -dz / l * 0.07, dx / l * 0.07

    glBegin(GL_QUADS)
    # Top & middle horizontal rails (front & back faces + top)
    for ry in (0.45, 0.92):
        hh = 0.06
        glColor3f(*wood)
        glVertex3f(x0 + nx, ry - hh, z0 + nz)
        glVertex3f(x1 + nx, ry - hh, z1 + nz)
        glVertex3f(x1 + nx, ry + hh, z1 + nz)
        glVertex3f(x0 + nx, ry + hh, z0 + nz)

        glVertex3f(x0 - nx, ry - hh, z0 - nz)
        glVertex3f(x1 - nx, ry - hh, z1 - nz)
        glVertex3f(x1 - nx, ry + hh, z1 - nz)
        glVertex3f(x0 - nx, ry + hh, z0 - nz)

        glColor3f(*cap)
        glVertex3f(x0 - nx, ry + hh, z0 - nz)
        glVertex3f(x1 - nx, ry + hh, z1 - nz)
        glVertex3f(x1 + nx, ry + hh, z1 + nz)
        glVertex3f(x0 + nx, ry + hh, z0 + nz)

    # Fence post at (x0, z0)
    pr = 0.13
    ph = 1.20
    glColor3f(*wood)
    for (ax, az, bx, bz) in [
        (-pr, pr, pr, pr),
        (pr, pr, pr, -pr),
        (pr, -pr, -pr, -pr),
        (-pr, -pr, -pr, pr),
    ]:
        glVertex3f(x0 + ax, 0.0, z0 + az)
        glVertex3f(x0 + bx, 0.0, z0 + bz)
        glVertex3f(x0 + bx, ph, z0 + bz)
        glVertex3f(x0 + ax, ph, z0 + az)
    glColor3f(*cap)
    glVertex3f(x0 - pr, ph, z0 - pr)
    glVertex3f(x0 + pr, ph, z0 - pr)
    glVertex3f(x0 + pr, ph, z0 + pr)
    glVertex3f(x0 - pr, ph, z0 + pr)
    glEnd()


def _draw_particle(pt, cam_right, cam_up):
    alpha = max(0.0, min(1.0, pt.life / pt.max_life))
    sz = pt.size * (0.45 + 0.55 * alpha) * 0.65
    rx, ry, rz = cam_right
    ux, uy, uz = cam_up
    glColor3f(pt.color[0], pt.color[1], pt.color[2])
    glBegin(GL_QUADS)
    glVertex3f(pt.x - rx * sz - ux * sz, pt.y - ry * sz - uy * sz, pt.z - rz * sz - uz * sz)
    glVertex3f(pt.x + rx * sz - ux * sz, pt.y + ry * sz - uy * sz, pt.z + rz * sz - uz * sz)
    glVertex3f(pt.x + rx * sz + ux * sz, pt.y + ry * sz + uy * sz, pt.z + rz * sz + uz * sz)
    glVertex3f(pt.x - rx * sz + ux * sz, pt.y - ry * sz + uy * sz, pt.z - rz * sz + uz * sz)
    glEnd()


# ---------------------------------------------------------------------------
# 4. Main Painter's-Algorithm World Draw Pipeline
# ---------------------------------------------------------------------------
def draw_world(world, cam_pos, cam_target, win_w, win_h, ground_overlay_fn=None):
    """
    Renders the entire 3D ecosystem strictly using template OpenGL primitives:
      Sky -> Hills & Meadow & Pond -> Contact Shadows -> Ground Vision/Trails ->
      Depth-Sorted 3D Objects (Fences, Grass, Bushes, Rocks, Trees, Wolves, Deer, Particles).
    """
    init_renderer()
    lighting = compute_lighting(world)
    _, cam_right, cam_up = compute_camera_basis(cam_pos, cam_target)
    cam_pos_np = np.array(cam_pos, dtype=np.float32)

    # 1. Sky backdrop (drawn in 2D ortho before 3D scene)
    # Caller sets up 3D camera right after or we preserve matrices cleanly
    draw_sky_backdrop(lighting, win_w, win_h)

    # 2. Ground terrain, pond & contact shadows
    draw_ground_and_pond(world, lighting)
    draw_all_shadows(world, lighting)

    # 3. Ground-level vision cones, trails & selection ring (drawn beneath standing 3D meshes)
    if ground_overlay_fn is not None:
        ground_overlay_fn(world, lighting)

    # 4. Collect all standing 3D objects & sort farthest-to-nearest (Painter's Algorithm)
    cx, cy, cz = cam_pos
    t = world.elapsed_time
    draw_queue = []

    def _dist_sq(x, y, z):
        dx, dy, dz = x - cx, y - cy, z - cz
        return dx * dx + dy * dy + dz * dz

    # Perimeter wooden fence segments
    s = config.WORLD_HALF_SIZE
    seg_len = 5.0
    n_seg = int((2.0 * s) / seg_len)
    for i in range(n_seg):
        p0 = -s + i * seg_len
        p1 = p0 + seg_len
        mid = 0.5 * (p0 + p1)
        for x0, z0, x1, z1, mx, mz in [
            (p0, -s, p1, -s, mid, -s),
            (p0, s, p1, s, mid, s),
            (-s, p0, -s, p1, -s, mid),
            (s, p0, s, p1, s, mid),
        ]:
            draw_queue.append((_dist_sq(mx, 0.5, mz), lambda a=x0, b=z0, c=x1, d=z1: _draw_fence_segment(a, b, c, d, lighting)))

    # Swaying grass tufts
    grass_m = _meshes["grass_tuft"]
    for g in world.grass_patches:
        def _draw_grass(g=g):
            sway = math.radians(math.sin(t * 2.1 + g.sway_phase + g.x * 0.2) * 8.0)
            rot = _rot_y(math.radians(g.rotation)) @ _rot_z(sway)
            wt, wn, wc, ws = _transform_mesh(grass_m, rot, g.scale, np.array([g.x, 0.0, g.z], dtype=np.float32))
            _emit_shaded_triangles(wt, wn, wc, ws, cam_pos_np, lighting, cull_back=False)
        draw_queue.append((_dist_sq(g.x, 0.2, g.z), _draw_grass))

    # Berry bushes (food)
    bush_m = _meshes["bush_food"]
    for food in world.foods:
        def _draw_food(food=food):
            breathe = 1.0 + 0.05 * math.sin(t * 3.0 + food.bob_phase)
            sway = math.radians(math.sin(t * 2.3 + food.bob_phase) * 4.0)
            sc = (food.radius / 0.45) * food.spawn_anim * breathe
            rot = _rot_y(math.radians(food.rotation)) @ _rot_z(sway)
            wt, wn, wc, ws = _transform_mesh(bush_m, rot, sc, np.array([food.x, 0.0, food.z], dtype=np.float32))
            _emit_shaded_triangles(wt, wn, wc, ws, cam_pos_np, lighting, cull_back=True)
        draw_queue.append((_dist_sq(food.x, 0.35, food.z), _draw_food))

    # Trees & mossy boulders
    pine_m = _meshes["pine_tree"]
    oak_m = _meshes["oak_tree"]
    rock_m = _meshes["rock"]
    for obs in world.obstacles:
        if obs.type == "tree":
            def _draw_tree(obs=obs):
                wx = math.radians(math.sin(t * 1.45 + obs.sway_phase) * 2.2)
                wz = math.radians(math.cos(t * 1.15 + obs.sway_phase * 0.7) * 1.6)
                rot = _rot_y(math.radians(obs.rotation)) @ _rot_z(wx) @ _rot_x(wz)
                sc = np.array([obs.radius * 0.95, obs.radius * 1.05, obs.radius * 0.95], dtype=np.float32)
                mesh = pine_m if obs.variant == "pine" else oak_m
                wt, wn, wc, ws = _transform_mesh(mesh, rot, sc, np.array([obs.x, 0.0, obs.z], dtype=np.float32))
                _emit_shaded_triangles(wt, wn, wc, ws, cam_pos_np, lighting, cull_back=True)
            draw_queue.append((_dist_sq(obs.x, 1.4, obs.z), _draw_tree))
        else:
            def _draw_rock(obs=obs):
                rot = _rot_y(math.radians(obs.rotation))
                sc = np.array([obs.radius * 0.92, obs.radius * 0.85, obs.radius * 0.95], dtype=np.float32)
                wt, wn, wc, ws = _transform_mesh(rock_m, rot, sc, np.array([obs.x, 0.0, obs.z], dtype=np.float32))
                _emit_shaded_triangles(wt, wn, wc, ws, cam_pos_np, lighting, cull_back=True)
            draw_queue.append((_dist_sq(obs.x, 0.5, obs.z), _draw_rock))

    # Articulated Wolves & Deer
    for agent in world.all_agents():
        draw_queue.append((
            _dist_sq(agent.x, 0.75, agent.z),
            lambda a=agent: _draw_quadruped(a, world, cam_pos_np, cam_right, cam_up, lighting),
        ))

    # 3D Particles
    for pt in world.particles:
        draw_queue.append((
            _dist_sq(pt.x, pt.y, pt.z),
            lambda p=pt: _draw_particle(p, cam_right, cam_up),
        ))

    # Sort farthest-to-nearest and render
    draw_queue.sort(key=lambda item: item[0], reverse=True)
    for _, draw_fn in draw_queue:
        draw_fn()
