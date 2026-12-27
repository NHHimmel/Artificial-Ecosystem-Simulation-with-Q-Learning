import math
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

import config
import mesh_geometry

_meshes = None


def init_renderer():
    global _meshes
    if _meshes is None:
        _meshes = mesh_geometry.get_mesh_library()


def _rotate_x(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]], dtype=np.float32)


def _rotate_y(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]], dtype=np.float32)


def _rotate_z(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def camera_directions(camera_position, target):
    # These directions keep mouse picking and energy bars aligned with the camera.
    forward_x = target[0] - camera_position[0]
    forward_y = target[1] - camera_position[1]
    forward_z = target[2] - camera_position[2]
    forward_length = math.sqrt(forward_x * forward_x + forward_y * forward_y + forward_z * forward_z) or 1.0
    forward = (forward_x / forward_length, forward_y / forward_length, forward_z / forward_length)

    right_x, right_z = -forward[2], forward[0]
    right_length = math.sqrt(right_x * right_x + right_z * right_z) or 1.0
    right = (right_x / right_length, 0.0, right_z / right_length)

    up_x = right[1] * forward[2] - right[2] * forward[1]
    up_y = right[2] * forward[0] - right[0] * forward[2]
    up_z = right[0] * forward[1] - right[1] * forward[0]
    return forward, right, (up_x, up_y, up_z)


def compute_lighting(world):
    angle = world.time_of_day * 2.0 * math.pi
    sun_height = math.sin(angle)
    sx = math.cos(angle) * 0.72
    sy = max(0.28, sun_height * 0.92 + 0.15)
    sz = 0.42
    sun_length = math.sqrt(sx * sx + sy * sy + sz * sz)
    sun_direction = np.array([sx / sun_length, sy / sun_length, sz / sun_length], dtype=np.float32)

    day = max(0.0, min(1.0, (sun_height + 0.15) / 0.85))
    sunset = max(0.0, 1.0 - abs(sun_height - 0.12) * 3.2)

    sun_color = np.array(
        [
            min(1.05, 0.42 + 0.62 * day + 0.16 * sunset),
            min(1.00, 0.44 + 0.54 * day - 0.12 * sunset),
            max(0.22, min(1.00, 0.56 + 0.34 * day - 0.28 * sunset)),
        ],
        dtype=np.float32,
    )

    ambient_color = np.array(
        [
            0.24 + 0.20 * day + 0.06 * sunset,
            0.27 + 0.22 * day,
            0.34 + 0.22 * day - 0.05 * sunset,
        ],
        dtype=np.float32,
    )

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
        "sun_direction": sun_direction,
        "sun_color": sun_color,
        "ambient_color": ambient_color,
        "sky_top": sky_top,
        "sky_horizon": sky_horizon,
        "day": day,
    }


def meadow_color(x, z, pond, lighting):
    patches = math.sin(x * 0.17 + z * 0.13) * 0.5 + 0.5
    streaks = math.cos(x * 0.31 - z * 0.27) * 0.5 + 0.5
    blend = 0.6 * patches + 0.4 * streaks

    r = 0.20 + 0.11 * blend
    g = 0.44 + 0.15 * blend
    b = 0.16 + 0.06 * (1.0 - blend)

    if pond is not None:
        nx = (x - pond.x) / max(0.1, pond.radius_x)
        nz = (z - pond.z) / max(0.1, pond.radius_z)
        distance = math.sqrt(nx * nx + nz * nz)
        if distance < 1.38:
            amount = max(0.0, min(1.0, (1.38 - distance) / 0.45))
            r = r * (1.0 - amount) + 0.52 * amount
            g = g * (1.0 - amount) + 0.46 * amount
            b = b * (1.0 - amount) + 0.30 * amount

    edge = max(abs(x), abs(z)) / config.WORLD_HALF_SIZE
    if edge > 0.85:
        amount = min(1.0, (edge - 0.85) / 0.15)
        r *= 1.0 - 0.16 * amount
        g *= 1.0 - 0.12 * amount
        b *= 1.0 - 0.08 * amount

    sun_height = float(lighting["sun_direction"][1])
    sr, sg, sb = lighting["sun_color"]
    ar, ag, ab = lighting["ambient_color"]
    return (
        min(1.0, r * (ar + sr * sun_height * 0.78)),
        min(1.0, g * (ag + sg * sun_height * 0.78)),
        min(1.0, b * (ab + sb * sun_height * 0.78)),
    )


def _draw_shaded_triangles(
    triangles, world_normals, base_colors, shininess, camera_array, lighting, skip_hidden_faces=True
):
    # Draw distant faces first so closer ones cover them.
    face_centers = triangles.mean(axis=1)
    to_camera = camera_array - face_centers

    if skip_hidden_faces:
        visible = np.einsum("ij,ij->i", world_normals, to_camera) > -0.02
        if not np.any(visible):
            return
        triangles = triangles[visible]
        world_normals = world_normals[visible]
        base_colors = base_colors[visible]
        shininess = shininess[visible]
        to_camera = to_camera[visible]

    distance_squared = np.einsum("ij,ij->i", to_camera, to_camera)
    order = np.argsort(-distance_squared)

    triangles = triangles[order]
    world_normals = world_normals[order]
    base_colors = base_colors[order]
    shininess = shininess[order]
    to_camera = to_camera[order]

    view_direction = to_camera / np.sqrt(np.maximum(1e-6, distance_squared[order]))[:, None]
    sun_direction = lighting["sun_direction"]
    sunlight = np.clip(world_normals @ sun_direction, 0.0, 1.0)
    sky_light = np.clip(world_normals[:, 1] * 0.45 + 0.55, 0.15, 1.0)
    face_colors = base_colors * (
        lighting["ambient_color"] * sky_light[:, None] + lighting["sun_color"] * (sunlight[:, None] * 0.85)
    )

    # A face pointing halfway between the camera and sun reflects a bright spot.
    halfway = view_direction + sun_direction
    halfway_length = np.sqrt(np.maximum(1e-6, np.einsum("ij,ij->i", halfway, halfway)))[:, None]
    reflection = np.clip(np.einsum("ij,ij->i", world_normals, halfway / halfway_length), 0.0, 1.0)
    shine = (reflection**14) * shininess * 0.55
    face_colors = np.clip(face_colors + shine[:, None] * lighting["sun_color"], 0.0, 1.0)

    glBegin(GL_TRIANGLES)
    for c, triangle in zip(face_colors.tolist(), triangles.tolist()):
        glColor3f(c[0], c[1], c[2])
        v0, v1, v2 = triangle
        glVertex3f(v0[0], v0[1], v0[2])
        glVertex3f(v1[0], v1[1], v1[2])
        glVertex3f(v2[0], v2[1], v2[2])
    glEnd()


def _transform_mesh(mesh, rotation, scale, position):
    return (
        (mesh.triangles * scale) @ rotation.T + position,
        mesh.normals @ rotation.T,
        mesh.colors,
        mesh.shininess,
    )


def draw_sky_backdrop(lighting, window_width, window_height):
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, window_width, 0, window_height)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glBegin(GL_QUADS)
    glColor3f(*lighting["sky_horizon"])
    glVertex3f(0.0, 0.0, 0.0)
    glVertex3f(window_width, 0.0, 0.0)
    glColor3f(*lighting["sky_top"])
    glVertex3f(window_width, window_height, 0.0)
    glVertex3f(0.0, window_height, 0.0)
    glEnd()

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


def draw_ground_and_pond(world, lighting, draw_vision=None):
    half_size = config.WORLD_HALF_SIZE
    outer_size = half_size + 26.0
    segments = 32
    day = lighting["day"]
    horizon = lighting["sky_horizon"]

    # Outer hills
    glBegin(GL_QUADS)
    for ring in range(3):
        t0, t1 = ring / 3.0, (ring + 1) / 3.0
        rad0 = half_size * 0.995 + (outer_size - half_size) * t0
        rad1 = half_size * 0.995 + (outer_size - half_size) * t1
        fog0, fog1 = t0 * 0.45, t1 * 0.65
        c0 = (
            (0.16 + 0.08 * day) * (1.0 - fog0) + horizon[0] * fog0,
            (0.32 + 0.14 * day) * (1.0 - fog0) + horizon[1] * fog0,
            (0.14 + 0.06 * day) * (1.0 - fog0) + horizon[2] * fog0,
        )
        c1 = (
            (0.14 + 0.07 * day) * (1.0 - fog1) + horizon[0] * fog1,
            (0.28 + 0.12 * day) * (1.0 - fog1) + horizon[1] * fog1,
            (0.13 + 0.06 * day) * (1.0 - fog1) + horizon[2] * fog1,
        )
        for j in range(segments):
            a0 = 2.0 * math.pi * j / segments
            a1 = 2.0 * math.pi * (j + 1) / segments
            ca0, sa0 = math.cos(a0), math.sin(a0)
            ca1, sa1 = math.cos(a1), math.sin(a1)
            sq0 = 1.0 / max(abs(ca0), abs(sa0), 0.7071)
            sq1 = 1.0 / max(abs(ca1), abs(sa1), 0.7071)

            f0a, f1a = sq0 * (1.0 - t0) + t0 * 1.25, sq0 * (1.0 - t1) + t1 * 1.25
            f0b, f1b = sq1 * (1.0 - t0) + t0 * 1.25, sq1 * (1.0 - t1) + t1 * 1.25

            h0a = (t0**1.6) * (2.4 + 1.5 * math.sin(a0 * 5.0)) - 0.04
            h1a = (t1**1.6) * (2.4 + 1.5 * math.sin(a0 * 5.0)) - 0.04
            h0b = (t0**1.6) * (2.4 + 1.5 * math.sin(a1 * 5.0)) - 0.04
            h1b = (t1**1.6) * (2.4 + 1.5 * math.sin(a1 * 5.0)) - 0.04

            glColor3f(*c0)
            glVertex3f(ca0 * rad0 * f0a, h0a, sa0 * rad0 * f0a)
            glVertex3f(ca1 * rad0 * f0b, h0b, sa1 * rad0 * f0b)
            glColor3f(*c1)
            glVertex3f(ca1 * rad1 * f1b, h1b, sa1 * rad1 * f1b)
            glVertex3f(ca0 * rad1 * f1a, h1a, sa0 * rad1 * f1a)
    glEnd()

    # Meadow terrain
    grid = 12
    step = (2.0 * half_size) / grid
    meadow_colors = [
        [
            meadow_color(-half_size + ix * step, -half_size + iz * step, world.pond, lighting)
            for iz in range(grid + 1)
        ]
        for ix in range(grid + 1)
    ]
    glBegin(GL_QUADS)
    for ix in range(grid):
        x0, x1 = -half_size + ix * step, -half_size + (ix + 1) * step
        row0, row1 = meadow_colors[ix], meadow_colors[ix + 1]
        for iz in range(grid):
            z0, z1 = -half_size + iz * step, -half_size + (iz + 1) * step
            c00, c10, c11, c01 = row0[iz], row1[iz], row1[iz + 1], row0[iz + 1]
            glColor3f(c00[0], c00[1], c00[2])
            glVertex3f(x0, 0.0, z0)
            glColor3f(c10[0], c10[1], c10[2])
            glVertex3f(x1, 0.0, z0)
            glColor3f(c11[0], c11[1], c11[2])
            glVertex3f(x1, 0.0, z1)
            glColor3f(c01[0], c01[1], c01[2])
            glVertex3f(x0, 0.0, z1)
    glEnd()

    if draw_vision:
        draw_vision(world, lighting)

    # Water pond and animated ripples
    if world.pond is not None:
        pond = world.pond
        shimmer = 0.04 * math.sin(world.elapsed_time * 2.4)
        brightness = 0.45 + 0.55 * day
        center_color = (
            (0.12 + shimmer) * brightness,
            (0.48 + shimmer) * brightness,
            (0.64 + shimmer) * brightness,
        )
        edge_color = (0.24 * brightness, 0.58 * brightness, 0.68 * brightness)

        glBegin(GL_TRIANGLES)
        for i in range(24):
            a0 = 2.0 * math.pi * i / 24
            a1 = 2.0 * math.pi * (i + 1) / 24
            wave_start = 1.0 + 0.03 * math.sin(a0 * 5.0 + world.elapsed_time * 1.8)
            wave_end = 1.0 + 0.03 * math.sin(a1 * 5.0 + world.elapsed_time * 1.8)
            glColor3f(*center_color)
            glVertex3f(pond.x, 0.02, pond.z)
            glColor3f(*edge_color)
            glVertex3f(
                pond.x + math.cos(a0) * pond.radius_x * wave_start,
                0.02,
                pond.z + math.sin(a0) * pond.radius_z * wave_start,
            )
            glVertex3f(
                pond.x + math.cos(a1) * pond.radius_x * wave_end,
                0.02,
                pond.z + math.sin(a1) * pond.radius_z * wave_end,
            )
        glEnd()

        glBegin(GL_QUADS)
        for k in range(2):
            phase = (world.elapsed_time * 0.35 + k * 0.5) % 1.0
            fade = (1.0 - phase) * 0.45
            ripple_color = (
                center_color[0] * (1.0 - fade) + 0.85 * fade,
                center_color[1] * (1.0 - fade) + 0.96 * fade,
                center_color[2] * (1.0 - fade) + 1.00 * fade,
            )
            glColor3f(*ripple_color)
            inner_radius = max(0.05, 0.78 * phase - 0.03)
            outer_radius = 0.78 * phase
            for i in range(20):
                a0 = 2.0 * math.pi * i / 20
                a1 = 2.0 * math.pi * (i + 1) / 20
                c0, s0 = math.cos(a0), math.sin(a0)
                c1, s1 = math.cos(a1), math.sin(a1)
                glVertex3f(
                    pond.x + c0 * pond.radius_x * inner_radius, 0.03, pond.z + s0 * pond.radius_z * inner_radius
                )
                glVertex3f(
                    pond.x + c0 * pond.radius_x * outer_radius, 0.03, pond.z + s0 * pond.radius_z * outer_radius
                )
                glVertex3f(
                    pond.x + c1 * pond.radius_x * outer_radius, 0.03, pond.z + s1 * pond.radius_z * outer_radius
                )
                glVertex3f(
                    pond.x + c1 * pond.radius_x * inner_radius, 0.03, pond.z + s1 * pond.radius_z * inner_radius
                )
        glEnd()


def _draw_shadow_ellipse(cx, cz, rx, rz, angle, world, lighting):
    base = meadow_color(cx, cz, world.pond, lighting)
    inner_color = (base[0] * 0.46, base[1] * 0.48, base[2] * 0.46)
    outer_color = (base[0] * 0.90, base[1] * 0.90, base[2] * 0.90)
    ca, sa = math.cos(angle), math.sin(angle)
    glBegin(GL_TRIANGLES)
    for i in range(10):
        t0 = 2.0 * math.pi * i / 10
        t1 = 2.0 * math.pi * (i + 1) / 10
        lx0, lz0 = math.cos(t0) * rx, math.sin(t0) * rz
        lx1, lz1 = math.cos(t1) * rx, math.sin(t1) * rz
        glColor3f(*inner_color)
        glVertex3f(cx, 0.025, cz)
        glColor3f(*outer_color)
        glVertex3f(cx + lx0 * ca - lz0 * sa, 0.025, cz + lx0 * sa + lz0 * ca)
        glVertex3f(cx + lx1 * ca - lz1 * sa, 0.025, cz + lx1 * sa + lz1 * ca)
    glEnd()


def draw_all_shadows(world, lighting):
    for obstacle in world.obstacles:
        r = obstacle.radius * (1.30 if obstacle.type == "tree" else 1.12)
        _draw_shadow_ellipse(obstacle.x + 0.25, obstacle.z + 0.15, r, r * 0.90, 0.0, world, lighting)
    for food in world.foods:
        r = food.radius * 1.45 * food.spawn_scale
        _draw_shadow_ellipse(food.x + 0.08, food.z + 0.05, r, r, 0.0, world, lighting)
    for agent in world.all_agents():
        s = agent.radius * 1.32 * agent.spawn_scale
        _draw_shadow_ellipse(agent.x, agent.z, s * 1.20, s * 0.70, agent.angle, world, lighting)


def _draw_animal(agent, world, camera_array, camera_right, camera_up, lighting):
    is_wolf = agent.species == "predator"
    body_model = _meshes["predator_body" if is_wolf else "prey_body"]
    head_model = _meshes["predator_head" if is_wolf else "prey_head"]
    leg_model = _meshes["predator_leg" if is_wolf else "prey_leg"]
    tail_model = _meshes["predator_tail" if is_wolf else "prey_tail"]

    scale = (agent.radius * 1.22 if is_wolf else agent.radius * 1.32) * agent.spawn_scale
    phase = agent.walk_cycle

    # Sprinting moves the front legs together. Walking alternates diagonal pairs.
    if agent.sprinting:
        front_left = math.radians(math.sin(phase) * 44.0)
        front_right = math.radians(math.sin(phase + 0.35) * 44.0)
        back_left = math.radians(-math.sin(phase) * 44.0)
        back_right = math.radians(-math.sin(phase + 0.35) * 44.0)
        bob = abs(math.sin(phase)) * 0.16 * scale
        torso_pitch = math.radians(math.cos(phase) * 9.5)
    else:
        front_left = math.radians(math.sin(phase) * 30.0)
        back_right = math.radians(math.sin(phase) * 30.0)
        front_right = math.radians(-math.sin(phase) * 30.0)
        back_left = math.radians(-math.sin(phase) * 30.0)
        bob = abs(math.sin(phase)) * 0.07 * scale
        torso_pitch = math.radians(math.sin(phase * 2.0) * 2.5)

    lunge_x = 0.0
    if agent.pounce_timer > 0.0:
        lunge = math.sin(agent.pounce_timer * math.pi)
        lunge_x = lunge * 0.42 * scale
        torso_pitch -= math.radians(lunge * 16.0)
        front_left += math.radians(lunge * 35.0)
        front_right += math.radians(lunge * 35.0)

    standing_height = 0.72 * scale
    body_rotation = (
        _rotate_y(-agent.angle) @ _rotate_x(math.radians(agent.turn_rate * 13.0)) @ _rotate_z(torso_pitch)
    )
    body_position = np.array(
        [
            agent.x + math.cos(agent.angle) * lunge_x,
            standing_height + bob,
            agent.z + math.sin(agent.angle) * lunge_x,
        ],
        dtype=np.float32,
    )

    all_triangles, all_normals, all_colors, all_shininess = [], [], [], []

    # Move each part with the body, then add its own head, leg or tail movement.
    def _add_part(mesh, local_position, local_rotation=None):
        rotation = body_rotation if local_rotation is None else (body_rotation @ local_rotation)
        world_offset = body_position + (body_rotation @ (np.array(local_position, dtype=np.float32) * scale))
        triangles, normals, colors, shininess = _transform_mesh(mesh, rotation, scale, world_offset)
        all_triangles.append(triangles)
        all_normals.append(normals)
        all_colors.append(colors)
        all_shininess.append(shininess)

    _add_part(body_model, (0.0, 0.0, 0.0))

    neck_pos = (0.62, 0.14, 0.0) if is_wolf else (0.50, 0.13, 0.0)
    _add_part(head_model, neck_pos, _rotate_y(-agent.head_turn) @ _rotate_z(agent.head_tilt))

    if is_wolf:
        leg_mounts = [
            ((0.44, -0.06, 0.21), front_left),
            ((0.44, -0.06, -0.21), front_right),
            ((-0.44, -0.06, 0.20), back_left),
            ((-0.44, -0.06, -0.20), back_right),
        ]
    else:
        leg_mounts = [
            ((0.36, -0.05, 0.16), front_left),
            ((0.36, -0.05, -0.16), front_right),
            ((-0.38, -0.05, 0.16), back_left),
            ((-0.38, -0.05, -0.16), back_right),
        ]
    for leg_position, swing in leg_mounts:
        _add_part(leg_model, leg_position, _rotate_z(swing))

    tail_pos = (-0.68, 0.07, 0.0) if is_wolf else (-0.58, 0.07, 0.0)
    tail_wag = math.radians(math.sin(phase * 1.4 + agent.id) * (24.0 if agent.sprinting else 14.0))
    tail_lift = math.radians(
        (18.0 if agent.sprinting else 4.0)
        if is_wolf
        else (28.0 if agent.perception["nearest_predator"] else 6.0)
    )
    _add_part(tail_model, tail_pos, _rotate_y(tail_wag) @ _rotate_z(-tail_lift))

    _draw_shaded_triangles(
        np.concatenate(all_triangles, axis=0),
        np.concatenate(all_normals, axis=0),
        np.concatenate(all_colors, axis=0),
        np.concatenate(all_shininess, axis=0),
        camera_array,
        lighting,
        skip_hidden_faces=True,
    )

    if world.show_energy_bars:
        selected = world.selected_agent is agent
        energy_fraction = max(0.0, min(1.0, agent.energy / config.MAX_ENERGY))
        width = 1.02 if selected else 0.78
        height = 0.14 if selected else 0.11
        cy = (agent.radius * 2.20) if is_wolf else (agent.radius * 2.50)
        cx, cz = agent.x, agent.z
        rx, ry, rz = camera_right
        ux, uy, uz = camera_up
        half_width, half_height = width * 0.5, height * 0.5

        def _bar_quad(start_fraction, end_fraction, padding, color):
            glColor3f(*color)
            left, right = -half_width + width * start_fraction, -half_width + width * end_fraction
            bottom, top = -half_height + padding, half_height - padding
            glBegin(GL_QUADS)
            glVertex3f(cx + rx * left + ux * bottom, cy + ry * left + uy * bottom, cz + rz * left + uz * bottom)
            glVertex3f(
                cx + rx * right + ux * bottom, cy + ry * right + uy * bottom, cz + rz * right + uz * bottom
            )
            glVertex3f(cx + rx * right + ux * top, cy + ry * right + uy * top, cz + rz * right + uz * top)
            glVertex3f(cx + rx * left + ux * top, cy + ry * left + uy * top, cz + rz * left + uz * top)
            glEnd()

        _bar_quad(0.0, 1.0, 0.0, (0.08, 0.10, 0.12))
        color = (
            (0.25 + (1.0 - energy_fraction) * 1.5, 0.92, 0.30)
            if energy_fraction > 0.5
            else (0.96, energy_fraction * 1.7, 0.18)
        )
        _bar_quad(0.03, 0.03 + 0.94 * energy_fraction, 0.02, color)


def _draw_fence_segment(x0, z0, x1, z1, lighting):
    brightness = 0.45 + 0.55 * lighting["day"]
    wood = (0.48 * brightness, 0.31 * brightness, 0.18 * brightness)
    cap = (0.58 * brightness, 0.39 * brightness, 0.23 * brightness)

    dx, dz = x1 - x0, z1 - z0
    length = math.hypot(dx, dz) or 1.0
    nx, nz = -dz / length * 0.07, dx / length * 0.07

    glBegin(GL_QUADS)
    for rail_height in (0.45, 0.92):
        half_height = 0.06
        glColor3f(*wood)
        glVertex3f(x0 + nx, rail_height - half_height, z0 + nz)
        glVertex3f(x1 + nx, rail_height - half_height, z1 + nz)
        glVertex3f(x1 + nx, rail_height + half_height, z1 + nz)
        glVertex3f(x0 + nx, rail_height + half_height, z0 + nz)

        glVertex3f(x0 - nx, rail_height - half_height, z0 - nz)
        glVertex3f(x1 - nx, rail_height - half_height, z1 - nz)
        glVertex3f(x1 - nx, rail_height + half_height, z1 - nz)
        glVertex3f(x0 - nx, rail_height + half_height, z0 - nz)

        glColor3f(*cap)
        glVertex3f(x0 - nx, rail_height + half_height, z0 - nz)
        glVertex3f(x1 - nx, rail_height + half_height, z1 - nz)
        glVertex3f(x1 + nx, rail_height + half_height, z1 + nz)
        glVertex3f(x0 + nx, rail_height + half_height, z0 + nz)

    post_radius, post_height = 0.13, 1.20
    glColor3f(*wood)
    for ax, az, bx, bz in [
        (-post_radius, post_radius, post_radius, post_radius),
        (post_radius, post_radius, post_radius, -post_radius),
        (post_radius, -post_radius, -post_radius, -post_radius),
        (-post_radius, -post_radius, -post_radius, post_radius),
    ]:
        glVertex3f(x0 + ax, 0.0, z0 + az)
        glVertex3f(x0 + bx, 0.0, z0 + bz)
        glVertex3f(x0 + bx, post_height, z0 + bz)
        glVertex3f(x0 + ax, post_height, z0 + az)
    glColor3f(*cap)
    glVertex3f(x0 - post_radius, post_height, z0 - post_radius)
    glVertex3f(x0 + post_radius, post_height, z0 - post_radius)
    glVertex3f(x0 + post_radius, post_height, z0 + post_radius)
    glVertex3f(x0 - post_radius, post_height, z0 + post_radius)
    glEnd()


def _draw_particle(particle, camera_right, camera_up):
    life_fraction = max(0.0, min(1.0, particle.life / particle.max_life))
    size = particle.size * (0.45 + 0.55 * life_fraction) * 0.65
    rx, ry, rz = camera_right
    ux, uy, uz = camera_up
    glColor3f(*particle.color)
    glBegin(GL_QUADS)
    glVertex3f(
        particle.x - rx * size - ux * size,
        particle.y - ry * size - uy * size,
        particle.z - rz * size - uz * size,
    )
    glVertex3f(
        particle.x + rx * size - ux * size,
        particle.y + ry * size - uy * size,
        particle.z + rz * size - uz * size,
    )
    glVertex3f(
        particle.x + rx * size + ux * size,
        particle.y + ry * size + uy * size,
        particle.z + rz * size + uz * size,
    )
    glVertex3f(
        particle.x - rx * size + ux * size,
        particle.y - ry * size + uy * size,
        particle.z - rz * size + uz * size,
    )
    glEnd()


def draw_world(
    world, camera_position, camera_target, window_width, window_height, draw_trails=None, draw_vision=None
):
    init_renderer()
    lighting = compute_lighting(world)
    _, camera_right, camera_up = camera_directions(camera_position, camera_target)
    camera_array = np.array(camera_position, dtype=np.float32)

    draw_sky_backdrop(lighting, window_width, window_height)
    draw_ground_and_pond(world, lighting, draw_vision)
    draw_all_shadows(world, lighting)

    if draw_trails is not None:
        draw_trails(world)

    cx, cy, cz = camera_position
    time = world.elapsed_time
    draw_queue = []

    def _distance_squared(x, y, z):
        dx, dy, dz = x - cx, y - cy, z - cz
        return dx * dx + dy * dy + dz * dz

    half_size = config.WORLD_HALF_SIZE
    section_length = 5.0
    for i in range(int((2.0 * half_size) / section_length)):
        p0 = -half_size + i * section_length
        p1 = p0 + section_length
        mid = 0.5 * (p0 + p1)
        for x0, z0, x1, z1, mx, mz in [
            (p0, -half_size, p1, -half_size, mid, -half_size),
            (p0, half_size, p1, half_size, mid, half_size),
            (-half_size, p0, -half_size, p1, -half_size, mid),
            (half_size, p0, half_size, p1, half_size, mid),
        ]:
            draw_queue.append(
                (
                    _distance_squared(mx, 0.5, mz),
                    lambda start_x=x0, start_z=z0, end_x=x1, end_z=z1: _draw_fence_segment(
                        start_x, start_z, end_x, end_z, lighting
                    ),
                )
            )

    grass_model = _meshes["grass_tuft"]
    for grass in world.grass_patches:

        def _draw_grass(grass=grass):
            sway = math.radians(math.sin(time * 2.1 + grass.sway_phase + grass.x * 0.2) * 8.0)
            rotation = _rotate_y(math.radians(grass.rotation)) @ _rotate_z(sway)
            triangles, normals, colors, shininess = _transform_mesh(
                grass_model, rotation, grass.scale, np.array([grass.x, 0.0, grass.z], dtype=np.float32)
            )
            _draw_shaded_triangles(
                triangles, normals, colors, shininess, camera_array, lighting, skip_hidden_faces=False
            )

        draw_queue.append((_distance_squared(grass.x, 0.2, grass.z), _draw_grass))

    bush_model = _meshes["bush_food"]
    for food in world.foods:

        def _draw_food(food=food):
            breathe = 1.0 + 0.05 * math.sin(time * 3.0 + food.bob_phase)
            sway = math.radians(math.sin(time * 2.3 + food.bob_phase) * 4.0)
            scale = (food.radius / 0.45) * food.spawn_scale * breathe
            rotation = _rotate_y(math.radians(food.rotation)) @ _rotate_z(sway)
            triangles, normals, colors, shininess = _transform_mesh(
                bush_model, rotation, scale, np.array([food.x, 0.0, food.z], dtype=np.float32)
            )
            _draw_shaded_triangles(
                triangles, normals, colors, shininess, camera_array, lighting, skip_hidden_faces=True
            )

        draw_queue.append((_distance_squared(food.x, 0.35, food.z), _draw_food))

    pine_model, oak_model, rock_model = _meshes["pine_tree"], _meshes["oak_tree"], _meshes["rock"]
    for obstacle in world.obstacles:
        if obstacle.type == "tree":

            def _draw_tree(obstacle=obstacle):
                wind_x = math.radians(math.sin(time * 1.45 + obstacle.sway_phase) * 2.2)
                wind_z = math.radians(math.cos(time * 1.15 + obstacle.sway_phase * 0.7) * 1.6)
                rotation = _rotate_y(math.radians(obstacle.rotation)) @ _rotate_z(wind_x) @ _rotate_x(wind_z)
                scale = np.array(
                    [obstacle.radius * 0.95, obstacle.radius * 1.05, obstacle.radius * 0.95], dtype=np.float32
                )
                mesh = pine_model if obstacle.variant == "pine" else oak_model
                triangles, normals, colors, shininess = _transform_mesh(
                    mesh, rotation, scale, np.array([obstacle.x, 0.0, obstacle.z], dtype=np.float32)
                )
                _draw_shaded_triangles(
                    triangles, normals, colors, shininess, camera_array, lighting, skip_hidden_faces=True
                )

            draw_queue.append((_distance_squared(obstacle.x, 1.4, obstacle.z), _draw_tree))
        else:

            def _draw_rock(obstacle=obstacle):
                rotation = _rotate_y(math.radians(obstacle.rotation))
                scale = np.array(
                    [obstacle.radius * 0.92, obstacle.radius * 0.85, obstacle.radius * 0.95], dtype=np.float32
                )
                triangles, normals, colors, shininess = _transform_mesh(
                    rock_model, rotation, scale, np.array([obstacle.x, 0.0, obstacle.z], dtype=np.float32)
                )
                _draw_shaded_triangles(
                    triangles, normals, colors, shininess, camera_array, lighting, skip_hidden_faces=True
                )

            draw_queue.append((_distance_squared(obstacle.x, 0.5, obstacle.z), _draw_rock))

    for agent in world.all_agents():
        draw_queue.append(
            (
                _distance_squared(agent.x, 0.75, agent.z),
                lambda animal=agent: _draw_animal(
                    animal, world, camera_array, camera_right, camera_up, lighting
                ),
            )
        )

    for particle in world.particles:
        draw_queue.append(
            (
                _distance_squared(particle.x, particle.y, particle.z),
                lambda particle=particle: _draw_particle(particle, camera_right, camera_up),
            )
        )

    # Like the triangles, whole objects are drawn from farthest to nearest.
    draw_queue.sort(key=lambda item: item[0], reverse=True)
    for _, draw_object in draw_queue:
        draw_object()
