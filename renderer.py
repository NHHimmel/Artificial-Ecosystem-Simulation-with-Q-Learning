# renderer.py — Realistic 3D Wavefront (.obj) mesh rendering, articulated animations & atmosphere
import math
import os
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import config
import generate_meshes
from obj_loader import MeshLibrary

_mesh_lib = None
_terrain_list = None
_fence_list = None
_shadow_list = None
_initialized = False

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "models")

ALL_MODEL_NAMES = [
    "predator_body",
    "predator_head",
    "predator_leg",
    "predator_tail",
    "prey_body",
    "prey_head",
    "prey_leg",
    "prey_tail",
    "pine_tree",
    "oak_tree",
    "rock",
    "bush_food",
    "grass_tuft",
    "fence_post",
]


def _meadow_color(x, z, pond):
    """Computes smooth, organic meadow grass color variation with sandy shoreline around the pond."""
    # Multi-frequency organic grass shading
    n1 = math.sin(x * 0.17 + z * 0.13) * 0.5 + 0.5
    n2 = math.cos(x * 0.31 - z * 0.27) * 0.5 + 0.5
    blend = 0.6 * n1 + 0.4 * n2

    r = 0.17 + 0.10 * blend
    g = 0.36 + 0.13 * blend
    b = 0.14 + 0.05 * (1.0 - blend)

    # Subtle sandy/earthy rim near pond
    if pond is not None:
        nx = (x - pond.x) / max(0.1, pond.rx)
        nz = (z - pond.z) / max(0.1, pond.rz)
        d = math.sqrt(nx * nx + nz * nz)
        if d < 1.38:
            t = max(0.0, min(1.0, (1.38 - d) / 0.45))
            r = r * (1.0 - t) + 0.44 * t
            g = g * (1.0 - t) + 0.39 * t
            b = b * (1.0 - t) + 0.25 * t

    # Slightly darker forest-floor tint near outer boundary
    edge = max(abs(x), abs(z)) / config.WORLD_HALF_SIZE
    if edge > 0.85:
        t = min(1.0, (edge - 0.85) / 0.15)
        r *= (1.0 - 0.18 * t)
        g *= (1.0 - 0.14 * t)
        b *= (1.0 - 0.10 * t)

    return r, g, b


def _compile_shadow_disc():
    """Pre-compiles a soft radial unit shadow disc on the XZ plane."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    segments = 18
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(0.02, 0.04, 0.02, 0.42)
    glVertex3f(0.0, 0.0, 0.0)
    glColor4f(0.02, 0.04, 0.02, 0.0)
    for i in range(segments + 1):
        a = 2.0 * math.pi * i / segments
        glVertex3f(math.cos(a), 0.0, math.sin(a))
    glEnd()
    glEndList()
    return dl


def _compile_terrain(pond):
    """Pre-compiles the organic meadow terrain + outer scenic hillside border."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)

    s = config.WORLD_HALF_SIZE
    grid = 36
    step = (2.0 * s) / grid

    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.05, 0.06, 0.04, 1.0])
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 8.0)

    # Playable meadow floor (y = 0 for crisp picking and ground contact)
    glBegin(GL_QUADS)
    glNormal3f(0.0, 1.0, 0.0)
    for ix in range(grid):
        x0 = -s + ix * step
        x1 = x0 + step
        for iz in range(grid):
            z0 = -s + iz * step
            z1 = z0 + step

            r00, g00, b00 = _meadow_color(x0, z0, pond)
            r10, g10, b10 = _meadow_color(x1, z0, pond)
            r11, g11, b11 = _meadow_color(x1, z1, pond)
            r01, g01, b01 = _meadow_color(x0, z1, pond)

            glColor3f(r00, g00, b00)
            glVertex3f(x0, 0.0, z0)
            glColor3f(r10, g10, b10)
            glVertex3f(x1, 0.0, z0)
            glColor3f(r11, g11, b11)
            glVertex3f(x1, 0.0, z1)
            glColor3f(r01, g01, b01)
            glVertex3f(x0, 0.0, z1)
    glEnd()

    # Outer rolling hillside skirt beyond the fence so the scene feels expansive
    outer_s = s + 28.0
    rings = 5
    segs = 48
    for r_idx in range(rings):
        t0 = r_idx / rings
        t1 = (r_idx + 1) / rings
        rad0 = s * 0.995 + (outer_s - s) * t0
        rad1 = s * 0.995 + (outer_s - s) * t1
        glBegin(GL_QUAD_STRIP)
        for j in range(segs + 1):
            ang = 2.0 * math.pi * j / segs
            ca, sa = math.cos(ang), math.sin(ang)
            # Square-to-circle blend around the fence
            scale_sq = 1.0 / max(abs(ca), abs(sa), 0.7071)
            p0x = ca * rad0 * (scale_sq * (1.0 - t0) + t0 * 1.25)
            p0z = sa * rad0 * (scale_sq * (1.0 - t0) + t0 * 1.25)
            p1x = ca * rad1 * (scale_sq * (1.0 - t1) + t1 * 1.25)
            p1z = sa * rad1 * (scale_sq * (1.0 - t1) + t1 * 1.25)

            h0 = (t0 ** 1.6) * (2.6 + 1.8 * math.sin(ang * 5.0) + 1.1 * math.cos(ang * 3.0))
            h1 = (t1 ** 1.6) * (2.6 + 1.8 * math.sin(ang * 5.0) + 1.1 * math.cos(ang * 3.0))

            glNormal3f(-ca * 0.25, 0.96, -sa * 0.25)
            glColor3f(0.14 + 0.04 * (1.0 - t0), 0.30 + 0.05 * (1.0 - t0), 0.13 + 0.03 * t0)
            glVertex3f(p0x, h0 - 0.03, p0z)
            glColor3f(0.12 + 0.04 * (1.0 - t1), 0.27 + 0.04 * (1.0 - t1), 0.14 + 0.04 * t1)
            glVertex3f(p1x, h1 - 0.03, p1z)
        glEnd()

    glEndList()
    return dl


def _compile_fence():
    """Pre-compiles wooden fence posts (.obj) and horizontal rails around the ecosystem boundary."""
    dl = glGenLists(1)
    post_mesh = _mesh_lib.get("fence_post")
    s = config.WORLD_HALF_SIZE
    spacing = 2.5

    glNewList(dl, GL_COMPILE)
    # Posts along all 4 sides
    n_steps = int((2.0 * s) / spacing)
    for i in range(n_steps + 1):
        p = -s + i * spacing
        for px, pz in [(p, -s), (p, s), (-s, p), (s, p)]:
            glPushMatrix()
            glTranslatef(px, 0.0, pz)
            post_mesh.draw()
            glPopMatrix()

    # Horizontal wooden rails connecting the posts
    glColor3f(0.49, 0.32, 0.18)
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.08, 0.06, 0.04, 1.0])
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 10.0)
    for rail_y in (0.45, 0.92):
        rails = [
            (0.0, rail_y, -s, s * 2.0, 0.11, 0.11),
            (0.0, rail_y, s, s * 2.0, 0.11, 0.11),
            (-s, rail_y, 0.0, 0.11, 0.11, s * 2.0),
            (s, rail_y, 0.0, 0.11, 0.11, s * 2.0),
        ]
        for wx, wy, wz, sx, sy, sz in rails:
            glPushMatrix()
            glTranslatef(wx, wy, wz)
            glScalef(sx, sy, sz)
            glutSolidCube(1.0)
            glPopMatrix()

    glEndList()
    return dl


def init_renderer(world):
    """Generates/loads all .obj meshes and compiles static scene display lists."""
    global _mesh_lib, _terrain_list, _fence_list, _shadow_list, _initialized
    if _initialized:
        return

    generate_meshes.ensure_all_meshes()
    _mesh_lib = MeshLibrary(MODELS_DIR)
    _mesh_lib.preload(ALL_MODEL_NAMES)

    _shadow_list = _compile_shadow_disc()
    _terrain_list = _compile_terrain(world.pond)
    _fence_list = _compile_fence()
    _initialized = True


def apply_lighting(world):
    """Updates sun direction, sky clear color, hemisphere fill light, and atmospheric fog."""
    # time_of_day in [0, 1): 0.0 sunrise, 0.25 midday, 0.5 sunset, 0.75 midnight
    angle = world.time_of_day * 2.0 * math.pi
    sun_height = math.sin(angle)
    sun_x = math.cos(angle) * 42.0
    sun_y = max(6.0, sun_height * 46.0)
    sun_z = 22.0

    day_factor = max(0.0, min(1.0, (sun_height + 0.15) / 0.85))
    sunset_factor = max(0.0, 1.0 - abs(sun_height - 0.12) * 3.2)

    # Sky color transitions: crisp daylight blue -> golden sunset -> deep twilight blue
    sky_r = 0.06 + 0.42 * day_factor + 0.34 * sunset_factor
    sky_g = 0.09 + 0.62 * day_factor + 0.14 * sunset_factor
    sky_b = 0.18 + 0.74 * day_factor - 0.12 * sunset_factor
    sky_r = max(0.04, min(0.95, sky_r))
    sky_g = max(0.06, min(0.95, sky_g))
    sky_b = max(0.12, min(0.98, sky_b))

    glClearColor(sky_r, sky_g, sky_b, 1.0)

    # Atmospheric fog smoothly blends distant hillside into the sky
    glEnable(GL_FOG)
    glFogi(GL_FOG_MODE, GL_LINEAR)
    glFogfv(GL_FOG_COLOR, [sky_r, sky_g, sky_b, 1.0])
    glFogf(GL_FOG_START, 52.0)
    glFogf(GL_FOG_END, 128.0)

    # Main Sun Light (GL_LIGHT0)
    sun_r = 0.40 + 0.60 * day_factor + 0.12 * sunset_factor
    sun_g = 0.42 + 0.54 * day_factor - 0.12 * sunset_factor
    sun_b = 0.55 + 0.34 * day_factor - 0.28 * sunset_factor
    amb = 0.22 + 0.20 * day_factor

    glLightfv(GL_LIGHT0, GL_POSITION, [sun_x, sun_y, sun_z, 0.0])  # directional sun
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [min(1.0, sun_r), min(1.0, sun_g), max(0.2, min(1.0, sun_b)), 1.0])
    glLightfv(GL_LIGHT0, GL_SPECULAR, [0.55 * day_factor + 0.15, 0.55 * day_factor + 0.15, 0.50 * day_factor + 0.2, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT, [amb * 0.92, amb * 0.96, amb * 1.05, 1.0])

    # Cool Sky Fill Light (GL_LIGHT1) from opposite side so shadows stay richly colored
    glEnable(GL_LIGHT1)
    glLightfv(GL_LIGHT1, GL_POSITION, [-25.0, 22.0, -28.0, 0.0])
    glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.22 * day_factor + 0.08, 0.28 * day_factor + 0.10, 0.38 * day_factor + 0.14, 1.0])
    glLightfv(GL_LIGHT1, GL_AMBIENT, [0.0, 0.0, 0.0, 1.0])


def _draw_shadow(x, z, rx, rz=None):
    if rz is None:
        rz = rx
    glPushMatrix()
    glTranslatef(x, 0.025, z)
    glScalef(rx, 1.0, rz)
    glCallList(_shadow_list)
    glPopMatrix()


def draw_ground_and_walls(world):
    """Draws the organic meadow terrain, perimeter fence (.obj), and shimmering water pond."""
    glCallList(_terrain_list)
    glCallList(_fence_list)

    # Scenic animated water pond
    if world.pond is not None:
        p = world.pond
        glPushMatrix()
        glTranslatef(p.x, 0.03, p.z)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Reflective water surface
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.85, 0.92, 1.0, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 90.0)
        segs = 32
        glBegin(GL_TRIANGLE_FAN)
        glNormal3f(0.0, 1.0, 0.0)
        shimmer = 0.04 * math.sin(world.elapsed_time * 2.4)
        glColor4f(0.10 + shimmer, 0.42 + shimmer, 0.56 + shimmer, 0.86)
        glVertex3f(0.0, 0.01, 0.0)
        glColor4f(0.18, 0.55, 0.64, 0.62)
        for i in range(segs + 1):
            a = 2.0 * math.pi * i / segs
            wobble = 1.0 + 0.03 * math.sin(a * 5.0 + world.elapsed_time * 1.8)
            glVertex3f(math.cos(a) * p.rx * wobble, 0.0, math.sin(a) * p.rz * wobble)
        glEnd()

        # Animated concentric water ripples
        glDisable(GL_LIGHTING)
        for k in range(2):
            phase = (world.elapsed_time * 0.35 + k * 0.5) % 1.0
            alpha = (1.0 - phase) * 0.35
            glColor4f(0.75, 0.92, 0.98, alpha)
            glBegin(GL_LINE_LOOP)
            for i in range(28):
                a = 2.0 * math.pi * i / 28
                glVertex3f(math.cos(a) * p.rx * 0.78 * phase, 0.03, math.sin(a) * p.rz * 0.78 * phase)
            glEnd()
        glEnable(GL_LIGHTING)
        glDisable(GL_BLEND)
        glPopMatrix()


def draw_grass_and_obstacles(world):
    """Draws swaying grass tufts, pine/oak trees, and mossy boulders from .obj meshes."""
    t = world.elapsed_time
    pine_mesh = _mesh_lib.get("pine_tree")
    oak_mesh = _mesh_lib.get("oak_tree")
    rock_mesh = _mesh_lib.get("rock")
    grass_mesh = _mesh_lib.get("grass_tuft")

    # Swaying decorative meadow grass tufts
    for g in world.grass_patches:
        sway = math.sin(t * 2.1 + g.sway_phase + g.x * 0.2) * 7.5
        glPushMatrix()
        glTranslatef(g.x, 0.0, g.z)
        glRotatef(g.rotation, 0.0, 1.0, 0.0)
        glRotatef(sway, 0.0, 0.0, 1.0)
        glScalef(g.scale, g.scale, g.scale)
        grass_mesh.draw()
        glPopMatrix()

    # Soft ground shadows for obstacles
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    for obs in world.obstacles:
        sh_r = obs.radius * (1.35 if obs.type == "tree" else 1.15)
        _draw_shadow(obs.x + 0.25, obs.z + 0.15, sh_r, sh_r * 0.92)
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)

    # Trees & boulders
    for obs in world.obstacles:
        glPushMatrix()
        glTranslatef(obs.x, 0.0, obs.z)
        glRotatef(obs.rotation, 0.0, 1.0, 0.0)

        if obs.type == "tree":
            # Gentle wind sway around tree base
            wind_x = math.sin(t * 1.45 + obs.sway_phase) * 2.2
            wind_z = math.cos(t * 1.15 + obs.sway_phase * 0.7) * 1.6
            glRotatef(wind_x, 0.0, 0.0, 1.0)
            glRotatef(wind_z, 1.0, 0.0, 0.0)
            s = obs.radius * 0.95
            glScalef(s, s * 1.05, s)
            if obs.variant == "pine":
                pine_mesh.draw()
            else:
                oak_mesh.draw()
        else:
            s = obs.radius * 0.92
            glScalef(s, s * 0.85, s * 0.95)
            rock_mesh.draw()

        glPopMatrix()


def draw_foods(world):
    """Draws animated leafy berry bushes (.obj) with gentle breeze sway and spawn pop-in."""
    bush_mesh = _mesh_lib.get("bush_food")
    t = world.elapsed_time

    # Soft shadows under berry bushes
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    for food in world.foods:
        s = food.radius * 1.65 * food.spawn_anim
        _draw_shadow(food.x + 0.08, food.z + 0.06, s, s)
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)

    for food in world.foods:
        # Smooth organic breathing / sway
        breathe = 1.0 + 0.05 * math.sin(t * 3.0 + food.bob_phase)
        sway = math.sin(t * 2.3 + food.bob_phase) * 4.0
        scale = (food.radius / 0.45) * food.spawn_anim * breathe

        glPushMatrix()
        glTranslatef(food.x, 0.0, food.z)
        glRotatef(food.rotation, 0.0, 1.0, 0.0)
        glRotatef(sway, 0.0, 0.0, 1.0)
        glScalef(scale, scale, scale)
        bush_mesh.draw()
        glPopMatrix()


def _draw_quadruped(agent, world):
    """
    Renders a single predator (wolf) or prey (deer) using 4 articulated .obj parts:
      body, head, 4 legs, and tail — animated by gait phase, sprint gallop, turn banking,
      head tracking, grazing dip, and predator pounce lunge.
    """
    is_pred = (agent.species == "predator")
    body_mesh = _mesh_lib.get("predator_body" if is_pred else "prey_body")
    head_mesh = _mesh_lib.get("predator_head" if is_pred else "prey_head")
    leg_mesh = _mesh_lib.get("predator_leg" if is_pred else "prey_leg")
    tail_mesh = _mesh_lib.get("predator_tail" if is_pred else "prey_tail")

    scale = (agent.radius * 1.22 if is_pred else agent.radius * 1.32) * agent.spawn_anim
    phase = agent.anim_phase

    # Gait cycle: bounding gallop when sprinting, smooth diagonal trot when cruising
    if agent.sprinting:
        fl_swing = math.sin(phase) * 44.0
        fr_swing = math.sin(phase + 0.35) * 44.0
        bl_swing = -math.sin(phase) * 44.0
        br_swing = -math.sin(phase + 0.35) * 44.0
        bob = abs(math.sin(phase)) * 0.16 * scale
        torso_pitch = math.cos(phase) * 9.5
    else:
        fl_swing = math.sin(phase) * 30.0
        br_swing = math.sin(phase) * 30.0
        fr_swing = -math.sin(phase) * 30.0
        bl_swing = -math.sin(phase) * 30.0
        bob = abs(math.sin(phase)) * 0.07 * scale
        torso_pitch = math.sin(phase * 2.0) * 2.5

    # Predator pounce lunge animation
    lunge_offset = 0.0
    if agent.attack_anim_timer > 0.0:
        lunge = math.sin(agent.attack_anim_timer * math.pi)
        lunge_offset = lunge * 0.42 * scale
        torso_pitch -= lunge * 16.0
        fl_swing += lunge * 35.0
        fr_swing += lunge * 35.0

    # Standing torso height so hooves/paws kiss y = 0
    stand_h = 0.72 * scale

    glPushMatrix()
    glTranslatef(agent.x, stand_h + bob, agent.z)
    # Face movement direction (+X at angle 0)
    glRotatef(-math.degrees(agent.angle), 0.0, 1.0, 0.0)
    # Lunge forward slightly during capture
    if lunge_offset > 0.0:
        glTranslatef(lunge_offset, 0.0, 0.0)
    # Natural banking/lean into turns & gait pitch
    glRotatef(agent.turn_rate * 13.0, 1.0, 0.0, 0.0)
    glRotatef(torso_pitch, 0.0, 0.0, 1.0)
    glScalef(scale, scale, scale)

    # 1. Torso (.obj)
    body_mesh.draw()

    # 2. Head + Neck (.obj) with target-tracking yaw and grazing/stalking pitch
    neck_pos = (0.62, 0.14, 0.0) if is_pred else (0.50, 0.13, 0.0)
    glPushMatrix()
    glTranslatef(*neck_pos)
    glRotatef(-math.degrees(agent.head_yaw), 0.0, 1.0, 0.0)
    glRotatef(math.degrees(agent.head_pitch), 0.0, 0.0, 1.0)
    head_mesh.draw()
    glPopMatrix()

    # 3. Four articulated Legs (.obj)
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

    for (lx, ly, lz), swing_deg in leg_mounts:
        glPushMatrix()
        glTranslatef(lx, ly, lz)
        glRotatef(swing_deg, 0.0, 0.0, 1.0)
        leg_mesh.draw()
        glPopMatrix()

    # 4. Expressive Tail (.obj)
    tail_pos = (-0.68, 0.07, 0.0) if is_pred else (-0.58, 0.07, 0.0)
    tail_wag = math.sin(phase * 1.4 + agent.id) * (24.0 if agent.sprinting else 14.0)
    tail_lift = (18.0 if agent.sprinting else 4.0) if is_pred else (28.0 if agent.perception["nearest_predator"] else 6.0)
    glPushMatrix()
    glTranslatef(*tail_pos)
    glRotatef(tail_wag, 0.0, 1.0, 0.0)
    glRotatef(-tail_lift, 0.0, 0.0, 1.0)
    tail_mesh.draw()
    glPopMatrix()

    glPopMatrix()

    # Selection ring on the ground
    if world.selected_agent is agent:
        glDisable(GL_LIGHTING)
        pulse = 1.0 + 0.08 * math.sin(world.elapsed_time * 5.0)
        r = agent.radius * 1.85 * pulse
        glColor3f(1.0, 0.95, 0.25)
        glLineWidth(2.4)
        glBegin(GL_LINE_LOOP)
        for i in range(32):
            a = 2.0 * math.pi * i / 32
            glVertex3f(agent.x + math.cos(a) * r, 0.06, agent.z + math.sin(a) * r)
        glEnd()
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)


def _draw_energy_bars(world):
    """Draws clean floating 3D energy bars above agents (toggleable with H)."""
    if not world.show_health_bars:
        return

    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # Extract camera right/up/forward vectors from modelview matrix for crisp billboarding
    mv = glGetDoublev(GL_MODELVIEW_MATRIX)
    rx, ry, rz = mv[0][0], mv[1][0], mv[2][0]
    ux, uy, uz = mv[0][1], mv[1][1], mv[2][1]
    fx, fy, fz = mv[0][2], mv[1][2], mv[2][2]

    for agent in world.all_agents():
        is_sel = (world.selected_agent is agent)
        frac = max(0.0, min(1.0, agent.energy / config.MAX_ENERGY))
        w = 1.02 if is_sel else 0.78
        h = 0.13 if is_sel else 0.10
        cy = (agent.radius * 2.15) if agent.species == "predator" else (agent.radius * 2.45)

        cx, cz = agent.x, agent.z
        hw = w * 0.5
        hh = h * 0.5

        def _quad(x0_f, x1_f, y_pad, z_bias, col):
            glColor4f(*col)
            l = -hw + w * x0_f
            r = -hw + w * x1_f
            b = -hh + y_pad
            t = hh - y_pad
            bx, by, bz = cx + fx * z_bias, cy + fy * z_bias, cz + fz * z_bias
            glBegin(GL_QUADS)
            glVertex3f(bx + rx * l + ux * b, by + ry * l + uy * b, bz + rz * l + uz * b)
            glVertex3f(bx + rx * r + ux * b, by + ry * r + uy * b, bz + rz * r + uz * b)
            glVertex3f(bx + rx * r + ux * t, by + ry * r + uy * t, bz + rz * r + uz * t)
            glVertex3f(bx + rx * l + ux * t, by + ry * l + uy * t, bz + rz * l + uz * t)
            glEnd()

        # Dark backing
        _quad(0.0, 1.0, 0.0, 0.0, (0.05, 0.06, 0.08, 0.78))
        # Energy fill color (green -> gold -> crimson), offset slightly toward camera to avoid Z-fighting
        if frac > 0.5:
            col = (0.25 + (1.0 - frac) * 1.5, 0.92, 0.30, 0.96)
        else:
            col = (0.96, frac * 1.7, 0.18, 0.96)
        _quad(0.03, 0.03 + 0.94 * frac, 0.015, 0.04, col)

    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def draw_agents(world):
    """Draws contact shadows, articulated .obj animals, and optional energy bars."""
    # Ground contact shadows first
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)
    for agent in world.all_agents():
        s = agent.radius * 1.35 * agent.spawn_anim
        glPushMatrix()
        glTranslatef(agent.x, 0.028, agent.z)
        glRotatef(-math.degrees(agent.angle), 0.0, 1.0, 0.0)
        glScalef(s * 1.25, 1.0, s * 0.72)
        glCallList(_shadow_list)
        glPopMatrix()
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)

    # Articulated .obj quadrupeds
    for agent in world.all_agents():
        _draw_quadruped(agent, world)

    _draw_energy_bars(world)


def draw_particles(world):
    """Renders 3D dust puffs, grazing sparkles, capture bursts, and birth particles."""
    if not world.particles:
        return

    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)

    for pt in world.particles:
        alpha = max(0.0, min(1.0, pt.life / pt.max_life))
        sz = pt.size * (0.5 + 0.5 * alpha)
        glColor4f(pt.color[0], pt.color[1], pt.color[2], alpha * 0.88)
        glPushMatrix()
        glTranslatef(pt.x, pt.y, pt.z)
        glutSolidCube(sz)
        glPopMatrix()

    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def draw_world(world):
    if not _initialized:
        init_renderer(world)

    draw_ground_and_walls(world)
    draw_grass_and_obstacles(world)
    draw_foods(world)
    draw_agents(world)
    draw_particles(world)
