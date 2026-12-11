# perception_and_ui.py — Perception, Energy/Food Loop, 3D Ground Overlays & 2D HUD
# Uses strictly OpenGL/GLU/GLUT calls present in 3D_OpenGL_Intro.py.
import math
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import config
import renderer
from rl_brain import ACTION_NAMES


def _in_vision_cone(agent, tx, tz):
    """Checks if point (tx, tz) is inside the agent's vision radius and field-of-view angle."""
    dx = tx - agent.x
    dz = tz - agent.z
    dist = math.hypot(dx, dz)
    if dist > agent.vision_range or dist < 0.0001:
        return None
    angle_to_target = math.atan2(dz, dx)
    diff = (angle_to_target - agent.angle + math.pi) % (2 * math.pi) - math.pi
    if abs(diff) <= agent.vision_angle * 0.5:
        return dist
    return None


def update_perception(world):
    """Update what each living animal currently sees inside its vision cone."""
    limit = config.WORLD_HALF_SIZE - 2.5

    for agent in world.all_agents():
        if not agent.alive:
            continue

        nearest_pred, best_pred_d = None, float("inf")
        nearest_prey, best_prey_d = None, float("inf")
        nearest_food, best_food_d = None, float("inf")
        obstacle_ahead = False

        for pred in world.predators:
            if not pred.alive or pred.id == agent.id:
                continue
            d = _in_vision_cone(agent, pred.x, pred.z)
            if d is not None and d < best_pred_d:
                best_pred_d, nearest_pred = d, pred

        for prey in world.prey:
            if not prey.alive or prey.id == agent.id:
                continue
            d = _in_vision_cone(agent, prey.x, prey.z)
            if d is not None and d < best_prey_d:
                best_prey_d, nearest_prey = d, prey

        if agent.species == "prey":
            for food in world.foods:
                if not food.alive:
                    continue
                d = _in_vision_cone(agent, food.x, food.z)
                if d is not None and d < best_food_d:
                    best_food_d, nearest_food = d, food

        look_x = agent.x + math.cos(agent.angle) * 2.6
        look_z = agent.z + math.sin(agent.angle) * 2.6
        wall_ahead = abs(look_x) > limit or abs(look_z) > limit
        for obs in world.obstacles:
            if math.hypot(look_x - obs.x, look_z - obs.z) < obs.radius + agent.radius + 0.2:
                obstacle_ahead = True
                break

        agent.perception = {
            "nearest_predator": nearest_pred,
            "nearest_prey": nearest_prey,
            "nearest_food": nearest_food,
            "obstacle_ahead": obstacle_ahead,
            "wall_ahead": wall_ahead,
        }


def update_food_and_energy(world, dt):
    """Drain energy, animate food pop-in, let prey eat food, handle starvation, and respawn food."""
    for food in world.foods:
        if food.spawn_anim < 1.0:
            food.spawn_anim = min(1.0, food.spawn_anim + dt * 2.8)

    for agent in world.all_agents():
        if not agent.alive:
            continue
        drain = config.ENERGY_DRAIN_PER_SEC + (config.SPRINT_ENERGY_EXTRA if agent.sprinting else 0.0)
        agent.energy -= drain * dt
        if agent.energy <= 0.0:
            agent.energy = 0.0
            agent.alive = False
            agent.step_reward -= 50.0
            world.total_starvations += 1
            world.spawn_particles(
                agent.x, 0.5, agent.z,
                color=(0.74, 0.74, 0.80),
                count=8, speed=1.4, life=0.75, size=0.14,
            )

    for prey in world.prey:
        if not prey.alive:
            continue
        for food in world.foods:
            if not food.alive:
                continue
            if math.hypot(prey.x - food.x, prey.z - food.z) < (prey.radius + food.radius + 0.15):
                food.alive = False
                food.remain = False
                prey.energy = min(config.MAX_ENERGY, prey.energy + food.energy_value)
                prey.step_reward += 45.0
                prey.eat_anim_timer = 1.0
                prey.food_eaten += 1
                world.total_food_eaten += 1
                world.spawn_particles(
                    food.x, 0.45, food.z,
                    color=(0.98, 0.84, 0.22),
                    count=10, speed=2.2, life=0.65, size=0.12,
                )
                break

    world.foods = [f for f in world.foods if f.alive]

    world.food_spawn_timer += dt
    if world.food_spawn_timer >= config.FOOD_SPAWN_INTERVAL:
        world.food_spawn_timer = 0.0
        if len(world.foods) < config.MAX_FOOD:
            world.spawn_food_random()


# ---------------------------------------------------------------------------
# 3D Ground Overlays (drawn with GL_TRIANGLES & GL_QUADS, blended in Python)
# ---------------------------------------------------------------------------
def _blend_rgb(base, tint, alpha):
    inv = 1.0 - alpha
    return (
        base[0] * inv + tint[0] * alpha,
        base[1] * inv + tint[1] * alpha,
        base[2] * inv + tint[2] * alpha,
    )


def _draw_ground_ribbon(x0, z0, x1, z1, y, half_w, col):
    dx, dz = x1 - x0, z1 - z0
    l = math.hypot(dx, dz)
    if l < 1e-5:
        return
    nx, nz = -dz / l * half_w, dx / l * half_w
    glColor3f(*col)
    glVertex3f(x0 - nx, y, z0 - nz)
    glVertex3f(x0 + nx, y, z0 + nz)
    glVertex3f(x1 + nx, y, z1 + nz)
    glVertex3f(x1 - nx, y, z1 - nz)


def draw_vision_and_trails(world, lighting):
    """Draw sleek vision-cone wedges, movement trails, selection ring, and target sightlines."""
    glBegin(GL_QUADS)
    for agent in world.all_agents():
        is_sel = (world.selected_agent is agent)

        # 1. Vision cone perimeter wedge (two side rays + curved front arc — never occludes pond!)
        if world.show_vision or is_sel:
            col = (1.0, 0.32, 0.22) if agent.species == "predator" else (0.35, 0.96, 0.56)
            if not is_sel:
                # Subtle softer tint for unselected agents
                col = (col[0] * 0.80, col[1] * 0.82, col[2] * 0.80)
            hw = 0.08 if is_sel else 0.045
            half_fov = agent.vision_angle * 0.5
            r = agent.vision_range
            a_left = agent.angle - half_fov
            a_right = agent.angle + half_fov

            # Left & right FOV boundary beams
            _draw_ground_ribbon(agent.x, agent.z, agent.x + math.cos(a_left) * r, agent.z + math.sin(a_left) * r, 0.045, hw, col)
            _draw_ground_ribbon(agent.x, agent.z, agent.x + math.cos(a_right) * r, agent.z + math.sin(a_right) * r, 0.045, hw, col)

            # Curved front FOV arc
            steps = 8 if is_sel else 6
            for i in range(steps):
                a0 = a_left + (agent.vision_angle * i / steps)
                a1 = a_left + (agent.vision_angle * (i + 1) / steps)
                _draw_ground_ribbon(
                    agent.x + math.cos(a0) * r, agent.z + math.sin(a0) * r,
                    agent.x + math.cos(a1) * r, agent.z + math.sin(a1) * r,
                    0.045, hw, col,
                )

        # 2. Movement trail (smooth ribbon quads)
        if (world.show_trails or is_sel) and len(agent.trail) > 1:
            pts = list(agent.trail)
            step = 1 if is_sel else 2
            sub_pts = pts[::step]
            if sub_pts[-1] != pts[-1]:
                sub_pts.append(pts[-1])
            n = len(sub_pts)
            tint = (1.0, 0.34, 0.22) if agent.species == "predator" else (0.30, 0.92, 1.0)
            base_c = renderer.meadow_color(agent.x, agent.z, world.pond, lighting)
            hw = 0.085 if is_sel else 0.045
            for i in range(n - 1):
                fade = (i + 1) / n
                col = _blend_rgb(base_c, tint, (0.92 if is_sel else 0.55) * fade)
                _draw_ground_ribbon(sub_pts[i][0], sub_pts[i][1], sub_pts[i + 1][0], sub_pts[i + 1][1], 0.05, hw, col)

        # 3. Pulsing selection ring + live target sightline
        if is_sel:
            pulse = 1.0 + 0.08 * math.sin(world.elapsed_time * 5.0)
            r_in = agent.radius * 1.72 * pulse
            r_out = agent.radius * 1.92 * pulse
            glColor3f(1.0, 0.95, 0.22)
            segs = 20
            for i in range(segs):
                a0 = 2.0 * math.pi * i / segs
                a1 = 2.0 * math.pi * (i + 1) / segs
                c0, s0 = math.cos(a0), math.sin(a0)
                c1, s1 = math.cos(a1), math.sin(a1)
                glVertex3f(agent.x + c0 * r_in, 0.06, agent.z + s0 * r_in)
                glVertex3f(agent.x + c0 * r_out, 0.06, agent.z + s0 * r_out)
                glVertex3f(agent.x + c1 * r_out, 0.06, agent.z + s1 * r_out)
                glVertex3f(agent.x + c1 * r_in, 0.06, agent.z + s1 * r_in)

            p = agent.perception
            if agent.species == "predator" and p["nearest_prey"]:
                t = p["nearest_prey"]
                _draw_ground_ribbon(agent.x, agent.z, t.x, t.z, 0.07, 0.07, (1.0, 0.25, 0.15))
            elif agent.species == "prey":
                if p["nearest_predator"]:
                    t = p["nearest_predator"]
                    _draw_ground_ribbon(agent.x, agent.z, t.x, t.z, 0.07, 0.07, (1.0, 0.35, 0.20))
                if p["nearest_food"]:
                    f = p["nearest_food"]
                    _draw_ground_ribbon(agent.x, agent.z, f.x, f.z, 0.07, 0.07, (1.0, 0.88, 0.22))
    glEnd()


# ---------------------------------------------------------------------------
# 2D HUD Dashboard (Strictly gluOrtho2D + GL_QUADS + GLUT_BITMAP_HELVETICA_18)
# ---------------------------------------------------------------------------
def _draw_text(x, y, text, color=(1.0, 1.0, 1.0)):
    glColor3f(*color)
    glRasterPos2f(x, y)
    for ch in text:
        glutBitmapCharacter(GLUT_BITMAP_HELVETICA_18, ord(ch))


def _draw_rect(x, y, w, h, color):
    glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex3f(x, y, 0.0)
    glVertex3f(x + w, y, 0.0)
    glVertex3f(x + w, y + h, 0.0)
    glVertex3f(x, y + h, 0.0)
    glEnd()


def _draw_panel(x, y, w, h, bg=(0.07, 0.10, 0.14), border=(0.38, 0.62, 0.50)):
    _draw_rect(x - 1.5, y - 1.5, w + 3.0, h + 3.0, border)
    _draw_rect(x, y, w, h, bg)


def _draw_2d_segment(x0, y0, x1, y1, thickness, color):
    dx, dy = x1 - x0, y1 - y0
    l = math.hypot(dx, dy)
    if l < 1e-4:
        return
    nx, ny = -dy / l * (thickness * 0.5), dx / l * (thickness * 0.5)
    glColor3f(*color)
    glVertex3f(x0 - nx, y0 - ny, 0.0)
    glVertex3f(x0 + nx, y0 + ny, 0.0)
    glVertex3f(x1 + nx, y1 + ny, 0.0)
    glVertex3f(x1 - nx, y1 - ny, 0.0)


def _draw_mini_graph(x, y, w, h, series_list, title, y_min=None, y_max=None):
    _draw_panel(x, y, w, h)
    _draw_text(x + 8, y + h - 22, title, (0.88, 0.96, 0.90))

    gx, gy = x + 10, y + 10
    gw, gh = w - 20, h - 38
    _draw_rect(gx, gy, gw, gh, (0.04, 0.06, 0.09))

    all_vals = []
    for _, values, _ in series_list:
        all_vals.extend(values)
    if len(all_vals) < 2:
        return

    lo = min(all_vals) if y_min is None else y_min
    hi = max(all_vals) if y_max is None else y_max
    if hi - lo < 1e-4:
        hi = lo + 1.0

    glBegin(GL_QUADS)
    if lo < 0.0 < hi:
        zy = gy + ((0.0 - lo) / (hi - lo)) * gh
        _draw_2d_segment(gx, zy, gx + gw, zy, 1.0, (0.25, 0.30, 0.35))

    for _, values, color in series_list:
        n = len(values)
        if n < 2:
            continue
        for i in range(n - 1):
            px0 = gx + (i / (n - 1)) * gw
            py0 = gy + max(0.0, min(1.0, (values[i] - lo) / (hi - lo))) * gh
            px1 = gx + ((i + 1) / (n - 1)) * gw
            py1 = gy + max(0.0, min(1.0, (values[i + 1] - lo) / (hi - lo))) * gh
            _draw_2d_segment(px0, py0, px1, py1, 2.2, color)
    glEnd()


def draw_dashboard(world, rl_system, win_w, win_h):
    """Draws 2D ecosystem stats, RL Q-learning monitor, live graphs, and selected agent inspector."""
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, win_w, 0, win_h)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    avg_pred_e = sum(p.energy for p in world.predators) / max(1, len(world.predators))
    avg_prey_e = sum(p.energy for p in world.prey) / max(1, len(world.prey))

    # --- Top-Left: Ecosystem Overview Panel ---
    pw, ph = 605, 132
    px, py = 10, win_h - ph - 10
    _draw_panel(px, py, pw, ph)

    status = "PAUSED" if world.paused else "RUNNING"
    _draw_text(px + 10, py + ph - 24, f"ECOSYSTEM | {status} | {world.sim_speed:.1f}x | {world.elapsed_time:.1f}s | Gen {world.max_generation}", (0.96, 0.99, 0.90))
    _draw_text(px + 10, py + ph - 48, f"Wolves: {len(world.predators)} (E:{avg_pred_e:.0f}) | Deer: {len(world.prey)} (E:{avg_prey_e:.0f}) | Bushes: {len(world.foods)}", (0.90, 0.96, 1.0))
    _draw_text(px + 10, py + ph - 72, f"Captures: {world.total_captures} | Eaten: {world.total_food_eaten} | Births: {world.total_births} | Starved: {world.total_starvations}", (0.82, 0.95, 0.84))
    _draw_text(px + 10, py + ph - 96, f"Spawn[1-3]+RClick: {world.spawn_mode.upper()} | Follow[F]:{'ON' if world.follow_selected else 'OFF'} | Day[L]:{'ON' if world.day_cycle_enabled else 'OFF'}", (1.0, 0.90, 0.50))
    _draw_text(px + 10, py + ph - 120, "[Space]Pause [+/-]Spd [WASD/Arrows]Cam [V/T/H]UI [R]Reset [K]RL", (0.74, 0.84, 0.88))

    # --- Top-Right: RL Q-Learning Monitor ---
    rw, rh = 365, 148
    rx, ry = win_w - rw - 10, win_h - rh - 10
    _draw_panel(rx, ry, rw, rh, border=(0.42, 0.68, 0.88))

    eps_p = rl_system.predator_policy.epsilon * 100.0
    eps_r = rl_system.prey_policy.epsilon * 100.0
    _draw_text(rx + 10, ry + rh - 24, f"RL Q-LEARNING (eps {eps_p:.0f}% / {eps_r:.0f}%)", (0.55, 0.88, 1.0))
    _draw_text(rx + 10, ry + rh - 48, f"Updates: Pred {rl_system.predator_policy.total_updates} | Prey {rl_system.prey_policy.total_updates}", (0.90, 0.94, 0.96))

    p_front = rl_system.predator_policy.best_action_name(("front", False))
    p_left = rl_system.predator_policy.best_action_name(("left", False))
    r_threat = rl_system.prey_policy.best_action_name(("front", "none", False))
    r_food = rl_system.prey_policy.best_action_name(("none", "front", False))
    _draw_text(rx + 10, ry + rh - 74, f"Wolf [Prey Front]: {p_front}", (1.0, 0.66, 0.52))
    _draw_text(rx + 10, ry + rh - 96, f"Wolf [Prey Left]:  {p_left}", (1.0, 0.66, 0.52))
    _draw_text(rx + 10, ry + rh - 118, f"Deer [Wolf Front]: {r_threat}", (0.52, 0.96, 0.72))
    _draw_text(rx + 10, ry + rh - 140, f"Deer [Food Front]: {r_food}", (0.52, 0.96, 0.72))

    # --- Bottom-Right: Population & RL Reward Charts ---
    gw, gh = 285, 102
    gx = win_w - gw - 10
    preds = [p[0] for p in world.pop_history]
    preys = [p[1] for p in world.pop_history]
    foods = [p[2] for p in world.pop_history]
    _draw_mini_graph(
        gx, 10, gw, gh,
        [
            ("Pred", preds, (1.0, 0.35, 0.25)),
            ("Prey", preys, (0.35, 0.88, 1.0)),
            ("Food", foods, (0.35, 0.92, 0.42)),
        ],
        "POPULATION (R:W B:D G:F)",
        y_min=0.0,
    )
    _draw_mini_graph(
        gx, 10 + gh + 10, gw, gh - 4,
        [
            ("Pred R", list(rl_system.predator_policy.reward_history), (1.0, 0.45, 0.30)),
            ("Prey R", list(rl_system.prey_policy.reward_history), (0.45, 0.95, 0.75)),
        ],
        "RL REWARD TREND",
    )

    # --- Bottom-Left: Selected Agent Inspector ---
    if world.selected_agent:
        a = world.selected_agent
        iw, ih = 510, 108
        ix, iy = 10, 10
        border = (1.0, 0.42, 0.30) if a.species == "predator" else (0.35, 0.92, 0.85)
        _draw_panel(ix, iy, iw, ih, border=border)

        sp = "WOLF" if a.species == "predator" else "DEER"
        col = (1.0, 0.60, 0.42) if a.species == "predator" else (0.48, 0.95, 1.0)
        act_name = ACTION_NAMES.get(a.last_action, str(a.last_action))
        extra = f"Captures:{a.captures}" if a.species == "predator" else f"Eaten:{a.food_eaten}"

        _draw_text(ix + 10, iy + ih - 24, f"INSPECT: {sp} #{a.id} (Gen {a.generation}) | {a.behavior_state}", col)
        _draw_text(ix + 10, iy + ih - 50, f"Action: {act_name} | Energy: {a.energy:.0f}/100 | Spd: {a.speed:.1f} | {extra}", (1.0, 0.94, 0.48))
        _draw_text(ix + 10, iy + ih - 76, f"RL State: {a.last_state}", (0.86, 0.94, 0.98))
        _draw_text(ix + 10, iy + ih - 98, "Press [F] to Follow | Left-Click empty ground to deselect", (0.70, 0.82, 0.86))

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
