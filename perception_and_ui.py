# perception_and_ui.py — Perception, Energy/Food Loop, 3D Overlays & Live RL/Population HUD
import math
from OpenGL.GL import *
from OpenGL.GLUT import *
import config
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

        # Check if an obstacle or boundary wall is directly ahead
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
    # Animate newly spawned food bushes
    for food in world.foods:
        if food.spawn_anim < 1.0:
            food.spawn_anim = min(1.0, food.spawn_anim + dt * 2.8)

    # Drain energy & check starvation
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
                color=(0.72, 0.72, 0.78),
                count=10, speed=1.4, life=0.8, size=0.14,
            )

    # Prey eating food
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
                    count=12, speed=2.2, life=0.65, size=0.12,
                )
                break

    world.foods = [f for f in world.foods if f.alive]

    # Periodic food spawning
    world.food_spawn_timer += dt
    if world.food_spawn_timer >= config.FOOD_SPAWN_INTERVAL:
        world.food_spawn_timer = 0.0
        if len(world.foods) < config.MAX_FOOD:
            world.spawn_food_random()


def draw_vision_and_trails(world):
    """Draw vision cones, movement trails, and target sightlines in 3D space."""
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)

    for agent in world.all_agents():
        is_selected = (world.selected_agent is agent)

        # Movement trail
        if (world.show_trails or is_selected) and len(agent.trail) > 1:
            glLineWidth(2.4 if is_selected else 1.2)
            glBegin(GL_LINE_STRIP)
            n = len(agent.trail)
            for idx, (tx, tz) in enumerate(agent.trail):
                fade = (idx + 1) / n
                alpha = (0.85 if is_selected else 0.34) * fade
                if agent.species == "predator":
                    glColor4f(1.0, 0.34, 0.24, alpha)
                else:
                    glColor4f(0.32, 0.90, 1.0, alpha)
                glVertex3f(tx, 0.10, tz)
            glEnd()
            glLineWidth(1.0)

        # Vision cone
        if world.show_vision or is_selected:
            alpha = 0.26 if is_selected else 0.09
            if agent.species == "predator":
                glColor4f(1.0, 0.25, 0.18, alpha)
            else:
                glColor4f(0.24, 0.92, 0.48, alpha)

            half_fov = agent.vision_angle * 0.5
            steps = 16
            glBegin(GL_TRIANGLE_FAN)
            glVertex3f(agent.x, 0.06, agent.z)
            for i in range(steps + 1):
                a = agent.angle - half_fov + (agent.vision_angle * i / steps)
                vx = agent.x + math.cos(a) * agent.vision_range
                vz = agent.z + math.sin(a) * agent.vision_range
                glVertex3f(vx, 0.06, vz)
            glEnd()

        # Sightline from selected agent to what it currently perceives
        if is_selected:
            p = agent.perception
            glLineWidth(2.0)
            if agent.species == "predator" and p["nearest_prey"]:
                t = p["nearest_prey"]
                glColor4f(1.0, 0.25, 0.15, 0.85)
                glBegin(GL_LINES)
                glVertex3f(agent.x, 0.65, agent.z)
                glVertex3f(t.x, 0.65, t.z)
                glEnd()
            elif agent.species == "prey":
                if p["nearest_predator"]:
                    t = p["nearest_predator"]
                    glColor4f(1.0, 0.35, 0.20, 0.85)
                    glBegin(GL_LINES)
                    glVertex3f(agent.x, 0.65, agent.z)
                    glVertex3f(t.x, 0.65, t.z)
                    glEnd()
                if p["nearest_food"]:
                    f = p["nearest_food"]
                    glColor4f(1.0, 0.88, 0.22, 0.85)
                    glBegin(GL_LINES)
                    glVertex3f(agent.x, 0.55, agent.z)
                    glVertex3f(f.x, 0.40, f.z)
                    glEnd()
            glLineWidth(1.0)

    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def _draw_text(x, y, text, font=GLUT_BITMAP_HELVETICA_12):
    glRasterPos2f(x, y)
    for ch in text:
        glutBitmapCharacter(font, ord(ch))


def _draw_panel(x, y, w, h, bg=(0.05, 0.08, 0.11, 0.72), border=(0.35, 0.55, 0.45, 0.55)):
    glColor4f(*bg)
    glBegin(GL_QUADS)
    glVertex2f(x, y)
    glVertex2f(x + w, y)
    glVertex2f(x + w, y + h)
    glVertex2f(x, y + h)
    glEnd()

    glColor4f(*border)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x, y)
    glVertex2f(x + w, y)
    glVertex2f(x + w, y + h)
    glVertex2f(x, y + h)
    glEnd()


def _draw_mini_graph(x, y, w, h, series_list, title, y_min=None, y_max=None):
    """Draws a multi-line live chart inside a 2D HUD panel."""
    _draw_panel(x, y, w, h)
    glColor3f(0.88, 0.94, 0.90)
    _draw_text(x + 8, y + h - 16, title, GLUT_BITMAP_HELVETICA_12)

    gx, gy = x + 10, y + 12
    gw, gh = w - 20, h - 36

    # Subtle baseline box
    glColor4f(1.0, 1.0, 1.0, 0.12)
    glBegin(GL_LINE_LOOP)
    glVertex2f(gx, gy)
    glVertex2f(gx + gw, gy)
    glVertex2f(gx + gw, gy + gh)
    glVertex2f(gx, gy + gh)
    glEnd()

    all_vals = []
    for _, values, _ in series_list:
        all_vals.extend(values)
    if len(all_vals) < 2:
        return

    lo = min(all_vals) if y_min is None else y_min
    hi = max(all_vals) if y_max is None else y_max
    if hi - lo < 1e-4:
        hi = lo + 1.0

    # Zero axis line if range spans zero
    if lo < 0.0 < hi:
        zy = gy + ((0.0 - lo) / (hi - lo)) * gh
        glColor4f(1.0, 1.0, 1.0, 0.22)
        glBegin(GL_LINES)
        glVertex2f(gx, zy)
        glVertex2f(gx + gw, zy)
        glEnd()

    glLineWidth(1.8)
    legend_x = x + w - 10
    for label, values, color in reversed(series_list):
        if len(values) >= 2:
            glColor3f(*color)
            glBegin(GL_LINE_STRIP)
            n = len(values)
            for i, val in enumerate(values):
                px = gx + (i / max(1, n - 1)) * gw
                py = gy + max(0.0, min(1.0, (val - lo) / (hi - lo))) * gh
                glVertex2f(px, py)
            glEnd()
        legend_x -= (len(label) * 7 + 12)
        glColor3f(*color)
        _draw_text(legend_x, y + h - 16, label, GLUT_BITMAP_HELVETICA_10)
    glLineWidth(1.0)


def draw_dashboard(world, rl_system, win_w, win_h):
    """Draw 2D stats overlay, RL learning monitor, population graph, and selected agent inspector."""
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_FOG)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, win_w, 0, win_h, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    avg_pred_e = sum(p.energy for p in world.predators) / max(1, len(world.predators))
    avg_prey_e = sum(p.energy for p in world.prey) / max(1, len(world.prey))

    # --- Top-Left: Ecosystem Overview Panel ---
    panel_w = min(690, win_w - 370) if win_w >= 960 else min(690, win_w - 24)
    panel_h = 136
    px, py = 12, win_h - panel_h - 12
    _draw_panel(px, py, panel_w, panel_h)

    status_str = "PAUSED" if world.paused else "RUNNING"
    day_str = "ON" if world.day_cycle_enabled else "FIXED"
    header = f"ARTIFICIAL ECOSYSTEM  |  {status_str}  |  Speed: {world.sim_speed:.1f}x  |  Time: {world.elapsed_time:.1f}s  |  Gen {world.max_generation}"
    glColor3f(0.95, 0.98, 0.90)
    _draw_text(px + 12, py + panel_h - 22, header, GLUT_BITMAP_HELVETICA_18)

    lines = [
        (f"Predators (Wolves): {len(world.predators):2d} (Avg E: {avg_pred_e:4.0f})   |   Prey (Deer): {len(world.prey):2d} (Avg E: {avg_prey_e:4.0f})   |   Berry Bushes: {len(world.foods):2d}", (0.92, 0.96, 1.0)),
        (f"Captures: {world.total_captures}   |   Food Eaten: {world.total_food_eaten}   |   Births: {world.total_births}   |   Starved: {world.total_starvations}", (0.86, 0.94, 0.84)),
        (f"Right-Click Spawn [1:Food  2:Prey  3:Predator]: {world.spawn_mode.upper()}   |   Day Cycle [L]: {day_str}   |   Follow [F]: {'ON' if world.follow_selected else 'OFF'}", (1.0, 0.90, 0.55)),
        ("Controls: [Space] Pause | [+/-] Speed | [Q/E] Orbit | [W/S] Tilt | [Drag] Pan | [Scroll] Zoom | [Left-Click] Inspect", (0.76, 0.84, 0.88)),
        ("Toggles: [V] Vision | [T] Trails | [H] Energy Bars | [R] Reset World (Keep RL) | [K] Reset RL Brains | [Esc] Quit", (0.72, 0.80, 0.84)),
    ]
    ty = py + panel_h - 44
    for text, col in lines:
        glColor3f(*col)
        _draw_text(px + 12, ty, text, GLUT_BITMAP_HELVETICA_12)
        ty -= 18

    # --- Top-Right: Live RL Brain & Policy Convergence Panel ---
    if win_w >= 960:
        rl_w = 340
        rl_h = 152
        rx = win_w - rl_w - 12
        ry = win_h - rl_h - 12
        _draw_panel(rx, ry, rl_w, rl_h, border=(0.45, 0.65, 0.85, 0.60))

        glColor3f(0.55, 0.88, 1.0)
        _draw_text(rx + 10, ry + rl_h - 20, "RL Q-LEARNING MONITOR", GLUT_BITMAP_HELVETICA_12)

        eps_p = rl_system.predator_policy.epsilon * 100.0
        eps_r = rl_system.prey_policy.epsilon * 100.0
        glColor3f(0.92, 0.94, 0.96)
        _draw_text(
            rx + 10, ry + rl_h - 38,
            f"Updates: Pred {rl_system.predator_policy.total_updates} | Prey {rl_system.prey_policy.total_updates}",
            GLUT_BITMAP_HELVETICA_12,
        )
        _draw_text(
            rx + 10, ry + rl_h - 55,
            f"Explore (eps): Pred {eps_p:.1f}% | Prey {eps_r:.1f}%",
            GLUT_BITMAP_HELVETICA_12,
        )

        # Learned Policy readout
        summary = rl_system.get_learned_policy_summary()
        sy = ry + rl_h - 76
        for idx, line in enumerate(summary):
            glColor3f(1.0, 0.68, 0.55) if idx < 2 else glColor3f(0.55, 0.95, 0.72)
            _draw_text(rx + 10, sy, line, GLUT_BITMAP_HELVETICA_12)
            sy -= 17

    # --- Bottom-Right: Live Population & Reward Charts ---
    if win_w >= 860 and win_h >= 540:
        gw, gh = 290, 112
        gx = win_w - gw - 12

        # Population history graph
        preds = [p[0] for p in world.pop_history]
        preys = [p[1] for p in world.pop_history]
        foods = [p[2] for p in world.pop_history]
        _draw_mini_graph(
            gx, 12, gw, gh,
            [
                ("Pred", preds, (1.0, 0.35, 0.25)),
                ("Prey", preys, (0.35, 0.88, 1.0)),
                ("Food", foods, (0.35, 0.92, 0.42)),
            ],
            "POPULATION HISTORY",
            y_min=0.0,
        )

        # RL Reward trend graph right above population graph
        _draw_mini_graph(
            gx, 12 + gh + 10, gw, gh - 12,
            [
                ("Pred R", list(rl_system.predator_policy.reward_history), (1.0, 0.45, 0.30)),
                ("Prey R", list(rl_system.prey_policy.reward_history), (0.45, 0.95, 0.75)),
            ],
            "RL AVG REWARD TREND",
        )

    # --- Bottom-Left: Selected Agent Inspector ---
    if world.selected_agent:
        a = world.selected_agent
        iw, ih = 450, 116
        ix, iy = 12, 12
        border = (1.0, 0.42, 0.30, 0.75) if a.species == "predator" else (0.35, 0.92, 0.85, 0.75)
        _draw_panel(ix, iy, iw, ih, border=border)

        title_col = (1.0, 0.58, 0.42) if a.species == "predator" else (0.48, 0.95, 1.0)
        glColor3f(*title_col)
        species_label = "WOLF (PREDATOR)" if a.species == "predator" else "DEER (PREY)"
        _draw_text(ix + 12, iy + ih - 22, f"INSPECTING: {species_label} #{a.id}  (Gen {a.generation})", GLUT_BITMAP_HELVETICA_18)

        act_name = ACTION_NAMES.get(a.last_action, str(a.last_action))
        extra = f"Captures: {a.captures}" if a.species == "predator" else f"Food Eaten: {a.food_eaten}"
        info = [
            (f"Behavior: {a.behavior_state}   |   Chosen RL Action: {act_name}", (1.0, 0.94, 0.45)),
            (f"Energy: {a.energy:.1f} / {config.MAX_ENERGY:.0f}   |   Speed: {a.speed:.1f}   |   Age: {a.age:.1f}s   |   {extra}", (0.94, 0.96, 0.98)),
            (f"RL State: {a.last_state}   |   Press [F] to Follow Camera", (0.76, 0.88, 0.92)),
        ]
        ty = iy + ih - 44
        for line, col in info:
            glColor3f(*col)
            _draw_text(ix + 12, ty, line, GLUT_BITMAP_HELVETICA_12)
            ty -= 20

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)

    glDisable(GL_BLEND)
    glEnable(GL_FOG)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
