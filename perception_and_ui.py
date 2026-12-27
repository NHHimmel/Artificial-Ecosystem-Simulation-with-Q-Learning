import math
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import config
from renderer import meadow_color
from rl_brain import ACTION_NAMES


def visible_distance(agent, target_x, target_z):
    dx = target_x - agent.x
    dz = target_z - agent.z
    distance = math.hypot(dx, dz)
    if distance > agent.vision_range or distance < 0.0001:
        return None
    angle_to_target = math.atan2(dz, dx)
    difference = (angle_to_target - agent.angle + math.pi) % (2.0 * math.pi) - math.pi
    if abs(difference) <= agent.vision_angle * 0.5:
        return distance
    return None


def nearest_visible(agent, candidates):
    closest = None
    best_distance = float("inf")
    for target in candidates:
        if target is agent or not target.alive:
            continue
        distance = visible_distance(agent, target.x, target.z)
        if distance is not None and distance < best_distance:
            closest, best_distance = target, distance
    return closest


def update_perception(world):
    for agent in world.all_agents():
        if not agent.alive:
            continue

        # Look a short way ahead so the learning system also sees the pond as blocked.
        look_x = agent.x + math.cos(agent.angle) * 2.6
        look_z = agent.z + math.sin(agent.angle) * 2.6
        limit = config.WORLD_HALF_SIZE - agent.radius - 0.35
        wall_ahead = abs(look_x) > limit or abs(look_z) > limit
        obstacle_ahead = world.crosses_pond(
            agent.x, agent.z, look_x, look_z, agent.radius + config.POND_BANK
        ) or any(
            math.hypot(look_x - obstacle.x, look_z - obstacle.z) < obstacle.radius + agent.radius + 0.2
            for obstacle in world.obstacles
        )

        agent.perception = {
            "nearest_predator": nearest_visible(agent, world.predators),
            "nearest_prey": nearest_visible(agent, world.prey),
            "nearest_food": nearest_visible(agent, world.foods) if agent.species == "prey" else None,
            "obstacle_ahead": obstacle_ahead,
            "wall_ahead": wall_ahead,
        }


def update_food_and_energy(world, seconds):
    for food in world.foods:
        if food.spawn_scale < 1.0:
            food.spawn_scale = min(1.0, food.spawn_scale + seconds * 2.8)

    for agent in world.all_agents():
        if not agent.alive:
            continue
        # If a step uses the last energy, only its remaining distance costs health.
        distance = agent.distance_moved
        agent.distance_moved = 0.0
        uncovered_distance = max(0.0, distance - agent.energy / config.ENERGY_PER_UNIT)
        agent.energy = max(0.0, agent.energy - distance * config.ENERGY_PER_UNIT)
        agent.health = max(0.0, agent.health - uncovered_distance * config.HEALTH_LOSS_PER_UNIT)
        if agent.health <= 0.0:
            if agent.hunting:
                agent.finish_hunt(world, caught_prey=False)
            agent.alive = False
            agent.step_reward -= 50.0
            world.total_starvations += 1
            world.spawn_particles(
                agent.x, 0.5, agent.z, (0.74, 0.74, 0.80), count=8, speed=1.4, life=0.75, size=0.14
            )

    for prey in world.prey:
        if not prey.alive:
            continue
        for food in world.foods:
            if not food.alive:
                continue
            if math.hypot(prey.x - food.x, prey.z - food.z) < (prey.radius + food.radius + 0.15):
                food.alive = False
                prey.eat(food.energy_value)
                prey.step_reward += 45.0
                prey.eating_timer = 1.0
                prey.food_eaten += 1
                world.total_food_eaten += 1
                world.spawn_particles(
                    food.x, 0.45, food.z, (0.98, 0.84, 0.22), count=10, speed=2.2, life=0.65, size=0.12
                )
                break

    world.foods = [food for food in world.foods if food.alive]

    world.food_spawn_timer += seconds
    if world.food_spawn_timer >= config.FOOD_SPAWN_INTERVAL:
        world.food_spawn_timer = 0.0
        if len(world.foods) < config.MAX_FOOD:
            world.spawn_food_random()


def _draw_ground_ribbon(x0, z0, x1, z1, y, half_width, color):
    dx, dz = x1 - x0, z1 - z0
    length = math.hypot(dx, dz)
    if length < 1e-5:
        return
    nx, nz = -dz / length * half_width, dx / length * half_width
    glColor3f(*color)
    glVertex3f(x0 - nx, y, z0 - nz)
    glVertex3f(x0 + nx, y, z0 + nz)
    glVertex3f(x1 + nx, y, z1 + nz)
    glVertex3f(x1 - nx, y, z1 - nz)


def _draw_vision_cone(agent, world, lighting):
    # Mix the ground color with the animal's color before sending it to OpenGL.
    # Draw the pond and shadows later so they remain visible through the fan.
    selected = world.selected_agent is agent
    tint = (1.0, 0.25, 0.18) if agent.species == "predator" else (0.22, 0.97, 0.55)
    strength = 0.30 if selected else 0.11

    def tinted_point(x, z):
        ground = meadow_color(x, z, world.pond, lighting)
        color = tuple(base + (highlight - base) * strength for base, highlight in zip(ground, tint))
        return x, z, color

    start = agent.angle - agent.vision_angle / 2
    segments = 24 if selected else 16
    center = tinted_point(agent.x, agent.z)
    previous = None
    for index in range(segments + 1):
        angle = start + agent.vision_angle * index / segments
        dx, dz = math.cos(angle), math.sin(angle)
        # Stop each ray at the fence so the tint stays on the meadow.
        length = agent.vision_range
        for position, direction in [(agent.x, dx), (agent.z, dz)]:
            if abs(direction) > 0.0001:
                fence = math.copysign(config.WORLD_HALF_SIZE, direction)
                length = min(length, (fence - position) / direction)
        middle = tinted_point(agent.x + dx * length / 2, agent.z + dz * length / 2)
        end = tinted_point(agent.x + dx * length, agent.z + dz * length)
        if previous:
            old_middle, old_end = previous
            # Two quads form a slice. Repeat the center to make its inner end a point.
            for x, z, color in [center, old_middle, middle, center, old_middle, old_end, end, middle]:
                glColor3f(*color)
                glVertex3f(x, 0.01, z)
            if selected:
                _draw_ground_ribbon(*old_end[:2], *end[:2], 0.01, 0.045, tint)
        if selected and index in (0, segments):
            _draw_ground_ribbon(agent.x, agent.z, *end[:2], 0.01, 0.045, tint)
        previous = middle, end


def draw_vision(world, lighting):
    glBegin(GL_QUADS)
    if world.show_vision:
        for agent in world.all_agents():
            if agent is not world.selected_agent:
                _draw_vision_cone(agent, world, lighting)
    if world.selected_agent:
        _draw_vision_cone(world.selected_agent, world, lighting)
    glEnd()


def draw_trails_and_selection(world):
    glBegin(GL_QUADS)
    for agent in world.all_agents():
        selected = world.selected_agent is agent
        if (world.show_trails or selected) and len(agent.trail) > 1:
            # Narrow the older end of the trail to make it fade into the ground.
            points = list(agent.trail)
            color = (1.0, 0.34, 0.22) if agent.species == "predator" else (0.30, 0.92, 1.0)
            for index in range(1, len(points)):
                width = (0.085 if selected else 0.045) * index / (len(points) - 1)
                _draw_ground_ribbon(*points[index - 1], *points[index], 0.055, width, color)

    agent = world.selected_agent
    if agent:
        # Highlight the selected animal and connect it to what it sees.
        radius = agent.radius * 1.82 * (1.0 + 0.08 * math.sin(world.elapsed_time * 5.0))
        previous = (agent.x + radius, agent.z)
        for index in range(1, 25):
            angle = math.tau * index / 24
            point = (agent.x + radius * math.cos(angle), agent.z + radius * math.sin(angle))
            _draw_ground_ribbon(*previous, *point, 0.06, 0.08, (1.0, 0.95, 0.22))
            previous = point

        target = "nearest_prey" if agent.species == "predator" else "nearest_predator"
        for key, color in [(target, (1.0, 0.30, 0.18)), ("nearest_food", (1.0, 0.88, 0.22))]:
            seen = agent.perception[key]
            if seen:
                _draw_ground_ribbon(agent.x, agent.z, seen.x, seen.z, 0.07, 0.07, color)
    glEnd()


def _draw_text(x, y, text, color=(0.92, 0.96, 1.0), font=GLUT_BITMAP_HELVETICA_18):
    glColor3f(*color)
    glRasterPos2f(x, y)
    for character in text:
        glutBitmapCharacter(font, ord(character))


def _draw_rect(x, y, width, height, color):
    glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex3f(x, y, 0.0)
    glVertex3f(x + width, y, 0.0)
    glVertex3f(x + width, y + height, 0.0)
    glVertex3f(x, y + height, 0.0)
    glEnd()


def _draw_panel(x, y, width, height, background=(0.07, 0.10, 0.14), border=(0.38, 0.62, 0.50)):
    _draw_rect(x - 1.5, y - 1.5, width + 3.0, height + 3.0, border)
    _draw_rect(x, y, width, height, background)


def _draw_2d_segment(x0, y0, x1, y1, thickness, color):
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return
    nx, ny = -dy / length * (thickness * 0.5), dx / length * (thickness * 0.5)
    glColor3f(*color)
    glVertex3f(x0 - nx, y0 - ny, 0.0)
    glVertex3f(x0 + nx, y0 + ny, 0.0)
    glVertex3f(x1 + nx, y1 + ny, 0.0)
    glVertex3f(x1 - nx, y1 - ny, 0.0)


def _draw_mini_graph(x, y, width, height, series_list, title, labels, y_min=None, y_max=None):
    _draw_panel(x, y, width, height)
    _draw_text(x + 8, y + height - 22, title, (0.88, 0.96, 0.90))

    # Match each line to its label using the same color.
    for index, (label, (_, color)) in enumerate(zip(labels, series_list)):
        label_x = x + width - 8 - 43 * (len(labels) - index)
        _draw_text(label_x, y + height - 21, label, color, GLUT_BITMAP_HELVETICA_12)

    graph_x, graph_y = x + 10, y + 10
    graph_width, graph_height = width - 20, height - 38
    _draw_rect(graph_x, graph_y, graph_width, graph_height, (0.04, 0.06, 0.09))

    all_values = [v for values, _ in series_list for v in values]
    if len(all_values) < 2:
        return

    lowest = min(all_values) if y_min is None else y_min
    highest = max(all_values) if y_max is None else y_max
    if highest - lowest < 1e-4:
        highest = lowest + 1.0

    glBegin(GL_QUADS)
    if lowest < 0.0 < highest:
        zero_y = graph_y + ((0.0 - lowest) / (highest - lowest)) * graph_height
        _draw_2d_segment(graph_x, zero_y, graph_x + graph_width, zero_y, 1.0, (0.25, 0.30, 0.35))

    for values, color in series_list:
        point_count = len(values)
        if point_count < 2:
            continue
        for i in range(point_count - 1):
            px0 = graph_x + (i / (point_count - 1)) * graph_width
            py0 = graph_y + max(0.0, min(1.0, (values[i] - lowest) / (highest - lowest))) * graph_height
            px1 = graph_x + ((i + 1) / (point_count - 1)) * graph_width
            py1 = graph_y + max(0.0, min(1.0, (values[i + 1] - lowest) / (highest - lowest))) * graph_height
            _draw_2d_segment(px0, py0, px1, py1, 2.2, color)
    glEnd()


def hunting_success(captures, completed):
    if not completed:
        return "--"
    return f"{100 * captures / completed:.1f}%  ({captures}/{completed})"


def _draw_overview(world, window_height):
    top = window_height - 10
    _draw_panel(10, top - 174, 565, 174)
    status = "PAUSED" if world.paused else "RUNNING"
    _draw_text(
        22,
        top - 23,
        f"ECOSYSTEM    {status}    {world.simulation_speed:.1f}x    {world.elapsed_time:.1f}s    Gen {world.max_generation}",
    )
    small = GLUT_BITMAP_HELVETICA_12
    muted = (0.72, 0.82, 0.86)
    for x, label in [
        (22, "SPECIES"),
        (118, "COUNT"),
        (206, "AVG ENERGY"),
        (337, "AVG HEALTH"),
        (452, "VISION RANGE"),
    ]:
        _draw_text(x, top - 44, label, muted, small)

    # Show live averages for each group. Clicking an animal shows its own values.
    for y, name, animals, color in [
        (top - 66, "Wolves", world.predators, (1.0, 0.62, 0.46)),
        (top - 88, "Deer", world.prey, (0.48, 0.92, 1.0)),
    ]:
        _draw_text(22, y, name, color)
        _draw_text(118, y, str(len(animals)))
        for x, attribute in [(206, "energy"), (337, "health"), (452, "vision_range")]:
            value = sum(getattr(animal, attribute) for animal in animals) / len(animals) if animals else None
            _draw_text(x, y, f"{value:.1f}" if value is not None else "--")

    _draw_rect(22, top - 98, 540, 1, (0.22, 0.30, 0.32))
    success = hunting_success(world.total_captures, world.completed_hunts)
    _draw_text(22, top - 119, f"Hunting success   {success}", (0.58, 0.96, 0.74))
    _draw_text(355, top - 119, f"Captures  {world.total_captures}    Bushes  {len(world.foods)}", font=small)
    _draw_text(
        22,
        top - 141,
        f"Food eaten  {world.total_food_eaten}     Births  {world.total_births}     Starved  {world.total_starvations}"
        f"      [1-3] Right-click to add {world.spawn_mode}",
        (1.0, 0.88, 0.58),
        small,
    )
    _draw_text(
        22,
        top - 161,
        "[Space] Pause   [+/-] Speed   [WASD] Pan   [V/T/H] View   [L] Day   [R] Reset   [K] Clear AI",
        muted,
        small,
    )


def _draw_learning_panel(learning, window_width, window_height):
    left = window_width - 403
    top = window_height - 10
    _draw_panel(left - 12, top - 174, 405, 174, border=(0.42, 0.68, 0.88))
    wolves = learning.predator_policy
    deer = learning.prey_policy
    _draw_text(left, top - 23, "Q-LEARNING", (0.55, 0.88, 1.0))
    small = GLUT_BITMAP_HELVETICA_12
    _draw_text(
        left, top - 44, f"Updates     Wolves {wolves.total_updates}     Deer {deer.total_updates}", font=small
    )
    _draw_text(
        left,
        top - 62,
        f"Random moves     Wolves {wolves.random_move_chance:.0%}     Deer {deer.random_move_chance:.0%}",
        font=small,
    )
    for index, (label, policy, state) in enumerate(
        [
            ("Wolf sees deer ahead", wolves, ("front", False)),
            ("Wolf sees deer on left", wolves, ("left", False)),
            ("Deer sees wolf ahead", deer, ("front", "none", False)),
            ("Deer sees food ahead", deer, ("none", "front", False)),
        ]
    ):
        y = top - 91 - index * 23
        color = (1.0, 0.66, 0.52) if policy is wolves else (0.52, 0.96, 0.72)
        _draw_text(left, y, label, color)
        _draw_text(left + 240, y, policy.best_action_name(state))


def _draw_inspector(animal, following):
    wolf = animal.species == "predator"
    color = (1.0, 0.62, 0.46) if wolf else (0.48, 0.92, 1.0)
    name = "WOLF" if wolf else "DEER"
    _draw_panel(10, 10, 465, 150, border=color)
    _draw_text(22, 136, f"{name} #{animal.id}    Gen {animal.generation}    {animal.behavior_state}", color)
    _draw_text(
        22,
        111,
        f"Health  {animal.health:.1f}/{config.MAX_HEALTH:.0f}      Energy  {animal.energy:.1f}/{config.MAX_ENERGY:.0f}",
    )
    _draw_text(
        22,
        88,
        f"Vision range  {animal.vision_range:.1f} units     Angle  {math.degrees(animal.vision_angle):.0f} deg",
    )
    action = ACTION_NAMES[animal.last_action]
    _draw_text(22, 65, f"Speed  {animal.speed:.1f} units/s     Chosen move  {action}")
    result = (
        "Hunting success   " + hunting_success(animal.captures, animal.completed_hunts)
        if wolf
        else f"Food eaten   {animal.food_eaten}"
    )
    _draw_text(22, 42, result, (1.0, 0.88, 0.58))
    follow = "Stop following" if following else "Follow"
    if animal.last_state is None:
        description = "Waiting for first move"
    else:
        *directions, blocked = animal.last_state
        description = f"Deer {directions[0]}" if wolf else f"Wolf {directions[0]}    Food {directions[1]}"
        description += "    Path blocked" if blocked else "    Path clear"
    _draw_text(22, 21, f"[F] {follow}     {description}", font=GLUT_BITMAP_HELVETICA_12)


def draw_dashboard(world, learning, window_width, window_height):
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, window_width, 0, window_height)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    _draw_overview(world, window_height)
    if window_width >= 1000:
        _draw_learning_panel(learning, window_width, window_height)

    # Leave space for the selected animal on smaller windows.
    if window_height >= 420 and (window_width >= 790 or not world.selected_agent):
        graph_x = window_width - 295
        _draw_mini_graph(
            graph_x,
            10,
            285,
            102,
            [
                ([counts[0] for counts in world.population_history], (1.0, 0.35, 0.25)),
                ([counts[1] for counts in world.population_history], (0.35, 0.88, 1.0)),
                ([counts[2] for counts in world.population_history], (0.35, 0.92, 0.42)),
            ],
            "POPULATION",
            ("Wolves", "Deer", "Food"),
            y_min=0.0,
        )
        _draw_mini_graph(
            graph_x,
            122,
            285,
            98,
            [
                (list(learning.predator_policy.reward_history), (1.0, 0.45, 0.30)),
                (list(learning.prey_policy.reward_history), (0.45, 0.95, 0.75)),
            ],
            "AVG REWARD",
            ("Wolves", "Deer"),
        )

    if world.selected_agent:
        _draw_inspector(world.selected_agent, world.follow_selected)

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
