import math
import random
import config
from world_state import Agent


def _angle_diff(target_angle, current_angle):
    return (target_angle - current_angle + math.pi) % (2.0 * math.pi) - math.pi


def apply_action_and_move(agent, action, dt, world=None):
    # Actions: 0=forward, 1=turn left, 2=turn right, 3=sprint
    agent.sprinting = False
    target_turn = 0.0

    if action == 1:
        agent.angle += config.TURN_SPEED * dt
        target_turn = 1.0
    elif action == 2:
        agent.angle -= config.TURN_SPEED * dt
        target_turn = -1.0
    elif action == 3:
        agent.sprinting = True

    agent.turn_rate += (target_turn - agent.turn_rate) * min(1.0, dt * 10.0)
    agent.angle %= (2.0 * math.pi)

    current_speed = agent.base_speed * (config.SPRINT_MULTIPLIER if agent.sprinting else 1.0)
    if agent.eat_anim_timer > 0.0:
        current_speed *= 0.45
    agent.speed = current_speed

    agent.x += math.cos(agent.angle) * current_speed * dt
    agent.z += math.sin(agent.angle) * current_speed * dt

    cadence = 2.9 if agent.sprinting else 2.2
    agent.anim_phase += current_speed * dt * cadence
    agent.age += dt

    if agent.eat_anim_timer > 0.0:
        agent.eat_anim_timer = max(0.0, agent.eat_anim_timer - dt * 1.4)
    if agent.attack_anim_timer > 0.0:
        agent.attack_anim_timer = max(0.0, agent.attack_anim_timer - dt * 2.2)
    if agent.spawn_anim < 1.0:
        agent.spawn_anim = min(1.0, agent.spawn_anim + dt * 2.5)
    if agent.repro_cooldown > 0.0:
        agent.repro_cooldown = max(0.0, agent.repro_cooldown - dt)

    desired_head_yaw = 0.0
    desired_head_pitch = 0.0
    p = agent.perception

    if agent.species == "predator":
        if p["nearest_prey"] is not None:
            t = p["nearest_prey"]
            desired_head_yaw = max(-0.65, min(0.65, _angle_diff(math.atan2(t.z - agent.z, t.x - agent.x), agent.angle)))
            desired_head_pitch = -0.14 if agent.sprinting else -0.06
            agent.behavior_state = "Sprinting / Hunting" if agent.sprinting else "Tracking Prey"
        elif p["obstacle_ahead"] or p["wall_ahead"]:
            agent.behavior_state = "Avoiding Obstacle"
        else:
            desired_head_yaw = math.sin(agent.age * 1.8 + agent.id) * 0.22
            agent.behavior_state = "Patrolling"
    else:
        if p["nearest_predator"] is not None:
            t = p["nearest_predator"]
            diff = _angle_diff(math.atan2(t.z - agent.z, t.x - agent.x), agent.angle)
            desired_head_yaw = max(-0.75, min(0.75, diff))
            desired_head_pitch = 0.12
            agent.behavior_state = "Fleeing Predator!"
        elif agent.eat_anim_timer > 0.0:
            desired_head_pitch = -0.70 * math.sin(agent.eat_anim_timer * math.pi)
            agent.behavior_state = "Grazing"
        elif p["nearest_food"] is not None:
            t = p["nearest_food"]
            desired_head_yaw = max(-0.60, min(0.60, _angle_diff(math.atan2(t.z - agent.z, t.x - agent.x), agent.angle)))
            desired_head_pitch = -0.10
            agent.behavior_state = "Foraging Food"
        elif p["obstacle_ahead"] or p["wall_ahead"]:
            agent.behavior_state = "Avoiding Obstacle"
        else:
            desired_head_yaw = math.sin(agent.age * 1.5 + agent.id) * 0.28
            agent.behavior_state = "Wandering"

    head_blend = min(1.0, dt * 8.0)
    agent.head_yaw += (desired_head_yaw - agent.head_yaw) * head_blend
    agent.head_pitch += (desired_head_pitch - agent.head_pitch) * head_blend

    if world is not None and agent.sprinting:
        agent.step_dust_timer += dt
        if agent.step_dust_timer >= 0.14:
            agent.step_dust_timer = 0.0
            bx = agent.x - math.cos(agent.angle) * agent.radius * 0.7
            bz = agent.z - math.sin(agent.angle) * agent.radius * 0.7
            world.spawn_particles(bx, 0.12, bz, (0.68, 0.62, 0.48), count=2, speed=0.9, life=0.45, size=0.10)

    if not agent.trail or math.hypot(agent.x - agent.trail[-1][0], agent.z - agent.trail[-1][1]) >= 0.25:
        agent.trail.append((agent.x, agent.z))


def resolve_environment_collisions(agent, world):
    limit = config.WORLD_HALF_SIZE - agent.radius - 0.35
    hit_wall = False

    if agent.x > limit:
        agent.x = limit
        agent.angle = math.pi - agent.angle
        hit_wall = True
    elif agent.x < -limit:
        agent.x = -limit
        agent.angle = math.pi - agent.angle
        hit_wall = True

    if agent.z > limit:
        agent.z = limit
        agent.angle = -agent.angle
        hit_wall = True
    elif agent.z < -limit:
        agent.z = -limit
        agent.angle = -agent.angle
        hit_wall = True

    if hit_wall:
        agent.step_reward -= 0.8

    for obs in world.obstacles:
        dx = agent.x - obs.x
        dz = agent.z - obs.z
        dist = math.hypot(dx, dz)
        min_dist = agent.radius + obs.radius
        if 0.0001 < dist < min_dist:
            overlap = min_dist - dist
            agent.x += (dx / dist) * overlap
            agent.z += (dz / dist) * overlap
            agent.step_reward -= 0.8


def resolve_hunting(world):
    for pred in world.predators:
        if not pred.alive:
            continue
        for prey in world.prey:
            if not prey.alive:
                continue
            if math.hypot(pred.x - prey.x, pred.z - prey.z) < (pred.radius + prey.radius):
                prey.alive = False
                prey.step_reward -= 100.0

                pred.energy = min(config.MAX_ENERGY, pred.energy + config.CAPTURE_ENERGY_GAIN)
                pred.step_reward += 100.0
                pred.attack_anim_timer = 1.0
                pred.captures += 1
                world.total_captures += 1

                world.spawn_particles(prey.x, 0.75, prey.z, (0.95, 0.25, 0.15), count=14, speed=3.2, life=0.85, size=0.17)
                break


def handle_reproduction_and_balance(world):
    limit = config.WORLD_HALF_SIZE - 2.0

    new_prey = []
    for prey in world.prey:
        if (
            prey.alive
            and prey.energy >= config.REPRODUCTION_ENERGY_THRESHOLD
            and prey.repro_cooldown <= 0.0
            and (len(world.prey) + len(new_prey)) < config.MAX_PREY
        ):
            prey.energy -= config.REPRODUCTION_COST
            prey.repro_cooldown = config.REPRODUCTION_COOLDOWN
            ox = max(-limit, min(limit, prey.x + random.uniform(-1.4, 1.4)))
            oz = max(-limit, min(limit, prey.z + random.uniform(-1.4, 1.4)))
            child = Agent("prey", ox, oz, generation=prey.generation + 1)
            child.energy = 72.0
            new_prey.append(child)
            world.total_births += 1
            world.max_generation = max(world.max_generation, child.generation)
            world.spawn_particles(ox, 0.7, oz, (0.45, 0.95, 0.65), count=10, speed=2.0, life=0.7, size=0.14)

    new_preds = []
    for pred in world.predators:
        if (
            pred.alive
            and pred.energy >= config.REPRODUCTION_ENERGY_THRESHOLD
            and pred.repro_cooldown <= 0.0
            and pred.captures >= 1
            and (len(world.predators) + len(new_preds)) < config.MAX_PREDATORS
        ):
            pred.energy -= config.REPRODUCTION_COST
            pred.repro_cooldown = config.REPRODUCTION_COOLDOWN
            ox = max(-limit, min(limit, pred.x + random.uniform(-1.6, 1.6)))
            oz = max(-limit, min(limit, pred.z + random.uniform(-1.6, 1.6)))
            child = Agent("predator", ox, oz, generation=pred.generation + 1)
            child.energy = 75.0
            new_preds.append(child)
            world.total_births += 1
            world.max_generation = max(world.max_generation, child.generation)
            world.spawn_particles(ox, 0.8, oz, (1.0, 0.65, 0.25), count=10, speed=2.2, life=0.7, size=0.15)

    world.prey.extend(new_prey)
    world.predators.extend(new_preds)

    while len(world.prey) < config.MIN_PREY:
        x, z = world.random_free_spot()
        world.prey.append(Agent("prey", x, z, generation=world.max_generation))
        world.spawn_particles(x, 0.6, z, (0.4, 0.9, 1.0), count=8, speed=1.8, life=0.6, size=0.13)

    while len(world.predators) < config.MIN_PREDATORS:
        x, z = world.random_free_spot()
        world.predators.append(Agent("predator", x, z, generation=world.max_generation))
        world.spawn_particles(x, 0.7, z, (1.0, 0.5, 0.2), count=8, speed=1.8, life=0.6, size=0.13)


def cleanup_dead_agents(world):
    if world.selected_agent and not world.selected_agent.alive:
        world.selected_agent = None
    world.predators = [p for p in world.predators if p.alive]
    world.prey = [p for p in world.prey if p.alive]
    handle_reproduction_and_balance(world)


def update_particles(world, dt):
    alive_particles = []
    for pt in world.particles:
        pt.life -= dt
        if pt.life <= 0.0:
            continue
        pt.x += pt.vx * dt
        pt.y += pt.vy * dt
        pt.z += pt.vz * dt
        pt.vy -= 4.8 * dt
        if pt.y < 0.05:
            pt.y = 0.05
            pt.vy *= -0.25
            pt.vx *= 0.7
            pt.vz *= 0.7
        alive_particles.append(pt)
    world.particles = alive_particles
