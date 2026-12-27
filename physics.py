import math
import config
from world_state import Agent


def angle_difference(target_angle, current_angle):
    return (target_angle - current_angle + math.pi) % (2.0 * math.pi) - math.pi


def avoidance_angle(agent, world):
    # Look ahead far enough to finish a turn even at sprint speed.
    look_distance = agent.base_speed * config.SPRINT_MULTIPLIER / config.TURN_SPEED + 0.6
    forward_x, forward_z = math.cos(agent.angle), math.sin(agent.angle)
    ahead_x = agent.x + forward_x * look_distance
    ahead_z = agent.z + forward_z * look_distance
    limit = config.WORLD_HALF_SIZE - agent.radius - 0.35

    if abs(ahead_x) > limit or abs(ahead_z) > limit:
        # In corners, steer away from both sides together.
        if min(abs(agent.x), abs(agent.z)) > limit - look_distance:
            return math.atan2(-agent.z, -agent.x)
        if abs(ahead_x) > limit:
            return math.atan2(math.copysign(1, forward_z), -math.copysign(0.55, ahead_x))
        return math.atan2(-math.copysign(0.55, ahead_z), math.copysign(1, forward_x))

    margin = agent.radius + config.POND_BANK
    if world.crosses_pond(agent.x, agent.z, ahead_x, ahead_z, margin):
        # Turn along the closer side of the bank, angled a little away from water.
        pond = world.pond
        outward_x = (agent.x - pond.x) / (pond.radius_x + margin) ** 2
        outward_z = (agent.z - pond.z) / (pond.radius_z + margin) ** 2
        outward_angle = math.atan2(outward_z, outward_x)
        side = 1 if angle_difference(agent.angle, outward_angle) >= 0 else -1
        return outward_angle + side * math.radians(72)
    return None


def apply_action_and_move(agent, action, seconds, world=None):
    # Actions are forward, left, right and sprint, in that order.
    agent.sprinting = action == 3
    if world is not None and agent.turn_target is None:
        agent.turn_target = avoidance_angle(agent, world)

    max_turn = config.TURN_SPEED * seconds
    avoiding = agent.turn_target is not None
    if avoiding:
        # Keep turning the same way even if the animal briefly faces straight at a fence.
        remaining = angle_difference(agent.turn_target, agent.angle)
        turn = max(-max_turn, min(max_turn, remaining))
        if abs(remaining) <= max_turn:
            agent.turn_target = None
    else:
        turn = max_turn if action == 1 else -max_turn if action == 2 else 0.0

    agent.angle = (agent.angle + turn) % math.tau
    lean = turn / max_turn if max_turn else 0.0
    agent.turn_rate += (lean - agent.turn_rate) * min(1.0, seconds * 10.0)

    current_speed = agent.base_speed * (config.SPRINT_MULTIPLIER if agent.sprinting else 1.0)
    if agent.eating_timer > 0.0:
        current_speed *= 0.45
    start_x, start_z = agent.x, agent.z
    agent.x += math.cos(agent.angle) * current_speed * seconds
    agent.z += math.sin(agent.angle) * current_speed * seconds
    if world is not None:
        resolve_environment_collisions(agent, world, start_x, start_z)

    # Only the distance actually covered counts for footsteps, speed and energy.
    agent.distance_moved = math.hypot(agent.x - start_x, agent.z - start_z)
    agent.speed = agent.distance_moved / seconds if seconds else 0.0
    agent.walk_cycle += agent.distance_moved * (2.9 if agent.sprinting else 2.2)
    agent.age += seconds

    if agent.eating_timer > 0.0:
        agent.eating_timer = max(0.0, agent.eating_timer - seconds * 1.4)
    if agent.pounce_timer > 0.0:
        agent.pounce_timer = max(0.0, agent.pounce_timer - seconds * 2.2)
    if agent.spawn_scale < 1.0:
        agent.spawn_scale = min(1.0, agent.spawn_scale + seconds * 2.5)
    if agent.time_until_birth > 0.0:
        agent.time_until_birth = max(0.0, agent.time_until_birth - seconds)

    # Turn the head toward a visible animal or food without snapping the whole body around.
    desired_head_turn = 0.0
    desired_head_tilt = 0.0
    visible = agent.perception

    if agent.species == "predator":
        if visible["nearest_prey"] is not None:
            target = visible["nearest_prey"]
            desired_head_turn = max(
                -0.65,
                min(0.65, angle_difference(math.atan2(target.z - agent.z, target.x - agent.x), agent.angle)),
            )
            desired_head_tilt = -0.14 if agent.sprinting else -0.06
            agent.behavior_state = "Sprinting / Hunting" if agent.sprinting else "Tracking Prey"
        elif visible["obstacle_ahead"] or visible["wall_ahead"]:
            agent.behavior_state = "Avoiding Obstacle"
        else:
            desired_head_turn = math.sin(agent.age * 1.8 + agent.id) * 0.22
            agent.behavior_state = "Patrolling"
    else:
        if visible["nearest_predator"] is not None:
            target = visible["nearest_predator"]
            difference = angle_difference(math.atan2(target.z - agent.z, target.x - agent.x), agent.angle)
            desired_head_turn = max(-0.75, min(0.75, difference))
            desired_head_tilt = 0.12
            agent.behavior_state = "Fleeing Predator!"
        elif agent.eating_timer > 0.0:
            desired_head_tilt = -0.70 * math.sin(agent.eating_timer * math.pi)
            agent.behavior_state = "Grazing"
        elif visible["nearest_food"] is not None:
            target = visible["nearest_food"]
            desired_head_turn = max(
                -0.60,
                min(0.60, angle_difference(math.atan2(target.z - agent.z, target.x - agent.x), agent.angle)),
            )
            desired_head_tilt = -0.10
            agent.behavior_state = "Foraging Food"
        elif visible["obstacle_ahead"] or visible["wall_ahead"]:
            agent.behavior_state = "Avoiding Obstacle"
        else:
            desired_head_turn = math.sin(agent.age * 1.5 + agent.id) * 0.28
            agent.behavior_state = "Wandering"

    head_blend = min(1.0, seconds * 8.0)
    agent.head_turn += (desired_head_turn - agent.head_turn) * head_blend
    agent.head_tilt += (desired_head_tilt - agent.head_tilt) * head_blend

    if avoiding:
        agent.behavior_state = "Turning away"

    if world is not None and agent.sprinting and agent.distance_moved > 0:
        agent.step_dust_timer += seconds
        if agent.step_dust_timer >= 0.14:
            agent.step_dust_timer = 0.0
            dust_x = agent.x - math.cos(agent.angle) * agent.radius * 0.7
            dust_z = agent.z - math.sin(agent.angle) * agent.radius * 0.7
            world.spawn_particles(
                dust_x, 0.12, dust_z, (0.68, 0.62, 0.48), count=2, speed=0.9, life=0.45, size=0.10
            )

    if not agent.trail or math.hypot(agent.x - agent.trail[-1][0], agent.z - agent.trail[-1][1]) >= 0.25:
        agent.trail.append((agent.x, agent.z))


def resolve_environment_collisions(agent, world, start_x, start_z):
    # Keep the animal inside the fence without changing its facing direction.
    limit = config.WORLD_HALF_SIZE - agent.radius - 0.35
    if max(abs(agent.x), abs(agent.z)) > limit:
        agent.x = max(-limit, min(limit, agent.x))
        agent.z = max(-limit, min(limit, agent.z))
        agent.step_reward -= 0.8

    for obstacle in world.obstacles:
        clearance = agent.radius + obstacle.radius
        if math.hypot(agent.x - obstacle.x, agent.z - obstacle.z) >= clearance:
            continue
        # Remove only the part of the step pointing into the rock or tree.
        # The remaining sideways motion cannot exceed the intended step.
        dx, dz = start_x - obstacle.x, start_z - obstacle.z
        distance = math.hypot(dx, dz)
        if distance > 0:
            outward_x, outward_z = dx / distance, dz / distance
            inward = (start_x - agent.x) * outward_x + (start_z - agent.z) * outward_z
            correction = max(0.0, inward + clearance - distance)
            agent.x += correction * outward_x
            agent.z += correction * outward_z
        else:
            agent.x, agent.z = start_x, start_z
        agent.step_reward -= 0.8

    # A blocked step can still turn the animal. Check the whole path, even after
    # a rock or tree pushed it sideways near the water.
    margin = agent.radius + config.POND_BANK
    if max(abs(agent.x), abs(agent.z)) > limit or world.crosses_pond(
        start_x, start_z, agent.x, agent.z, margin
    ):
        agent.x, agent.z = start_x, start_z
        agent.step_reward -= 0.8


def resolve_hunting(world, seconds=0.0):
    for predator in world.predators:
        if not predator.alive:
            continue

        # A chase starts on sight. Do not count every frame as a new attempt.
        if predator.perception["nearest_prey"] is not None:
            predator.hunting = True
            predator.time_without_prey = 0.0
        elif predator.hunting:
            predator.time_without_prey += seconds

        for prey in world.prey:
            if not prey.alive:
                continue
            if math.hypot(predator.x - prey.x, predator.z - prey.z) < (predator.radius + prey.radius):
                prey.health = 0.0
                prey.alive = False
                prey.step_reward -= 100.0

                predator.eat(config.CAPTURE_ENERGY_GAIN)
                predator.step_reward += 100.0
                predator.pounce_timer = 1.0
                predator.finish_hunt(world, caught_prey=True)

                world.spawn_particles(
                    prey.x, 0.75, prey.z, (0.95, 0.25, 0.15), count=14, speed=3.2, life=0.85, size=0.17
                )
                break

        if predator.hunting and predator.time_without_prey >= config.HUNT_LOST_SECONDS:
            predator.finish_hunt(world, caught_prey=False)


def handle_reproduction_and_balance(world):
    # Add newborns after visiting all parents so they cannot reproduce in this step.
    new_prey = []
    for prey in world.prey:
        if (
            prey.alive
            and prey.energy >= config.REPRODUCTION_ENERGY_THRESHOLD
            and prey.time_until_birth <= 0.0
            and (len(world.prey) + len(new_prey)) < config.MAX_PREY
        ):
            prey.energy -= config.REPRODUCTION_COST
            prey.time_until_birth = config.REPRODUCTION_COOLDOWN
            birth_x, birth_z = world.birth_spot(prey)
            child = Agent("prey", birth_x, birth_z, generation=prey.generation + 1)
            child.energy = 72.0
            new_prey.append(child)
            world.total_births += 1
            world.max_generation = max(world.max_generation, child.generation)
            world.spawn_particles(
                birth_x, 0.7, birth_z, (0.45, 0.95, 0.65), count=10, speed=2.0, life=0.7, size=0.14
            )

    new_predators = []
    for predator in world.predators:
        if (
            predator.alive
            and predator.energy >= config.REPRODUCTION_ENERGY_THRESHOLD
            and predator.time_until_birth <= 0.0
            and predator.captures >= 1
            and (len(world.predators) + len(new_predators)) < config.MAX_PREDATORS
        ):
            predator.energy -= config.REPRODUCTION_COST
            predator.time_until_birth = config.REPRODUCTION_COOLDOWN
            birth_x, birth_z = world.birth_spot(predator)
            child = Agent("predator", birth_x, birth_z, generation=predator.generation + 1)
            child.energy = 75.0
            new_predators.append(child)
            world.total_births += 1
            world.max_generation = max(world.max_generation, child.generation)
            world.spawn_particles(
                birth_x, 0.8, birth_z, (1.0, 0.65, 0.25), count=10, speed=2.2, life=0.7, size=0.15
            )

    world.prey.extend(new_prey)
    world.predators.extend(new_predators)

    # Refill small populations so both species can keep learning.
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
    world.predators = [animal for animal in world.predators if animal.alive]
    world.prey = [animal for animal in world.prey if animal.alive]
    handle_reproduction_and_balance(world)


def update_particles(world, seconds):
    alive_particles = []
    for particle in world.particles:
        particle.life -= seconds
        if particle.life <= 0.0:
            continue
        particle.x += particle.speed_x * seconds
        particle.y += particle.speed_y * seconds
        particle.z += particle.speed_z * seconds
        particle.speed_y -= 4.8 * seconds
        if particle.y < 0.05:
            particle.y = 0.05
            particle.speed_y *= -0.25
            particle.speed_x *= 0.7
            particle.speed_z *= 0.7
        alive_particles.append(particle)
    world.particles = alive_particles
