import math
import random
from collections import deque
import config


class Obstacle:
    def __init__(self, x, z, radius, obstacle_type="rock"):
        self.x = x
        self.z = z
        self.radius = radius
        self.type = obstacle_type
        self.variant = random.choice(["pine", "oak"]) if obstacle_type == "tree" else "boulder"
        self.rotation = random.uniform(0.0, 360.0)
        self.sway_phase = random.uniform(0.0, 2.0 * math.pi)


class Food:
    def __init__(self, x, z):
        self.x = x
        self.z = z
        self.radius = config.FOOD_RADIUS
        self.energy_value = config.FOOD_ENERGY_GAIN
        self.alive = True
        self.rotation = random.uniform(0.0, 360.0)
        self.bob_phase = random.uniform(0.0, 2.0 * math.pi)
        self.spawn_scale = 0.05


class GrassPatch:
    def __init__(self, x, z, scale, rotation):
        self.x = x
        self.z = z
        self.scale = scale
        self.rotation = rotation
        self.sway_phase = random.uniform(0.0, 2.0 * math.pi)


class WaterPond:
    """The pond is an oval with a different radius along each ground axis."""

    def __init__(self, x, z, radius_x, radius_z):
        self.x = x
        self.z = z
        self.radius_x = radius_x
        self.radius_z = radius_z


class Particle:
    def __init__(self, x, y, z, speed_x, speed_y, speed_z, color, size=0.14, life=0.75):
        self.x = x
        self.y = y
        self.z = z
        self.speed_x = speed_x
        self.speed_y = speed_y
        self.speed_z = speed_z
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life


class Agent:
    _next_id = 1

    def __init__(self, species, x, z, generation=1):
        self.id = Agent._next_id
        Agent._next_id += 1

        self.species = species
        self.generation = generation
        self.x = x
        self.z = z
        self.angle = random.uniform(0.0, 2.0 * math.pi)

        if species == "predator":
            self.radius = config.PREDATOR_RADIUS
            self.base_speed = config.PREDATOR_SPEED
            self.vision_range = config.PREDATOR_VISION_RANGE
            self.vision_angle = math.radians(config.PREDATOR_VISION_ANGLE)
        else:
            self.radius = config.PREY_RADIUS
            self.base_speed = config.PREY_SPEED
            self.vision_range = config.PREY_VISION_RANGE
            self.vision_angle = math.radians(config.PREY_VISION_ANGLE)

        self.speed = self.base_speed
        self.energy = config.MAX_ENERGY
        self.health = config.MAX_HEALTH
        self.distance_moved = 0.0
        self.turn_target = None  # Finish a turn away from a fence or pond before choosing another.
        self.alive = True
        self.age = 0.0
        self.time_until_birth = config.REPRODUCTION_COOLDOWN * 0.5
        self.captures = 0
        self.completed_hunts = 0
        self.hunting = False
        self.time_without_prey = 0.0
        self.food_eaten = 0

        self.walk_cycle = random.uniform(0.0, 2.0 * math.pi)
        self.turn_rate = 0.0
        self.head_turn = 0.0
        self.head_tilt = 0.0
        self.eating_timer = 0.0
        self.pounce_timer = 0.0
        self.spawn_scale = 0.15
        self.step_dust_timer = 0.0
        self.trail = deque(maxlen=45)

        # A missing target means the animal cannot see one in its field of view.
        self.perception = {
            "nearest_predator": None,
            "nearest_prey": None,
            "nearest_food": None,
            "obstacle_ahead": False,
            "wall_ahead": False,
        }
        self.behavior_state = "Wandering"
        self.last_state = None
        self.last_action = 0
        self.step_reward = 0.0
        # Compare distances and facing angles before and after each move.
        self.target_before_move = None
        self.threat_before_move = None
        self.previous_threat = None
        self.sprinting = False

    def eat(self, energy_gain):
        self.energy = min(config.MAX_ENERGY, self.energy + energy_gain)
        self.health = min(config.MAX_HEALTH, self.health + energy_gain)

    def finish_hunt(self, world, caught_prey):
        # Count a chase only once, when we know its outcome.
        self.hunting = False
        self.time_without_prey = 0.0
        self.completed_hunts += 1
        world.completed_hunts += 1
        if caught_prey:
            self.captures += 1
            world.total_captures += 1


class WorldState:
    def __init__(self):
        self.predators = []
        self.prey = []
        self.foods = []
        self.obstacles = []
        self.grass_patches = []
        self.particles = []
        self.pond = None

        self.paused = False
        self.simulation_speed = 1.0
        self.show_vision = True
        self.show_trails = True
        self.show_energy_bars = True
        self.follow_selected = False
        self.day_cycle_enabled = False
        self.time_of_day = 0.24
        self.spawn_mode = "food"
        self.selected_agent = None

        self.population_history = deque(maxlen=160)

        self.reset()

    def reset(self):
        Agent._next_id = 1
        self.predators.clear()
        self.prey.clear()
        self.foods.clear()
        self.obstacles.clear()
        self.grass_patches.clear()
        self.particles.clear()
        self.population_history.clear()
        self.selected_agent = None

        self.elapsed_time = 0.0
        self.food_spawn_timer = 0.0
        self.history_timer = 0.0
        self.total_captures = 0
        self.completed_hunts = 0
        self.total_starvations = 0
        self.total_food_eaten = 0
        self.total_births = 0
        self.max_generation = 1

        self.pond = WaterPond(-6.5, 5.5, 4.4, 3.1)
        limit = config.WORLD_HALF_SIZE - 3.5

        for i in range(config.INITIAL_OBSTACLES):
            obstacle_type = "tree" if i % 3 != 2 else "rock"
            radius = random.uniform(1.15, 1.85) if obstacle_type == "tree" else random.uniform(1.0, 1.75)
            for _ in range(100):
                x = random.uniform(-limit, limit)
                z = random.uniform(-limit, limit)
                if self.in_pond(x, z, margin=radius + 1.2):
                    continue
                if any(
                    math.hypot(x - obstacle.x, z - obstacle.z) < (radius + obstacle.radius + 2.6)
                    for obstacle in self.obstacles
                ):
                    continue
                self.obstacles.append(Obstacle(x, z, radius, obstacle_type))
                break

        grass_limit = config.WORLD_HALF_SIZE - 1.8
        for _ in range(config.GRASS_PATCH_COUNT):
            grass_x = random.uniform(-grass_limit, grass_limit)
            grass_z = random.uniform(-grass_limit, grass_limit)
            if not self.in_pond(grass_x, grass_z, margin=0.6):
                self.grass_patches.append(
                    GrassPatch(grass_x, grass_z, random.uniform(0.75, 1.35), random.uniform(0.0, 360.0))
                )

        for _ in range(config.INITIAL_FOOD):
            self.spawn_food_random(instant=True)

        for _ in range(config.INITIAL_PREY):
            x, z = self.random_free_spot()
            animal = Agent("prey", x, z, generation=1)
            animal.spawn_scale = 1.0
            self.prey.append(animal)

        for _ in range(config.INITIAL_PREDATORS):
            x, z = self.random_free_spot()
            animal = Agent("predator", x, z, generation=1)
            animal.spawn_scale = 1.0
            self.predators.append(animal)

        self.population_history.append((len(self.predators), len(self.prey), len(self.foods)))

    def in_pond(self, x, z, margin=0.0):
        if not self.pond:
            return False
        scaled_x = (x - self.pond.x) / max(0.1, self.pond.radius_x + margin)
        scaled_z = (z - self.pond.z) / max(0.1, self.pond.radius_z + margin)
        return (scaled_x * scaled_x + scaled_z * scaled_z) <= 1.0

    def crosses_pond(self, start_x, start_z, end_x, end_z, margin):
        if self.pond is None:
            return False
        # Scale the oval into a unit circle, then check the closest point on the path.
        radius_x = self.pond.radius_x + margin
        radius_z = self.pond.radius_z + margin
        x = (start_x - self.pond.x) / radius_x
        z = (start_z - self.pond.z) / radius_z
        step_x = (end_x - start_x) / radius_x
        step_z = (end_z - start_z) / radius_z
        length_squared = step_x**2 + step_z**2
        if length_squared == 0:
            return self.in_pond(start_x, start_z, margin)
        closest = -(x * step_x + z * step_z) / length_squared
        closest = max(0.0, min(1.0, closest))
        return (x + closest * step_x) ** 2 + (z + closest * step_z) ** 2 <= 1.0

    def can_spawn(self, x, z, radius):
        # Use the same dry ground rule for random spawns, births and mouse clicks.
        if max(abs(x), abs(z)) > config.WORLD_HALF_SIZE - 1.5:
            return False
        if self.in_pond(x, z, radius + config.POND_BANK):
            return False
        return all(
            math.hypot(x - obstacle.x, z - obstacle.z) >= radius + obstacle.radius
            for obstacle in self.obstacles
        )

    def random_free_spot(self):
        limit = config.WORLD_HALF_SIZE - 2.2
        radius = max(config.PREY_RADIUS, config.PREDATOR_RADIUS, config.FOOD_RADIUS)
        for _ in range(100):
            x = random.uniform(-limit, limit)
            z = random.uniform(-limit, limit)
            if self.can_spawn(x, z, radius):
                return x, z
        # If the random picks all missed, search a grid of dry locations.
        edge = int(limit)
        for x in range(-edge, edge + 1):
            for z in range(-edge, edge + 1):
                if self.can_spawn(x, z, radius):
                    return x, z
        raise ValueError("No free ground for a new animal or food.")

    def birth_spot(self, parent):
        for _ in range(12):
            x = parent.x + random.uniform(-1.6, 1.6)
            z = parent.z + random.uniform(-1.6, 1.6)
            if self.can_spawn(x, z, parent.radius):
                return x, z
        return parent.x, parent.z

    def spawn_food_random(self, instant=False):
        x, z = self.random_free_spot()
        food = Food(x, z)
        if instant:
            food.spawn_scale = 1.0
        self.foods.append(food)

    def spawn_particles(self, x, y, z, color, count=8, speed=2.2, life=0.65, size=0.14):
        if len(self.particles) >= config.MAX_PARTICLES:
            return
        allowed = min(count, config.MAX_PARTICLES - len(self.particles))
        for _ in range(allowed):
            angle = random.uniform(0.0, 2.0 * math.pi)
            horizontal_speed = random.uniform(speed * 0.35, speed)
            self.particles.append(
                Particle(
                    x,
                    y,
                    z,
                    math.cos(angle) * horizontal_speed,
                    random.uniform(speed * 0.45, speed * 1.15),
                    math.sin(angle) * horizontal_speed,
                    color,
                    size=size,
                    life=random.uniform(life * 0.65, life * 1.15),
                )
            )

    def record_history(self, seconds):
        self.history_timer += seconds
        if self.history_timer >= 0.5:
            self.history_timer = 0.0
            self.population_history.append((len(self.predators), len(self.prey), len(self.foods)))

    def all_agents(self):
        return self.predators + self.prey
