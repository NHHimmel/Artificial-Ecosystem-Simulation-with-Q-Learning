import math
import random
from collections import deque
import config


class Obstacle:
    def __init__(self, x, z, radius, obs_type="rock"):
        self.x = x
        self.z = z
        self.radius = radius
        self.type = obs_type
        self.variant = random.choice(["pine", "oak"]) if obs_type == "tree" else "boulder"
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
        self.spawn_anim = 0.05


class GrassPatch:
    def __init__(self, x, z, scale, rotation):
        self.x = x
        self.z = z
        self.scale = scale
        self.rotation = rotation
        self.sway_phase = random.uniform(0.0, 2.0 * math.pi)


class WaterPond:
    def __init__(self, x, z, rx, rz):
        self.x = x
        self.z = z
        self.rx = rx
        self.rz = rz


class Particle:
    def __init__(self, x, y, z, vx, vy, vz, color, size=0.14, life=0.75):
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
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
        self.alive = True
        self.age = 0.0
        self.repro_cooldown = config.REPRODUCTION_COOLDOWN * 0.5
        self.captures = 0
        self.food_eaten = 0

        self.anim_phase = random.uniform(0.0, 2.0 * math.pi)
        self.turn_rate = 0.0
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.eat_anim_timer = 0.0
        self.attack_anim_timer = 0.0
        self.spawn_anim = 0.15
        self.step_dust_timer = 0.0
        self.trail = deque(maxlen=45)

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
        self.prev_target_dist = None
        self.prev_target_abs_ang = None
        self.prev_threat_dist = None
        self.prev_threat_abs_ang = None
        self.prev_threat_ref = None
        self.sprinting = False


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
        self.sim_speed = 1.0
        self.show_vision = True
        self.show_trails = True
        self.show_health_bars = True
        self.follow_selected = False
        self.day_cycle_enabled = False
        self.time_of_day = 0.24
        self.spawn_mode = "food"
        self.selected_agent = None

        self.elapsed_time = 0.0
        self.food_spawn_timer = 0.0
        self.history_timer = 0.0
        self.total_captures = 0
        self.total_starvations = 0
        self.total_food_eaten = 0
        self.total_births = 0
        self.max_generation = 1
        self.pop_history = deque(maxlen=160)

        self.reset()

    def reset(self):
        Agent._next_id = 1
        self.predators.clear()
        self.prey.clear()
        self.foods.clear()
        self.obstacles.clear()
        self.grass_patches.clear()
        self.particles.clear()
        self.pop_history.clear()
        self.selected_agent = None

        self.elapsed_time = 0.0
        self.food_spawn_timer = 0.0
        self.history_timer = 0.0
        self.total_captures = 0
        self.total_starvations = 0
        self.total_food_eaten = 0
        self.total_births = 0
        self.max_generation = 1

        self.pond = WaterPond(-6.5, 5.5, 4.4, 3.1)
        limit = config.WORLD_HALF_SIZE - 3.5

        for i in range(config.INITIAL_OBSTACLES):
            obs_type = "tree" if i % 3 != 2 else "rock"
            radius = random.uniform(1.15, 1.85) if obs_type == "tree" else random.uniform(1.0, 1.75)
            placed = False
            for _ in range(40):
                x = random.uniform(-limit, limit)
                z = random.uniform(-limit, limit)
                if self.in_pond(x, z, margin=radius + 1.2):
                    continue
                if any(math.hypot(x - o.x, z - o.z) < (radius + o.radius + 2.6) for o in self.obstacles):
                    continue
                self.obstacles.append(Obstacle(x, z, radius, obs_type))
                placed = True
                break
            if not placed:
                self.obstacles.append(Obstacle(random.uniform(-limit, limit), random.uniform(-limit, limit), radius, obs_type))

        grass_limit = config.WORLD_HALF_SIZE - 1.8
        for _ in range(config.GRASS_PATCH_COUNT):
            gx = random.uniform(-grass_limit, grass_limit)
            gz = random.uniform(-grass_limit, grass_limit)
            if not self.in_pond(gx, gz, margin=0.6):
                self.grass_patches.append(
                    GrassPatch(gx, gz, random.uniform(0.75, 1.35), random.uniform(0.0, 360.0))
                )

        for _ in range(config.INITIAL_FOOD):
            self.spawn_food_random(instant=True)

        for _ in range(config.INITIAL_PREY):
            x, z = self.random_free_spot()
            a = Agent("prey", x, z, generation=1)
            a.spawn_anim = 1.0
            self.prey.append(a)

        for _ in range(config.INITIAL_PREDATORS):
            x, z = self.random_free_spot()
            a = Agent("predator", x, z, generation=1)
            a.spawn_anim = 1.0
            self.predators.append(a)

        self.pop_history.append((len(self.predators), len(self.prey), len(self.foods)))

    def in_pond(self, x, z, margin=0.0):
        if not self.pond:
            return False
        nx = (x - self.pond.x) / max(0.1, self.pond.rx + margin)
        nz = (z - self.pond.z) / max(0.1, self.pond.rz + margin)
        return (nx * nx + nz * nz) <= 1.0

    def random_free_spot(self):
        limit = config.WORLD_HALF_SIZE - 2.2
        for _ in range(40):
            x = random.uniform(-limit, limit)
            z = random.uniform(-limit, limit)
            if self.in_pond(x, z, margin=0.8):
                continue
            if not any(math.hypot(x - o.x, z - o.z) < o.radius + 1.6 for o in self.obstacles):
                return x, z
        return 0.0, 0.0

    def spawn_food_random(self, instant=False):
        x, z = self.random_free_spot()
        food = Food(x, z)
        if instant:
            food.spawn_anim = 1.0
        self.foods.append(food)

    def spawn_particles(self, x, y, z, color, count=8, speed=2.2, life=0.65, size=0.14):
        if len(self.particles) >= config.MAX_PARTICLES:
            return
        allowed = min(count, config.MAX_PARTICLES - len(self.particles))
        for _ in range(allowed):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(speed * 0.35, speed)
            self.particles.append(
                Particle(
                    x, y, z,
                    math.cos(ang) * spd,
                    random.uniform(speed * 0.45, speed * 1.15),
                    math.sin(ang) * spd,
                    color,
                    size=size,
                    life=random.uniform(life * 0.65, life * 1.15),
                )
            )

    def record_history(self, dt):
        self.history_timer += dt
        if self.history_timer >= 0.5:
            self.history_timer = 0.0
            self.pop_history.append((len(self.predators), len(self.prey), len(self.foods)))

    def all_agents(self):
        return self.predators + self.prey
