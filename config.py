WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 800
WINDOW_TITLE = b"Artificial Ecosystem Simulation"
FPS = 60

# The meadow runs from -25 to 25 on both ground axes.
WORLD_HALF_SIZE = 25.0

INITIAL_PREY = 14
INITIAL_PREDATORS = 5
INITIAL_FOOD = 22
INITIAL_OBSTACLES = 12
MIN_PREY = 5
MIN_PREDATORS = 2
MAX_PREY = 24
MAX_PREDATORS = 8

PREY_RADIUS = 0.65
PREDATOR_RADIUS = 0.85
FOOD_RADIUS = 0.50

PREY_SPEED = 5.6
PREDATOR_SPEED = 5.95
TURN_SPEED = 3.4  # Maximum turn in radians per second
SPRINT_MULTIPLIER = 1.45

# Vision distances use world units. Angles here are in degrees.
PREY_VISION_RANGE = 12.0
PREY_VISION_ANGLE = 145.0
PREDATOR_VISION_RANGE = 14.5
PREDATOR_VISION_ANGLE = 85.0

MAX_ENERGY = 100.0
ENERGY_PER_UNIT = 0.42  # Walking and sprinting cost the same per unit traveled.
MAX_HEALTH = 100.0
# Once energy runs out, an animal can travel another 10 units at full health.
HEALTH_LOSS_PER_UNIT = 10.0
HUNT_LOST_SECONDS = 1.0  # A brief glance away does not end a chase.
POND_BANK = 0.2  # Leave room for the ripples along the water's edge.
FOOD_ENERGY_GAIN = 38.0
CAPTURE_ENERGY_GAIN = 55.0
FOOD_SPAWN_INTERVAL = 1.0
MAX_FOOD = 34

REPRODUCTION_ENERGY_THRESHOLD = 90.0
REPRODUCTION_COST = 42.0
REPRODUCTION_COOLDOWN = 14.0

# Each species starts by trying random moves, then relies more on past rewards.
LEARNING_RATE = 0.16
FUTURE_REWARD_WEIGHT = 0.94
INITIAL_RANDOM_MOVE_CHANCE = 0.35
MIN_RANDOM_MOVE_CHANCE = 0.06
RANDOM_MOVE_DECAY = 0.99982

MAX_PARTICLES = 180
GRASS_PATCH_COUNT = 32
