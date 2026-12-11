# All configurations in one file
# Window settings (matches 3D_OpenGL_Intro.py 1000x800, aspect = 1.25)
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 800
WINDOW_TITLE = b"Artificial Ecosystem Simulation"
FPS = 60

# World dimensions (ground lies on the X-Z plane, Y is up)
WORLD_HALF_SIZE = 25.0

# Starting counts & ecosystem bounds
INITIAL_PREY = 14
INITIAL_PREDATORS = 5
INITIAL_FOOD = 22
INITIAL_OBSTACLES = 12
MIN_PREY = 5
MIN_PREDATORS = 2
MAX_PREY = 24
MAX_PREDATORS = 8

# Agent physical sizes (collision radii)
PREY_RADIUS = 0.65
PREDATOR_RADIUS = 0.85
FOOD_RADIUS = 0.50

# Movement speeds (units/s)
PREY_SPEED = 5.6
PREDATOR_SPEED = 5.95
TURN_SPEED = 3.4      # radians/s
SPRINT_MULTIPLIER = 1.45

# Vision settings
PREY_VISION_RANGE = 12.0
PREY_VISION_ANGLE = 145.0   # degrees (wide view to spot danger e.g., deer)
PREDATOR_VISION_RANGE = 14.5
PREDATOR_VISION_ANGLE = 85.0  # degrees (focused forward view e.g., wolf)

# Energy, food & reproduction rules
MAX_ENERGY = 100.0
ENERGY_DRAIN_PER_SEC = 2.4
SPRINT_ENERGY_EXTRA = 2.2
FOOD_ENERGY_GAIN = 38.0
CAPTURE_ENERGY_GAIN = 55.0
FOOD_SPAWN_INTERVAL = 1.0  # time between new food spawns in seconds
MAX_FOOD = 34

REPRODUCTION_ENERGY_THRESHOLD = 90.0
REPRODUCTION_COST = 42.0
REPRODUCTION_COOLDOWN = 14.0

# RL (Q-Learning) settings
RL_LEARNING_RATE = 0.16
RL_DISCOUNT = 0.94
RL_EXPLORATION = 0.20            # Legacy/reference default
RL_EXPLORATION_START = 0.35      # Initial exploration rate (35% random)
RL_EXPLORATION_MIN = 0.06        # Floor exploration rate (6% random)
RL_EXPLORATION_DECAY = 0.99982   # Per-update decay for observable convergence

# Visual & particle settings
MAX_PARTICLES = 180
GRASS_PATCH_COUNT = 32
