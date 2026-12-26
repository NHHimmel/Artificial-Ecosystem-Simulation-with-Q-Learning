# all the numbers and colors

# window
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800
PANEL_WIDTH = 310  # dashboard on the right
HELP_HEIGHT = 56  # keys at the bottom
VIEW_WIDTH = WINDOW_WIDTH - PANEL_WIDTH
VIEW_HEIGHT = WINDOW_HEIGHT - HELP_HEIGHT

# world
WORLD_HALF_SIZE = 25  # goes from -25 to 25

# vision
WOLF_VISION_RANGE = 14.5
WOLF_VISION_ANGLE = 85  # degrees
DEER_VISION_RANGE = 12
DEER_VISION_ANGLE = 145
LOOK_AHEAD = 4  # how far in front it checks
EDGE_GAP = 2  # warn this much before the fence

# energy
MAX_ENERGY = 100
ENERGY_PER_UNIT = 0.35  # for moving
SPRINT_COST = 1.5  # sprinting uses more
RESTING_COST = 0.4  # per second
ENERGY_FROM_FOOD = 38
ENERGY_FROM_PREY = 55

# health
MAX_HEALTH = 100
STARVING_DAMAGE = 10  # per second when energy is 0
HEALING = 2  # per second

# food
START_FOOD = 22
MAX_FOOD = 34
FOOD_SPAWN_TIME = 1  # seconds
FOOD_RADIUS = 0.5
FREE_SPACE = 1.5  # stay this far from trees and rocks

# dashboard
GRAPH_POINTS = 120
GRAPH_INTERVAL = 1  # seconds
GIVE_UP_TIME = 2  # hunt failed after this many seconds
TRAIL_POINTS = 30
TRAIL_GAP = 0.6
BAR_HEIGHT = 2.4  # above the ground

# controls and camera
MIN_SPEED = 0.5
MAX_SPEED = 5
SPEED_STEP = 0.5
FOV = 45
NEAREST_ZOOM = 12
FURTHEST_ZOOM = 90
ZOOM_STEP = 3
LOWEST_TILT = 30  # degrees
HIGHEST_TILT = 85
DRAG_PIXELS = 6  # less than this is just a click
CLICK_REACH = 2  # how close a click has to be
BODY_HEIGHT = 1

# colors
WOLF_COLOR = (0.91, 0.40, 0.14)
DEER_COLOR = (0.20, 0.55, 0.93)
FOOD_COLOR = (0.00, 0.66, 0.53)
# energy and health bars
GOOD_COLOR = (0.04, 0.67, 0.14)
LOW_COLOR = (0.98, 0.70, 0.08)
DANGER_COLOR = (0.86, 0.24, 0.24)
# panel and text
PANEL_COLOR = (0.10, 0.10, 0.10)
LINE_COLOR = (0.19, 0.19, 0.19)
TEXT = (0.94, 0.94, 0.94)
FAINT_TEXT = (0.61, 0.61, 0.61)
