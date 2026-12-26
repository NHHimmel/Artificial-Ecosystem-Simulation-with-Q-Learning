# dashboard
import math

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import settings
from stats import average_energy

LEFT = settings.VIEW_WIDTH + 16  # text starts here
RIGHT = settings.WINDOW_WIDTH - 16  # and ends here
LINE = 24  # line height


# 2d, 1 unit = 1 pixel
def start_2d():
    glViewport(0, 0, settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT)
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, settings.WINDOW_WIDTH, 0, settings.WINDOW_HEIGHT)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()


# back to 3d
def end_2d():
    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


# text
def draw_text(x, y, text, color=settings.TEXT):
    glColor3f(*color)
    glRasterPos2f(x, y)
    for letter in text:
        glutBitmapCharacter(GLUT_BITMAP_HELVETICA_18, ord(letter))


# number, ends on the right side
def draw_number(right, y, text, color=settings.TEXT):
    width = 0
    for letter in text:
        width += {"%": 16, ".": 5, ":": 5}.get(letter, 10)
    draw_text(right - width, y, text, color)


# rectangle
def draw_rect(x, y, width, height, color):
    glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex3f(x, y, 0)
    glVertex3f(x + width, y, 0)
    glVertex3f(x + width, y + height, 0)
    glVertex3f(x, y + height, 0)
    glEnd()


# bar, green yellow or red
def draw_bar(x, y, width, height, amount, most):
    share = amount / most
    if share > 0.5:
        color = settings.GOOD_COLOR
    elif share > 0.25:
        color = settings.LOW_COLOR
    else:
        color = settings.DANGER_COLOR
    draw_rect(x, y, width, height, settings.LINE_COLOR)
    draw_rect(x, y, width * share, height, color)


# thin line made of a rectangle, no line width in the template
def strip_corners(x1, y1, x2, y2, width):
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return []
    side_x = (y1 - y2) / length * width / 2
    side_y = (x2 - x1) / length * width / 2
    return [(x1 - side_x, y1 - side_y), (x1 + side_x, y1 + side_y),
            (x2 + side_x, y2 + side_y), (x2 - side_x, y2 - side_y)]


# graph, newest value on the right
def draw_graph(x, y, width, height, lines, step):
    # scale
    everything = [value for values, color in lines for value in values]
    top = math.ceil(max(everything + [step]) / step) * step
    bottom = math.floor(min(everything + [0]) / step) * step
    scale = height / (top - bottom)

    for value in {bottom, 0, top}:
        draw_rect(x, y + (value - bottom) * scale, width, 1, settings.LINE_COLOR)
    for value in {bottom, top}:
        draw_number(x - 6, y + (value - bottom) * scale - 6, str(value), settings.FAINT_TEXT)

    # the graph lines
    gap = width / (settings.GRAPH_POINTS - 1)
    for values, color in lines:
        values = list(values)[-settings.GRAPH_POINTS:]
        start = x + width - gap * (len(values) - 1)
        glColor3f(*color)
        glBegin(GL_QUADS)
        for i in range(len(values) - 1):
            x1, y1 = start + gap * i, y + (values[i] - bottom) * scale
            x2, y2 = start + gap * (i + 1), y + (values[i + 1] - bottom) * scale
            for corner_x, corner_y in strip_corners(x1, y1, x2, y2, 2):
                glVertex3f(corner_x, corner_y, 0)
        glEnd()


# speed and time
def draw_status(world, y):
    if not world.paused:
        status = "Running"
    elif world.elapsed_time == 0:
        status = "Ready"
    else:
        status = "Paused"
    minutes, seconds = divmod(int(world.elapsed_time), 60)
    draw_text(LEFT, y, status)
    draw_text(LEFT + 100, y, f"{world.sim_speed:.1f}x speed", settings.FAINT_TEXT)
    draw_number(RIGHT, y, f"{minutes}:{seconds:02d}")


# name with its color
def draw_name(y, name, color):
    draw_rect(LEFT, y, 12, 12, color)
    draw_text(LEFT + 20, y, name)


# population and energy
def draw_population(world, stats, y):
    draw_text(LEFT, y, "Population", settings.FAINT_TEXT)
    draw_text(LEFT + 150, y, "Energy", settings.FAINT_TEXT)

    draw_name(y - LINE, "Wolves", settings.WOLF_COLOR)
    draw_name(y - 2 * LINE, "Deer", settings.DEER_COLOR)
    draw_name(y - 3 * LINE, "Bushes", settings.FOOD_COLOR)
    draw_number(LEFT + 130, y - LINE, str(len(world.predators)))
    draw_number(LEFT + 130, y - 2 * LINE, str(len(world.prey)))
    draw_number(LEFT + 130, y - 3 * LINE, str(len(world.foods)))

    for animals, row in ((world.predators, y - LINE), (world.prey, y - 2 * LINE)):
        energy = average_energy(animals)
        draw_bar(LEFT + 150, row + 1, 80, 10, energy, settings.MAX_ENERGY)
        draw_number(RIGHT, row, f"{energy:.0f}")

    lines = [(stats.food_history, settings.FOOD_COLOR),
             (stats.deer_history, settings.DEER_COLOR),
             (stats.wolf_history, settings.WOLF_COLOR)]
    draw_graph(LEFT + 28, y - 170, RIGHT - LEFT - 28, 80, lines, 10)
    draw_text(LEFT + 28, y - 192, "Last 2 minutes", settings.FAINT_TEXT)


# hunting
def draw_hunting(world, stats, y):
    draw_text(LEFT, y, "Hunting success")
    draw_number(RIGHT, y, f"{stats.hunting_success(world):.0%}")
    draw_text(LEFT, y - LINE, f"{world.total_captures} caught, {stats.failed_hunts} got away", settings.FAINT_TEXT)
    draw_text(LEFT, y - 2 * LINE, "Starved")
    draw_number(RIGHT, y - 2 * LINE, str(world.total_starvations))
    draw_text(LEFT, y - 3 * LINE, "Bushes eaten")
    draw_number(RIGHT, y - 3 * LINE, str(world.total_food_eaten))


# learning, needs Himel's part
def draw_learning(learning, y):
    draw_text(LEFT, y, "Learning", settings.FAINT_TEXT)
    if learning is None:
        draw_text(LEFT, y - LINE, "Not connected yet", settings.FAINT_TEXT)
        return
    wolves, deer = learning.predator_policy, learning.prey_policy

    draw_text(LEFT + 150, y, "Random moves", settings.FAINT_TEXT)
    draw_name(y - LINE, "Wolves", settings.WOLF_COLOR)
    draw_name(y - 2 * LINE, "Deer", settings.DEER_COLOR)
    draw_number(RIGHT, y - LINE, f"{wolves.epsilon:.0%}")
    draw_number(RIGHT, y - 2 * LINE, f"{deer.epsilon:.0%}")

    lines = [(deer.reward_history, settings.DEER_COLOR), (wolves.reward_history, settings.WOLF_COLOR)]
    draw_graph(LEFT + 28, y - 146, RIGHT - LEFT - 28, 80, lines, 1)
    draw_text(LEFT + 28, y - 168, "Average reward", settings.FAINT_TEXT)


# what the animal is doing
def describe(animal):
    sees = animal.perception
    if animal.energy == 0:
        return "starving"
    if animal.species == "predator":
        return "hunting" if sees["nearest_prey"] else "searching"
    if sees["nearest_predator"]:
        return "escaping"
    return "going to food" if sees["nearest_food"] else "wandering"


# the animal you clicked
def draw_selected_animal(animal, y):
    if animal is None:
        draw_text(LEFT, y, "Click an animal to inspect it", settings.FAINT_TEXT)
        return
    is_wolf = animal.species == "predator"
    sees = animal.perception
    # what it sees
    names = {"nearest_predator": "wolf", "nearest_prey": "deer", "nearest_food": "bush", "nearest_obstacle": "obstacle"}
    seen = [name for key, name in names.items() if sees[key]]

    draw_name(y, f"{'Wolf' if is_wolf else 'Deer'} {animal.id}, {describe(animal)}",
              settings.WOLF_COLOR if is_wolf else settings.DEER_COLOR)
    # info
    rows = [("Energy", ""), ("Health", ""),
            ("Speed", f"{animal.speed:.1f} units a second"),
            ("Vision", f"{animal.vision_range:.1f} units, {math.degrees(animal.vision_angle):.0f} degrees"),
            ("Sees", ", ".join(seen) or "nothing"),
            ("Caught", f"{animal.captures} deer") if is_wolf else ("Eaten", f"{animal.food_eaten} bushes")]
    for i in range(len(rows)):
        draw_text(LEFT, y - (i + 1) * LINE, rows[i][0], settings.FAINT_TEXT)
        draw_text(LEFT + 66, y - (i + 1) * LINE, rows[i][1])

    # energy and health
    draw_bar(LEFT + 66, y - LINE + 1, 170, 10, animal.energy, settings.MAX_ENERGY)
    draw_number(RIGHT, y - LINE, f"{animal.energy:.0f}")
    draw_bar(LEFT + 66, y - 2 * LINE + 1, 170, 10, animal.health, settings.MAX_HEALTH)
    draw_number(RIGHT, y - 2 * LINE, f"{animal.health:.0f}")


# keys at the bottom
def draw_help(world):
    adding = {"food": "bush", "prey": "deer", "predator": "wolf"}[world.spawn_mode]
    draw_rect(0, 0, settings.VIEW_WIDTH, settings.HELP_HEIGHT, settings.PANEL_COLOR)
    draw_text(14, 32, "SPACE start or pause     R reset     + and - speed     V vision cones     T trails", settings.FAINT_TEXT)
    draw_text(14, 9, "Click select     Drag move     Scroll zoom     Arrows turn     "
              f"Right click adds a {adding} (1, 2, 3 to change)", settings.FAINT_TEXT)
    if world.paused:
        action = "start" if world.elapsed_time == 0 else "continue"
        draw_text(14, settings.WINDOW_HEIGHT - 28, f"Press SPACE to {action}")


# draw everything, call this last
def draw_dashboard(world, stats, learning=None):
    start_2d()
    draw_rect(settings.VIEW_WIDTH, 0, settings.PANEL_WIDTH, settings.WINDOW_HEIGHT, settings.PANEL_COLOR)
    draw_status(world, 768)
    draw_population(world, stats, 728)
    draw_hunting(world, stats, 498)
    draw_learning(learning, 388)
    draw_selected_animal(world.selected_agent, 180)
    for y in (750, 522, 412, 204):
        draw_rect(LEFT, y, RIGHT - LEFT, 1, settings.LINE_COLOR)
    draw_help(world)
    end_2d()
