# vision cones, trails and energy bars
import math

from OpenGL.GL import *

import settings
from dashboard import draw_bar, strip_corners

# line colors
SIGHT_LINES = {
    "nearest_predator": settings.WOLF_COLOR,
    "nearest_prey": settings.DEER_COLOR,
    "nearest_food": settings.FOOD_COLOR,
    "nearest_obstacle": settings.FAINT_TEXT,
}


# line on the ground
def draw_path(points, width, color):
    glColor3f(*color)
    glBegin(GL_QUADS)
    for i in range(len(points) - 1):
        x1, z1 = points[i]
        x2, z2 = points[i + 1]
        for x, z in strip_corners(x1, z1, x2, z2, width):
            glVertex3f(x, 0, z)
    glEnd()


# points on a circle
def arc_points(x, z, radius, start, end, steps):
    points = []
    for i in range(steps + 1):
        angle = start + (end - start) * i / steps
        points.append((x + math.cos(angle) * radius, z + math.sin(angle) * radius))
    return points


# vision cone
def draw_vision_cone(animal, width, color):
    half = animal.vision_angle / 2
    arc = arc_points(animal.x, animal.z, animal.vision_range, animal.angle - half, animal.angle + half, 10)
    middle = (animal.x, animal.z)
    draw_path([middle] + arc + [middle], width, color)


# trail, old dots are darker
def draw_trail(animal, color):
    glPointSize(4)
    glBegin(GL_POINTS)
    for i in range(len(animal.trail)):
        light = 0.4 + 0.6 * i / len(animal.trail)
        glColor3f(color[0] * light, color[1] * light, color[2] * light)
        x, z = animal.trail[i]
        glVertex3f(x, 0, z)
    glEnd()


# selected animal, ring and lines to what it sees
def draw_selected(animal, width):
    for key, color in SIGHT_LINES.items():
        target = animal.perception[key]
        if target:
            draw_path([(animal.x, animal.z), (target.x, target.z)], width, color)
    ring = arc_points(animal.x, animal.z, animal.radius * 1.8, 0, 2 * math.pi, 20)
    draw_path(ring, width, settings.TEXT)


# draw this after the ground, before the animals
def draw_on_ground(world, camera):
    width = camera.distance / 500  # same look at every zoom
    for animal in world.all_agents():
        selected = animal is world.selected_agent
        color = settings.WOLF_COLOR if animal.species == "predator" else settings.DEER_COLOR
        if world.show_trails or selected:
            draw_trail(animal, color)
        if world.show_vision or selected:
            draw_vision_cone(animal, width * 2 if selected else width, color)
    if world.selected_agent:
        draw_selected(world.selected_agent, width * 2)


# energy bars, always face the camera
def draw_energy_bars(world, camera):
    for animal in world.all_agents():
        glPushMatrix()
        glTranslatef(animal.x, settings.BAR_HEIGHT, animal.z)
        glRotatef(camera.turn, 0, 1, 0)
        glRotatef(-camera.tilt, 1, 0, 0)
        draw_bar(-0.8, 0, 1.6, 0.25, animal.energy, settings.MAX_ENERGY)
        glPopMatrix()
