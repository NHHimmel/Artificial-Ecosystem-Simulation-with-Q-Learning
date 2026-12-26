# keyboard and mouse
import math

from OpenGL.GLUT import *

import energy
import settings

# what right click adds
ADD_KEYS = {b"1": "food", b"2": "prey", b"3": "predator"}

# mouse wheel
SCROLL_UP = 3
SCROLL_DOWN = 4


# keyboard
def handle_key(key, world, stats):
    key = key.lower()
    if key == b" ":  # start or pause
        world.paused = not world.paused
    elif key == b"r":  # reset
        world.reset()
        world.paused = True
        stats.reset()
    elif key in (b"+", b"="):  # faster
        world.sim_speed = min(settings.MAX_SPEED, world.sim_speed + settings.SPEED_STEP)
    elif key in (b"-", b"_"):  # slower
        world.sim_speed = max(settings.MIN_SPEED, world.sim_speed - settings.SPEED_STEP)
    elif key == b"v":  # vision cones
        world.show_vision = not world.show_vision
    elif key == b"t":  # trails
        world.show_trails = not world.show_trails
    elif key in ADD_KEYS:
        world.spawn_mode = ADD_KEYS[key]


# arrow keys turn the camera
def handle_arrow_key(key, camera):
    if key == GLUT_KEY_LEFT:
        camera.turn -= 5
    elif key == GLUT_KEY_RIGHT:
        camera.turn += 5
    elif key == GLUT_KEY_UP:
        camera.tilt = min(settings.HIGHEST_TILT, camera.tilt + 3)
    elif key == GLUT_KEY_DOWN:
        camera.tilt = max(settings.LOWEST_TILT, camera.tilt - 3)


# mouse
def handle_mouse(button, state, x, y, world, camera):
    in_view = x < settings.VIEW_WIDTH and y < settings.VIEW_HEIGHT  # not on the dashboard
    if button == GLUT_LEFT_BUTTON and state != GLUT_DOWN:  # let go
        finish_left_click(x, y, world, camera)
    elif state == GLUT_DOWN and in_view:
        if button == GLUT_LEFT_BUTTON:
            camera.drag_start = (x, y)
        elif button == GLUT_RIGHT_BUTTON:  # add something
            add_at_spot(camera.spot_under_mouse(x, y), world)
        elif button == SCROLL_UP:  # zoom in
            camera.zoom(-settings.ZOOM_STEP)
        elif button == SCROLL_DOWN:  # zoom out
            camera.zoom(settings.ZOOM_STEP)


# click or drag
def finish_left_click(x, y, world, camera):
    start = camera.drag_start
    camera.drag_start = None
    if start is None:
        return
    if math.hypot(x - start[0], y - start[1]) < settings.DRAG_PIXELS:
        select_at_spot(camera.spot_under_mouse(x, y, settings.BODY_HEIGHT), world)
    else:
        camera.drag(start, (x, y))


# select the closest animal
def select_at_spot(spot, world):
    world.selected_agent = None
    if spot is None:
        return
    closest = settings.CLICK_REACH
    for animal in world.all_agents():
        distance = math.hypot(animal.x - spot[0], animal.z - spot[1])
        if distance < closest:
            closest = distance
            world.selected_agent = animal


# add a bush, deer or wolf
def add_at_spot(spot, world):
    if spot is None or not energy.is_free(world, spot[0], spot[1]):
        return
    if world.spawn_mode == "food":
        world.foods.append(energy.Food(spot[0], spot[1]))
    else:
        world.add_animal(world.spawn_mode, spot[0], spot[1])
