# run this to test my parts
import math
import os
import sys
import time

# use the OpenGL folder here if it's not installed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import controls
import demo_world
import energy
import overlays
import settings
import vision
from camera import Camera
from dashboard import draw_dashboard
from stats import Stats

world = demo_world.World()
stats = Stats()
camera = Camera()
last_time = time.perf_counter()


# one step
def step(dt):
    vision.update_vision(world)  # vision
    demo_world.move_animals(world, dt)  # Aryan and Himel's part
    demo_world.catch_deer(world)  # Himel's part
    energy.update_energy(world, dt)  # energy
    stats.update(world, dt)  # stats
    demo_world.births_and_deaths(world)  # Himel's part
    world.elapsed_time += dt


# runs all the time
def idle():
    global last_time
    now = time.perf_counter()
    dt = min(now - last_time, 0.05)  # in case a frame is slow
    last_time = now
    if not world.paused:
        steps = math.ceil(world.sim_speed)  # more steps when it's fast
        for _ in range(steps):
            step(dt * world.sim_speed / steps)
    camera.update()
    glutPostRedisplay()


# draw everything, last one is on top
def showScreen():
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    camera.setup()
    demo_world.draw_ground()  # Aryan's part
    overlays.draw_on_ground(world, camera)  # vision cones and trails
    demo_world.draw_things(world, camera)  # Aryan's part
    overlays.draw_energy_bars(world, camera)  # energy bars
    draw_dashboard(world, stats)  # dashboard
    glutSwapBuffers()


# keyboard and mouse
def keyboardListener(key, x, y):
    controls.handle_key(key, world, stats)


def specialKeyListener(key, x, y):
    controls.handle_arrow_key(key, camera)


def mouseListener(button, state, x, y):
    controls.handle_mouse(button, state, x, y, world, camera)


# same as the template
def main():
    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT)
    glutInitWindowPosition(0, 0)
    glutCreateWindow(b"Raiyan's parts: vision, energy and dashboard")

    glutDisplayFunc(showScreen)
    glutKeyboardFunc(keyboardListener)
    glutSpecialFunc(specialKeyListener)
    glutMouseFunc(mouseListener)
    glutIdleFunc(idle)

    glutMainLoop()


if __name__ == "__main__":
    main()
