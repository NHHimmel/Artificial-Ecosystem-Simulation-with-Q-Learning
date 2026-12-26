# camera
import math

from OpenGL.GL import *
from OpenGL.GLU import *

import settings


class Camera:
    def __init__(self):
        self.x, self.z = 0, 0  # looks at this spot
        self.goal_x, self.goal_z = 0, 0  # goes here after a drag
        self.distance = 62
        self.turn = 0  # degrees
        self.tilt = 50  # degrees
        self.drag_start = None  # where the left click started

    # forward, right and up of the camera
    def directions(self):
        turn = math.radians(self.turn)
        tilt = math.radians(self.tilt)
        forward = (-math.cos(tilt) * math.sin(turn), -math.sin(tilt), -math.cos(tilt) * math.cos(turn))
        right = (math.cos(turn), 0, -math.sin(turn))
        up = (-math.sin(tilt) * math.sin(turn), math.cos(tilt), -math.sin(tilt) * math.cos(turn))
        return forward, right, up

    # where the camera is
    def position(self):
        forward, _, _ = self.directions()
        x = self.x - forward[0] * self.distance
        y = -forward[1] * self.distance
        z = self.z - forward[2] * self.distance
        return x, y, z

    # same as setupCamera in the template
    def setup(self):
        glViewport(0, settings.HELP_HEIGHT, settings.VIEW_WIDTH, settings.VIEW_HEIGHT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(settings.FOV, settings.VIEW_WIDTH / settings.VIEW_HEIGHT, 1, 500)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        x, y, z = self.position()
        gluLookAt(x, y, z, self.x, 0, self.z, 0, 1, 0)

    # mouse to a spot on the ground
    def spot_under_mouse(self, mouse_x, mouse_y, height=0):
        middle_x = settings.VIEW_WIDTH / 2
        middle_y = settings.VIEW_HEIGHT / 2
        pixel = math.tan(math.radians(settings.FOV / 2)) / middle_y  # size of 1 pixel
        go_right = (mouse_x - middle_x) * pixel
        go_up = (middle_y - mouse_y) * pixel

        forward, right, up = self.directions()
        ray_x = forward[0] + right[0] * go_right + up[0] * go_up
        ray_y = forward[1] + right[1] * go_right + up[1] * go_up
        ray_z = forward[2] + right[2] * go_right + up[2] * go_up
        if ray_y >= 0:  # sky
            return None

        x, y, z = self.position()
        length = (y - height) / -ray_y  # how far to the ground
        return x + ray_x * length, z + ray_z * length

    # zoom
    def zoom(self, amount):
        self.distance = max(settings.NEAREST_ZOOM, min(settings.FURTHEST_ZOOM, self.distance + amount))

    # drag to move the camera
    def drag(self, start, end):
        from_spot = self.spot_under_mouse(start[0], start[1])
        to_spot = self.spot_under_mouse(end[0], end[1])
        if from_spot is None or to_spot is None:
            return
        limit = settings.WORLD_HALF_SIZE
        self.goal_x = max(-limit, min(limit, self.x + from_spot[0] - to_spot[0]))
        self.goal_z = max(-limit, min(limit, self.z + from_spot[1] - to_spot[1]))

    # move smoothly
    def update(self):
        self.x += (self.goal_x - self.x) * 0.15
        self.z += (self.goal_z - self.z) * 0.15
