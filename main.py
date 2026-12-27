import ctypes
import ctypes.wintypes
import math
import sys
import time
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import config
from world_state import WorldState, Agent, Food
import physics
from rl_brain import EcosystemLearning
import perception_and_ui
import renderer

world = WorldState()
learning = EcosystemLearning()

vertical_view_angle = 45.0
camera_target_x = 0.0
camera_target_z = 0.0
camera_distance = 36.0
camera_tilt = 42.0
camera_orbit = 0.0

window_width = config.WINDOW_WIDTH
window_height = config.WINDOW_HEIGHT
_window_handle = None
_last_frame_time = None
_last_toggle_time = {}


def _sync_window_size():
    """Keep the drawing area and mouse positions aligned after resizing."""
    global window_width, window_height
    if _window_handle and sys.platform == "win32":
        rect = ctypes.wintypes.RECT()
        if ctypes.windll.user32.GetClientRect(_window_handle, ctypes.byref(rect)):
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if width > 0 and height > 0:
                window_width, window_height = width, height


def _camera_position_and_target():
    pitch = math.radians(camera_tilt)
    yaw = math.radians(camera_orbit)
    horizontal_distance = camera_distance * math.cos(pitch)
    camera_x = camera_target_x + horizontal_distance * math.sin(yaw)
    camera_y = camera_distance * math.sin(pitch)
    camera_z = camera_target_z + horizontal_distance * math.cos(yaw)
    return (camera_x, camera_y, camera_z), (camera_target_x, 0.5, camera_target_z)


def screen_to_ground(mouse_x, mouse_y):
    # Follow the line from the camera through the mouse pointer to the ground.
    _sync_window_size()
    camera_position, camera_target = _camera_position_and_target()
    forward, right, up = renderer.camera_directions(camera_position, camera_target)

    aspect = float(window_width) / float(max(1, window_height))
    screen_x = (2.0 * mouse_x / float(max(1, window_width))) - 1.0
    screen_y = 1.0 - (2.0 * mouse_y / float(max(1, window_height)))
    view_scale = math.tan(math.radians(vertical_view_angle * 0.5))

    ray_x = forward[0] + screen_x * view_scale * aspect * right[0] + screen_y * view_scale * up[0]
    ray_y = forward[1] + screen_x * view_scale * aspect * right[1] + screen_y * view_scale * up[1]
    ray_z = forward[2] + screen_x * view_scale * aspect * right[2] + screen_y * view_scale * up[2]

    if abs(ray_y) < 1e-6:
        return None
    distance = -camera_position[1] / ray_y
    if distance <= 0.0:
        return None
    return camera_position[0] + distance * ray_x, camera_position[2] + distance * ray_z


def step_simulation(seconds):
    # Everyone chooses a move from the same view of the world.
    perception_and_ui.update_perception(world)
    actions = learning.decide_actions(world)

    for agent in world.all_agents():
        physics.apply_action_and_move(agent, actions[agent.id], seconds, world)

    physics.resolve_hunting(world, seconds)
    perception_and_ui.update_food_and_energy(world, seconds)
    perception_and_ui.update_perception(world)
    # Learn the result of each move before removing animals that died.
    learning.update_policies(world, seconds)
    physics.cleanup_dead_agents(world)
    physics.update_particles(world, seconds)

    world.elapsed_time += seconds
    world.record_history(seconds)

    if world.day_cycle_enabled:
        world.time_of_day = (world.time_of_day + seconds * 0.012) % 1.0


def setupCamera():
    camera_position, camera_target = _camera_position_and_target()

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(vertical_view_angle, float(window_width) / float(max(1, window_height)), 0.5, 220.0)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    gluLookAt(
        camera_position[0],
        camera_position[1],
        camera_position[2],
        camera_target[0],
        camera_target[1],
        camera_target[2],
        0.0,
        1.0,
        0.0,
    )
    return camera_position, camera_target


def showScreen():
    global camera_target_x, camera_target_z

    _sync_window_size()

    if world.follow_selected and world.selected_agent is not None:
        camera_target_x += (world.selected_agent.x - camera_target_x) * 0.14
        camera_target_z += (world.selected_agent.z - camera_target_z) * 0.14

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    glViewport(0, 0, window_width, window_height)

    camera_position, camera_target = setupCamera()

    renderer.draw_world(
        world,
        camera_position,
        camera_target,
        window_width,
        window_height,
        draw_trails=perception_and_ui.draw_trails_and_selection,
        draw_vision=perception_and_ui.draw_vision,
    )
    perception_and_ui.draw_dashboard(world, learning, window_width, window_height)

    glutSwapBuffers()


def idle():
    global _last_frame_time
    now = time.perf_counter()
    if _last_frame_time is None:
        _last_frame_time = now
    seconds = min(0.05, now - _last_frame_time)
    _last_frame_time = now

    if not world.paused and seconds > 0.0:
        # Short steps keep turns smooth when running at high speed.
        steps = max(1, int(round(world.simulation_speed)))
        step_seconds = (seconds * world.simulation_speed) / steps
        for _ in range(steps):
            step_simulation(step_seconds)

    glutPostRedisplay()


def _can_toggle(key_name, cooldown=0.18):
    now = time.perf_counter()
    if now - _last_toggle_time.get(key_name, 0.0) < cooldown:
        return False
    _last_toggle_time[key_name] = now
    return True


def keyboardListener(key, x, y):
    global camera_target_x, camera_target_z, camera_orbit, camera_distance

    yaw = math.radians(camera_orbit)
    pan_step = 1.6
    forward_x, forward_z = -math.sin(yaw), -math.cos(yaw)
    right_x, right_z = math.cos(yaw), -math.sin(yaw)

    if key == b" ":
        if _can_toggle("space"):
            world.paused = not world.paused
    elif key in (b"r", b"R"):
        if _can_toggle("reset"):
            world.reset()
    elif key in (b"k", b"K"):
        if _can_toggle("reset_rl"):
            learning.reset()
            world.reset()
    elif key in (b"+", b"="):
        world.simulation_speed = min(6.0, world.simulation_speed + 0.5)
    elif key in (b"-", b"_"):
        world.simulation_speed = max(0.5, world.simulation_speed - 0.5)
    elif key in (b"v", b"V"):
        if _can_toggle("vision"):
            world.show_vision = not world.show_vision
    elif key in (b"t", b"T"):
        if _can_toggle("trails"):
            world.show_trails = not world.show_trails
    elif key in (b"h", b"H"):
        if _can_toggle("bars"):
            world.show_energy_bars = not world.show_energy_bars
    elif key in (b"f", b"F"):
        if _can_toggle("follow"):
            world.follow_selected = not world.follow_selected
            if world.follow_selected and world.selected_agent is None and world.all_agents():
                world.selected_agent = world.predators[0] if world.predators else world.prey[0]
                camera_distance = min(camera_distance, 18.0)
    elif key in (b"l", b"L"):
        if _can_toggle("day"):
            world.day_cycle_enabled = not world.day_cycle_enabled
    elif key in (b"w", b"W"):
        world.follow_selected = False
        camera_target_x += forward_x * pan_step
        camera_target_z += forward_z * pan_step
    elif key in (b"s", b"S"):
        world.follow_selected = False
        camera_target_x -= forward_x * pan_step
        camera_target_z -= forward_z * pan_step
    elif key in (b"a", b"A"):
        world.follow_selected = False
        camera_target_x -= right_x * pan_step
        camera_target_z -= right_z * pan_step
    elif key in (b"d", b"D"):
        world.follow_selected = False
        camera_target_x += right_x * pan_step
        camera_target_z += right_z * pan_step
    elif key in (b"q", b"Q"):
        camera_orbit = (camera_orbit - 6.0) % 360.0
    elif key in (b"e", b"E"):
        camera_orbit = (camera_orbit + 6.0) % 360.0
    elif key == b"[":
        camera_distance = max(10.0, camera_distance - 2.5)
    elif key == b"]":
        camera_distance = min(82.0, camera_distance + 2.5)
    elif key == b"1":
        world.spawn_mode = "food"
    elif key == b"2":
        world.spawn_mode = "prey"
    elif key == b"3":
        world.spawn_mode = "predator"
    elif key == b"\x1b":
        sys.exit(0)

    limit = config.WORLD_HALF_SIZE + 5.0
    camera_target_x = max(-limit, min(limit, camera_target_x))
    camera_target_z = max(-limit, min(limit, camera_target_z))


def specialKeyListener(key, x, y):
    global camera_orbit, camera_tilt
    if key == GLUT_KEY_LEFT:
        camera_orbit = (camera_orbit - 6.0) % 360.0
    elif key == GLUT_KEY_RIGHT:
        camera_orbit = (camera_orbit + 6.0) % 360.0
    elif key == GLUT_KEY_UP:
        camera_tilt = min(82.0, camera_tilt + 4.0)
    elif key == GLUT_KEY_DOWN:
        camera_tilt = max(16.0, camera_tilt - 4.0)


def mouseListener(button, state, x, y):
    global camera_distance

    if button == 3 and state == GLUT_DOWN:
        camera_distance = max(10.0, camera_distance - 3.0)
        return
    elif button == 4 and state == GLUT_DOWN:
        camera_distance = min(82.0, camera_distance + 3.0)
        return

    if button == GLUT_LEFT_BUTTON and state == GLUT_DOWN:
        point = screen_to_ground(x, y)
        if point:
            ground_x, ground_z = point
            closest, best_distance = None, 2.8
            for animal in world.all_agents():
                distance = math.hypot(animal.x - ground_x, animal.z - ground_z)
                if distance < best_distance:
                    best_distance, closest = distance, animal
            world.selected_agent = closest

    elif button == GLUT_RIGHT_BUTTON and state == GLUT_DOWN:
        point = screen_to_ground(x, y)
        if point:
            ground_x, ground_z = point
            spawn_radius = {
                "food": config.FOOD_RADIUS,
                "prey": config.PREY_RADIUS,
                "predator": config.PREDATOR_RADIUS,
            }[world.spawn_mode]
            if world.can_spawn(ground_x, ground_z, spawn_radius):
                if world.spawn_mode == "food":
                    world.foods.append(Food(ground_x, ground_z))
                elif world.spawn_mode == "prey":
                    world.prey.append(Agent("prey", ground_x, ground_z, generation=world.max_generation))
                elif world.spawn_mode == "predator":
                    world.predators.append(
                        Agent("predator", ground_x, ground_z, generation=world.max_generation)
                    )


def main():
    global _window_handle
    renderer.init_renderer()

    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    glutInitWindowPosition(0, 0)
    glutCreateWindow(config.WINDOW_TITLE)

    if sys.platform == "win32":
        window_title = config.WINDOW_TITLE.decode("utf-8", errors="ignore")
        _window_handle = ctypes.windll.user32.GetActiveWindow() or ctypes.windll.user32.FindWindowW(
            None, window_title
        )

    glutDisplayFunc(showScreen)
    glutKeyboardFunc(keyboardListener)
    glutSpecialFunc(specialKeyListener)
    glutMouseFunc(mouseListener)
    glutIdleFunc(idle)

    glutMainLoop()


if __name__ == "__main__":
    main()
