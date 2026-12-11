# main.py — Entry point, camera, pure-Python ray picking, and simulation loop
# Strictly uses only OpenGL/GLU/GLUT functions present in 3D_OpenGL_Intro.py.
import math
import sys
import time
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import config
from world_state import WorldState, Agent, Food
import physics
from rl_brain import EcosystemRL
import perception_and_ui
import renderer

# Global simulation objects
world = WorldState()
rl_system = EcosystemRL()

# Camera state (orbital 3D camera)
fovY = 45.0
cam_target_x = 0.0
cam_target_z = 0.0
cam_distance = 36.0
cam_pitch_deg = 42.0
cam_yaw_deg = 0.0
camera_pos = (0.0, 24.0, 27.0)

# Timing & key debounce state
_last_frame_time = None
_last_toggle_time = {}


def _get_camera_vectors():
    """Computes current (cam_pos, cam_target) from orbital parameters."""
    pitch = math.radians(cam_pitch_deg)
    yaw = math.radians(cam_yaw_deg)
    horiz = cam_distance * math.cos(pitch)
    cx = cam_target_x + horiz * math.sin(yaw)
    cy = cam_distance * math.sin(pitch)
    cz = cam_target_z + horiz * math.cos(yaw)
    return (cx, cy, cz), (cam_target_x, 0.5, cam_target_z)


def screen_to_ground(mx, my):
    """Pure-Python ray-plane intersection from 2D mouse pixel (mx, my) to ground (y = 0)."""
    cam_pos, cam_target = _get_camera_vectors()
    fwd, right, up = renderer.compute_camera_basis(cam_pos, cam_target)

    w = float(config.WINDOW_WIDTH)
    h = float(config.WINDOW_HEIGHT)
    aspect = w / h
    ndc_x = (2.0 * mx / w) - 1.0
    ndc_y = 1.0 - (2.0 * my / h)
    tan_half = math.tan(math.radians(fovY * 0.5))

    rx = fwd[0] + ndc_x * tan_half * aspect * right[0] + ndc_y * tan_half * up[0]
    ry = fwd[1] + ndc_x * tan_half * aspect * right[1] + ndc_y * tan_half * up[1]
    rz = fwd[2] + ndc_x * tan_half * aspect * right[2] + ndc_y * tan_half * up[2]

    if abs(ry) < 1e-6:
        return None
    t = -cam_pos[1] / ry
    if t <= 0.0:
        return None
    return cam_pos[0] + t * rx, cam_pos[2] + t * rz


def step_simulation(dt):
    """
    Runs one heartbeat of the ecosystem:
      See -> Think -> Move & Collide -> Hunt -> Energy & Food -> See -> Learn -> Cleanup -> Effects
    """
    perception_and_ui.update_perception(world)
    actions = rl_system.decide_actions(world)

    for agent in world.all_agents():
        physics.apply_action_and_move(agent, actions[agent.id], dt, world)
        physics.resolve_environment_collisions(agent, world)

    physics.resolve_hunting(world)
    perception_and_ui.update_food_and_energy(world, dt)
    perception_and_ui.update_perception(world)
    rl_system.update_policies(world, dt)
    physics.cleanup_dead_agents(world)
    physics.update_particles(world, dt)

    world.elapsed_time += dt
    world.record_history(dt)

    if world.day_cycle_enabled:
        world.time_of_day = (world.time_of_day + dt * 0.012) % 1.0


def setupCamera():
    """Configures perspective projection and gluLookAt view (matching 3D_OpenGL_Intro.py)."""
    global camera_pos
    cam_pos, cam_target = _get_camera_vectors()
    camera_pos = cam_pos

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    aspect = float(config.WINDOW_WIDTH) / float(config.WINDOW_HEIGHT)  # 1000 / 800 = 1.25
    gluPerspective(fovY, aspect, 0.5, 220.0)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    gluLookAt(
        cam_pos[0], cam_pos[1], cam_pos[2],
        cam_target[0], cam_target[1], cam_target[2],
        0.0, 1.0, 0.0,
    )
    return cam_pos, cam_target


def showScreen():
    """Display function: clears buffers, sets up camera, draws 3D world and 2D HUD."""
    global cam_target_x, cam_target_z

    if world.follow_selected and world.selected_agent is not None:
        cam_target_x += (world.selected_agent.x - cam_target_x) * 0.14
        cam_target_z += (world.selected_agent.z - cam_target_z) * 0.14

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    glViewport(0, 0, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

    cam_pos, cam_target = setupCamera()

    renderer.draw_world(
        world,
        cam_pos,
        cam_target,
        config.WINDOW_WIDTH,
        config.WINDOW_HEIGHT,
        ground_overlay_fn=perception_and_ui.draw_vision_and_trails,
    )
    perception_and_ui.draw_dashboard(world, rl_system, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

    glutSwapBuffers()


def idle():
    """Continuous idle callback (matches 3D_OpenGL_Intro.py) driving real-time simulation."""
    global _last_frame_time
    now = time.perf_counter()
    if _last_frame_time is None:
        _last_frame_time = now
    dt = min(0.05, now - _last_frame_time)
    _last_frame_time = now

    if not world.paused and dt > 0.0:
        sub_steps = max(1, int(round(world.sim_speed)))
        step_dt = (dt * world.sim_speed) / sub_steps
        for _ in range(sub_steps):
            step_simulation(step_dt)

    glutPostRedisplay()


def _can_toggle(key_name, cooldown=0.18):
    """Prevents OS key auto-repeat from double-flipping toggle keys like Space."""
    now = time.perf_counter()
    prev = _last_toggle_time.get(key_name, 0.0)
    if now - prev < cooldown:
        return False
    _last_toggle_time[key_name] = now
    return True


def keyboardListener(key, x, y):
    """Handles keyboard controls for simulation speed, pause, toggles, pan, orbit, and spawn mode."""
    global cam_target_x, cam_target_z, cam_yaw_deg, cam_distance

    yaw = math.radians(cam_yaw_deg)
    pan_step = 1.6
    fwd_x, fwd_z = -math.sin(yaw), -math.cos(yaw)
    right_x, right_z = math.cos(yaw), -math.sin(yaw)

    if key == b" ":
        if _can_toggle("space"):
            world.paused = not world.paused
    elif key in (b"r", b"R"):
        if _can_toggle("reset"):
            world.reset()
    elif key in (b"k", b"K"):
        if _can_toggle("reset_rl"):
            rl_system.reset()
            world.reset()
    elif key in (b"+", b"="):
        world.sim_speed = min(6.0, world.sim_speed + 0.5)
    elif key in (b"-", b"_"):
        world.sim_speed = max(0.5, world.sim_speed - 0.5)
    elif key in (b"v", b"V"):
        if _can_toggle("vision"):
            world.show_vision = not world.show_vision
    elif key in (b"t", b"T"):
        if _can_toggle("trails"):
            world.show_trails = not world.show_trails
    elif key in (b"h", b"H"):
        if _can_toggle("bars"):
            world.show_health_bars = not world.show_health_bars
    elif key in (b"f", b"F"):
        if _can_toggle("follow"):
            world.follow_selected = not world.follow_selected
            if world.follow_selected and world.selected_agent is None and world.all_agents():
                world.selected_agent = world.predators[0] if world.predators else world.prey[0]
                cam_distance = min(cam_distance, 18.0)
    elif key in (b"l", b"L"):
        if _can_toggle("day"):
            world.day_cycle_enabled = not world.day_cycle_enabled
    elif key in (b"w", b"W"):
        world.follow_selected = False
        cam_target_x += fwd_x * pan_step
        cam_target_z += fwd_z * pan_step
    elif key in (b"s", b"S"):
        world.follow_selected = False
        cam_target_x -= fwd_x * pan_step
        cam_target_z -= fwd_z * pan_step
    elif key in (b"a", b"A"):
        world.follow_selected = False
        cam_target_x -= right_x * pan_step
        cam_target_z -= right_z * pan_step
    elif key in (b"d", b"D"):
        world.follow_selected = False
        cam_target_x += right_x * pan_step
        cam_target_z += right_z * pan_step
    elif key in (b"q", b"Q"):
        cam_yaw_deg = (cam_yaw_deg - 6.0) % 360.0
    elif key in (b"e", b"E"):
        cam_yaw_deg = (cam_yaw_deg + 6.0) % 360.0
    elif key == b"[":
        cam_distance = max(10.0, cam_distance - 2.5)
    elif key == b"]":
        cam_distance = min(82.0, cam_distance + 2.5)
    elif key == b"1":
        world.spawn_mode = "food"
    elif key == b"2":
        world.spawn_mode = "prey"
    elif key == b"3":
        world.spawn_mode = "predator"
    elif key == b"\x1b":
        sys.exit(0)

    limit = config.WORLD_HALF_SIZE + 5.0
    cam_target_x = max(-limit, min(limit, cam_target_x))
    cam_target_z = max(-limit, min(limit, cam_target_z))


def specialKeyListener(key, x, y):
    """Handles arrow keys for camera orbit (Left/Right) and tilt pitch (Up/Down)."""
    global cam_yaw_deg, cam_pitch_deg
    if key == GLUT_KEY_LEFT:
        cam_yaw_deg = (cam_yaw_deg - 6.0) % 360.0
    elif key == GLUT_KEY_RIGHT:
        cam_yaw_deg = (cam_yaw_deg + 6.0) % 360.0
    elif key == GLUT_KEY_UP:
        cam_pitch_deg = min(82.0, cam_pitch_deg + 4.0)
    elif key == GLUT_KEY_DOWN:
        cam_pitch_deg = max(16.0, cam_pitch_deg - 4.0)


def mouseListener(button, state, x, y):
    """Left-click inspects an animal; right-click spawns Food/Prey/Predator; scroll zooms."""
    global cam_distance

    if button == 3 and state == GLUT_DOWN:
        cam_distance = max(10.0, cam_distance - 3.0)
        return
    elif button == 4 and state == GLUT_DOWN:
        cam_distance = min(82.0, cam_distance + 3.0)
        return

    if button == GLUT_LEFT_BUTTON and state == GLUT_DOWN:
        pt = screen_to_ground(x, y)
        if pt:
            gx, gz = pt
            closest, best_d = None, 2.8
            for a in world.all_agents():
                d = math.hypot(a.x - gx, a.z - gz)
                if d < best_d:
                    best_d, closest = d, a
            world.selected_agent = closest

    elif button == GLUT_RIGHT_BUTTON and state == GLUT_DOWN:
        pt = screen_to_ground(x, y)
        if pt:
            gx, gz = pt
            limit = config.WORLD_HALF_SIZE - 1.5
            if abs(gx) <= limit and abs(gz) <= limit:
                if world.spawn_mode == "food":
                    world.foods.append(Food(gx, gz))
                elif world.spawn_mode == "prey":
                    world.prey.append(Agent("prey", gx, gz, generation=world.max_generation))
                elif world.spawn_mode == "predator":
                    world.predators.append(Agent("predator", gx, gz, generation=world.max_generation))


def main():
    renderer.init_renderer()

    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    glutInitWindowPosition(0, 0)
    glutCreateWindow(config.WINDOW_TITLE)

    glutDisplayFunc(showScreen)
    glutKeyboardFunc(keyboardListener)
    glutSpecialFunc(specialKeyListener)
    glutMouseFunc(mouseListener)
    glutIdleFunc(idle)

    glutMainLoop()


if __name__ == "__main__":
    main()
