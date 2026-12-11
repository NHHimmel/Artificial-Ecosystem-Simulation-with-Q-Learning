# main.py — Entry point, orbital/follow camera, lighting, simulation loop, and input handling
import math
import sys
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

# Camera state (orbital angled 3D view)
cam_target_x = 0.0
cam_target_z = 0.0
cam_distance = 36.0
cam_pitch_deg = 42.0
cam_yaw_deg = 0.0

# Mouse state
win_w, win_h = config.WINDOW_WIDTH, config.WINDOW_HEIGHT
is_dragging = False
drag_moved = False
last_mouse_x, last_mouse_y = 0, 0
cached_modelview = None
cached_projection = None
cached_viewport = None


def init():
    glClearColor(0.45, 0.68, 0.88, 1.0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_LIGHT1)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_SMOOTH)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    # Pre-generate (if needed) and load all Wavefront .obj/.mtl meshes into display lists
    renderer.init_renderer(world)


def screen_to_ground(mx, my):
    """Converts a 2D mouse click into a 3D (x, z) point on the ground plane (y = 0)."""
    if cached_modelview is None:
        return None
    gl_y = cached_viewport[3] - my
    near_pt = gluUnProject(mx, gl_y, 0.0, cached_modelview, cached_projection, cached_viewport)
    far_pt = gluUnProject(mx, gl_y, 1.0, cached_modelview, cached_projection, cached_viewport)
    dy = far_pt[1] - near_pt[1]
    if abs(dy) < 1e-6:
        return None
    t = -near_pt[1] / dy
    gx = near_pt[0] + t * (far_pt[0] - near_pt[0])
    gz = near_pt[2] + t * (far_pt[2] - near_pt[2])
    return gx, gz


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


def display():
    global cached_modelview, cached_projection, cached_viewport, cam_target_x, cam_target_z

    # Smoothly follow selected agent when Follow Camera [F] is enabled
    if world.follow_selected and world.selected_agent is not None:
        cam_target_x += (world.selected_agent.x - cam_target_x) * 0.14
        cam_target_z += (world.selected_agent.z - cam_target_z) * 0.14

    renderer.apply_lighting(world)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45.0, win_w / max(1, win_h), 0.5, 220.0)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    pitch = math.radians(cam_pitch_deg)
    yaw = math.radians(cam_yaw_deg)
    horiz = cam_distance * math.cos(pitch)
    cam_x = cam_target_x + horiz * math.sin(yaw)
    cam_y = cam_distance * math.sin(pitch)
    cam_z = cam_target_z + horiz * math.cos(yaw)
    gluLookAt(cam_x, cam_y, cam_z, cam_target_x, 0.5, cam_target_z, 0.0, 1.0, 0.0)

    # Re-apply directional lights in view space so sun stays anchored in world space
    renderer.apply_lighting(world)

    # Cache matrices so mouse clicks can find ground coordinates
    cached_modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
    cached_projection = glGetDoublev(GL_PROJECTION_MATRIX)
    cached_viewport = glGetIntegerv(GL_VIEWPORT)

    renderer.draw_world(world)
    perception_and_ui.draw_vision_and_trails(world)
    perception_and_ui.draw_dashboard(world, rl_system, win_w, win_h)

    glutSwapBuffers()


def timer_loop(_value):
    if not world.paused:
        base_dt = 1.0 / config.FPS
        sub_steps = max(1, int(round(world.sim_speed)))
        step_dt = (base_dt * world.sim_speed) / sub_steps
        for _ in range(sub_steps):
            step_simulation(step_dt)

    glutPostRedisplay()
    glutTimerFunc(int(1000 / config.FPS), timer_loop, 0)


def reshape(w, h):
    global win_w, win_h
    win_w, win_h = max(1, w), max(1, h)
    glViewport(0, 0, win_w, win_h)


def keyboard(key, _x, _y):
    global cam_yaw_deg, cam_pitch_deg, cam_distance

    if key == b" ":
        world.paused = not world.paused
    elif key in (b"r", b"R"):
        world.reset()
    elif key in (b"k", b"K"):
        rl_system.reset()
        world.reset()
    elif key in (b"+", b"="):
        world.sim_speed = min(6.0, world.sim_speed + 0.5)
    elif key in (b"-", b"_"):
        world.sim_speed = max(0.5, world.sim_speed - 0.5)
    elif key in (b"v", b"V"):
        world.show_vision = not world.show_vision
    elif key in (b"t", b"T"):
        world.show_trails = not world.show_trails
    elif key in (b"h", b"H"):
        world.show_health_bars = not world.show_health_bars
    elif key in (b"f", b"F"):
        world.follow_selected = not world.follow_selected
        if world.follow_selected and world.selected_agent is None and world.all_agents():
            world.selected_agent = world.predators[0] if world.predators else world.prey[0]
            cam_distance = min(cam_distance, 18.0)
    elif key in (b"l", b"L"):
        world.day_cycle_enabled = not world.day_cycle_enabled
    elif key in (b"q", b"Q"):
        cam_yaw_deg = (cam_yaw_deg - 6.0) % 360.0
    elif key in (b"e", b"E"):
        cam_yaw_deg = (cam_yaw_deg + 6.0) % 360.0
    elif key in (b"w", b"W"):
        cam_pitch_deg = min(82.0, cam_pitch_deg + 4.0)
    elif key in (b"s", b"S"):
        cam_pitch_deg = max(16.0, cam_pitch_deg - 4.0)
    elif key == b"[":
        cam_distance = max(10.0, cam_distance - 2.5)
    elif key == b"]":
        cam_distance = min(88.0, cam_distance + 2.5)
    elif key == b"1":
        world.spawn_mode = "food"
    elif key == b"2":
        world.spawn_mode = "prey"
    elif key == b"3":
        world.spawn_mode = "predator"
    elif key == b"\x1b":  # Escape key
        sys.exit(0)


def special_keys(key, _x, _y):
    global cam_yaw_deg, cam_pitch_deg
    if key == GLUT_KEY_LEFT:
        cam_yaw_deg = (cam_yaw_deg - 6.0) % 360.0
    elif key == GLUT_KEY_RIGHT:
        cam_yaw_deg = (cam_yaw_deg + 6.0) % 360.0
    elif key == GLUT_KEY_UP:
        cam_pitch_deg = min(82.0, cam_pitch_deg + 4.0)
    elif key == GLUT_KEY_DOWN:
        cam_pitch_deg = max(16.0, cam_pitch_deg - 4.0)


def mouse_click(button, state, x, y):
    global is_dragging, drag_moved, last_mouse_x, last_mouse_y, cam_distance

    # Mouse scroll zoom (FreeGLUT buttons 3 & 4)
    if button == 3 and state == GLUT_DOWN:
        cam_distance = max(10.0, cam_distance - 3.0)
        return
    elif button == 4 and state == GLUT_DOWN:
        cam_distance = min(88.0, cam_distance + 3.0)
        return

    if button == GLUT_LEFT_BUTTON:
        if state == GLUT_DOWN:
            is_dragging = True
            drag_moved = False
            last_mouse_x, last_mouse_y = x, y
        elif state == GLUT_UP:
            is_dragging = False
            # If the user clicked without dragging, select the nearest agent
            if not drag_moved:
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


def mouse_drag(x, y):
    global last_mouse_x, last_mouse_y, cam_target_x, cam_target_z, drag_moved
    if is_dragging:
        dx = x - last_mouse_x
        dy = y - last_mouse_y
        if abs(dx) > 2 or abs(dy) > 2:
            drag_moved = True
            world.follow_selected = False
        pan_scale = cam_distance * 0.0018
        yaw = math.radians(cam_yaw_deg)
        # Pan aligned to current camera orbit angle
        right_x, right_z = math.cos(yaw), -math.sin(yaw)
        fwd_x, fwd_z = math.sin(yaw), math.cos(yaw)
        cam_target_x -= (dx * right_x + dy * fwd_x) * pan_scale
        cam_target_z -= (dx * right_z + dy * fwd_z) * pan_scale
        limit = config.WORLD_HALF_SIZE + 6.0
        cam_target_x = max(-limit, min(limit, cam_target_x))
        cam_target_z = max(-limit, min(limit, cam_target_z))
        last_mouse_x, last_mouse_y = x, y


def main():
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH)
    glutInitWindowSize(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    glutCreateWindow(config.WINDOW_TITLE)

    init()
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutKeyboardFunc(keyboard)
    glutSpecialFunc(special_keys)
    glutMouseFunc(mouse_click)
    glutMotionFunc(mouse_drag)
    glutTimerFunc(16, timer_loop, 0)

    glutMainLoop()


if __name__ == "__main__":
    main()
