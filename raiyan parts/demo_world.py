# test world so my parts can run
# Aryan and Himel's parts will replace this
import math
import random

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import energy
import settings
import vision
from overlays import draw_path

# start, min and max
START_WOLVES, FEWEST_WOLVES, MOST_WOLVES = 4, 2, 7
START_DEER, FEWEST_DEER, MOST_DEER = 14, 5, 24
TURN_SPEED = 3.4  # radians per second
SPRINT_SPEED = 1.45  # times faster
HUNGRY = 45  # wolves hunt below this
BIRTH_ENERGY = 90  # gets a baby above this
BIRTH_COST = 45


# tree or rock
class Obstacle:
    def __init__(self, x, z, kind):
        self.x = x
        self.z = z
        self.kind = kind
        self.radius = random.uniform(1, 1.8)


# wolf or deer
class Animal:
    count = 0

    def __init__(self, species, x, z):
        Animal.count += 1
        self.id = Animal.count
        self.species = species
        self.x = x
        self.z = z
        self.angle = random.uniform(0, 2 * math.pi)
        self.alive = True
        self.sprinting = False
        self.speed = 0
        if species == "predator":
            self.radius = 0.85
            self.normal_speed = 5.95
            self.vision_range = settings.WOLF_VISION_RANGE
            self.vision_angle = math.radians(settings.WOLF_VISION_ANGLE)
        else:
            self.radius = 0.65
            self.normal_speed = 5.6
            self.vision_range = settings.DEER_VISION_RANGE
            self.vision_angle = math.radians(settings.DEER_VISION_ANGLE)
        self.vision_range *= random.uniform(0.9, 1.1)

        self.energy = random.uniform(60, 85)
        self.health = settings.MAX_HEALTH
        self.perception = dict(vision.NOTHING_SEEN)
        self.trail = []
        self.captures = 0
        self.food_eaten = 0


# world
class World:
    def __init__(self):
        self.sim_speed = 1
        self.show_vision = True
        self.show_trails = True
        self.spawn_mode = "food"
        self.reset()

    # new random world
    def reset(self):
        self.paused = True
        self.selected_agent = None
        self.elapsed_time = 0
        self.food_spawn_timer = 0
        self.total_captures = 0
        self.total_food_eaten = 0
        self.total_starvations = 0

        self.predators = []
        self.prey = []
        self.foods = []
        self.obstacles = []
        for i in range(12):
            x, z = energy.random_free_spot(self)
            while max(abs(x), abs(z)) > 18:
                x, z = energy.random_free_spot(self)
            self.obstacles.append(Obstacle(x, z, "rock" if i % 3 == 0 else "tree"))
        for _ in range(settings.START_FOOD):
            x, z = energy.random_free_spot(self)
            self.foods.append(energy.Food(x, z))
        for _ in range(START_WOLVES):
            self.add_animal("predator", *energy.random_free_spot(self))
        for _ in range(START_DEER):
            self.add_animal("prey", *energy.random_free_spot(self))

    def all_agents(self):
        return self.predators + self.prey

    def add_animal(self, species, x, z):
        group = self.predators if species == "predator" else self.prey
        group.append(Animal(species, x, z))


# simple rules, no learning
def choose_turn(animal, time):
    sees = animal.perception
    wolf, deer, bush, obstacle = (sees["nearest_predator"], sees["nearest_prey"],
                                  sees["nearest_food"], sees["nearest_obstacle"])
    animal.sprinting = False
    if sees["obstacle_ahead"] and obstacle:  # go around
        return -1 if vision.angle_to(animal, obstacle) > 0 else 1
    if animal.species == "predator" and deer and animal.energy < HUNGRY:  # hunt
        animal.sprinting = True
        return vision.angle_to(animal, deer)
    if animal.species == "prey" and bush and not wolf:  # eat
        return vision.angle_to(animal, bush)
    if sees["wall_ahead"]:  # back to the middle
        middle = math.atan2(-animal.z, -animal.x) - animal.angle
        return (middle + math.pi) % (2 * math.pi) - math.pi
    if animal.species == "prey" and wolf:  # run away
        animal.sprinting = True
        return -1 if vision.angle_to(animal, wolf) > 0 else 1
    return math.sin(time + animal.id)  # just walk around


# movement
def move_animals(world, dt):
    for animal in world.all_agents():
        most = TURN_SPEED * dt
        animal.angle += max(-most, min(most, choose_turn(animal, world.elapsed_time)))
        animal.speed = animal.normal_speed * (SPRINT_SPEED if animal.sprinting else 1)
        animal.x += math.cos(animal.angle) * animal.speed * dt
        animal.z += math.sin(animal.angle) * animal.speed * dt

        # stay out of trees and rocks
        for obstacle in world.obstacles:
            away_x = animal.x - obstacle.x
            away_z = animal.z - obstacle.z
            distance = math.hypot(away_x, away_z)
            touching = animal.radius + obstacle.radius
            if 0 < distance < touching:
                animal.x = obstacle.x + away_x / distance * touching
                animal.z = obstacle.z + away_z / distance * touching
        limit = settings.WORLD_HALF_SIZE - animal.radius
        animal.x = max(-limit, min(limit, animal.x))
        animal.z = max(-limit, min(limit, animal.z))


# wolf catches deer
def catch_deer(world):
    for wolf in world.predators:
        for deer in world.prey:
            distance = math.hypot(wolf.x - deer.x, wolf.z - deer.z)
            if deer.alive and wolf.energy < HUNGRY and distance < wolf.radius + deer.radius:
                deer.alive = False
                wolf.captures += 1
                world.total_captures += 1
                energy.feed(wolf, settings.ENERGY_FROM_PREY)


# births and deaths
def births_and_deaths(world):
    world.predators = [wolf for wolf in world.predators if wolf.alive]
    world.prey = [deer for deer in world.prey if deer.alive]
    for animal in world.all_agents():
        if animal.species == "predator":
            room = len(world.predators) < MOST_WOLVES
        else:
            room = len(world.prey) < MOST_DEER
        if room and animal.energy > BIRTH_ENERGY:
            animal.energy -= BIRTH_COST
            world.add_animal(animal.species, animal.x + random.uniform(-2, 2), animal.z + random.uniform(-2, 2))
    if len(world.predators) < FEWEST_WOLVES:
        world.add_animal("predator", *energy.random_free_spot(world))
    if len(world.prey) < FEWEST_DEER:
        world.add_animal("prey", *energy.random_free_spot(world))


# drawing
quadric = gluNewQuadric()


def draw_square(x, z, size):
    glVertex3f(x, 0, z)
    glVertex3f(x + size, 0, z)
    glVertex3f(x + size, 0, z + size)
    glVertex3f(x, 0, z + size)


# ground
def draw_ground():
    edge = settings.WORLD_HALF_SIZE
    glBegin(GL_QUADS)
    glColor3f(0.12, 0.20, 0.11)
    draw_square(-500, -500, 1000)
    for i in range(10):
        for j in range(10):
            if (i + j) % 2 == 0:
                glColor3f(0.20, 0.33, 0.17)
            else:
                glColor3f(0.22, 0.36, 0.19)
            draw_square(-edge + i * edge / 5, -edge + j * edge / 5, edge / 5)
    glEnd()
    corners = [(-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge), (-edge, -edge)]
    draw_path(corners, 0.4, (0.45, 0.33, 0.22))


# box with a light top
def draw_box(x, y, z, length, height, width, color):
    glPushMatrix()
    glTranslatef(x, y, z)
    glScalef(length, height, width)
    glColor3f(color[0] * 0.7, color[1] * 0.7, color[2] * 0.7)
    glutSolidCube(1)
    glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex3f(-0.5, 0.5, -0.5)
    glVertex3f(0.5, 0.5, -0.5)
    glVertex3f(0.5, 0.5, 0.5)
    glVertex3f(-0.5, 0.5, 0.5)
    glEnd()
    glPopMatrix()


# animal made of boxes
def draw_animal(animal, camera_x, camera_z):
    fur = (0.55, 0.55, 0.60) if animal.species == "predator" else (0.78, 0.55, 0.33)
    glRotatef(-math.degrees(animal.angle), 0, 1, 0)
    for x in (-0.55, 0.55):
        for z in (-0.22, 0.22):
            draw_box(x, 0.3, z, 0.18, 0.6, 0.18, (fur[0] * 0.7, fur[1] * 0.7, fur[2] * 0.7))

    to_camera_x = camera_x - animal.x
    to_camera_z = camera_z - animal.z
    faces_camera = to_camera_x * math.cos(animal.angle) + to_camera_z * math.sin(animal.angle) > 0
    if not faces_camera:
        draw_box(0.95, 1.25, 0, 0.6, 0.45, 0.4, fur)
    draw_box(0, 0.85, 0, 1.5, 0.6, 0.6, fur)
    if faces_camera:
        draw_box(0.95, 1.25, 0, 0.6, 0.45, 0.4, fur)


# tree
def draw_tree(tree):
    glRotatef(-90, 1, 0, 0)
    glColor3f(0.36, 0.25, 0.16)
    gluCylinder(quadric, 0.3, 0.25, 1.5, 8, 1)
    for i in range(3):
        glTranslatef(0, 0, 1.1)
        glColor3f(0.13 + 0.04 * i, 0.38 + 0.07 * i, 0.18 + 0.03 * i)
        gluCylinder(quadric, tree.radius * (1.1 - 0.25 * i), 0, 1.9, 12, 1)


# rock
def draw_rock(rock):
    glScalef(1, 0.7, 1)
    glColor3f(0.40, 0.41, 0.43)
    gluSphere(quadric, rock.radius, 12, 8)
    glTranslatef(0, rock.radius * 0.35, 0)
    glColor3f(0.52, 0.53, 0.55)
    gluSphere(quadric, rock.radius * 0.7, 12, 8)


# bush
def draw_bush(bush):
    glColor3f(0.10, 0.45, 0.30)
    glTranslatef(0, bush.radius * 0.7, 0)
    gluSphere(quadric, bush.radius, 10, 8)
    glTranslatef(0, bush.radius * 0.4, 0)
    glColor3f(0.15, 0.60, 0.42)
    gluSphere(quadric, bush.radius * 0.7, 10, 8)


# far ones first, no depth test in the template
def draw_things(world, camera):
    camera_x, camera_y, camera_z = camera.position()

    def distance_to_camera(thing):
        return math.dist((thing.x, 0, thing.z), (camera_x, camera_y, camera_z))

    things = world.obstacles + world.foods + world.all_agents()
    things.sort(key=distance_to_camera, reverse=True)
    for thing in things:
        glPushMatrix()
        glTranslatef(thing.x, 0, thing.z)
        if isinstance(thing, Animal):
            draw_animal(thing, camera_x, camera_z)
        elif isinstance(thing, energy.Food):
            draw_bush(thing)
        elif thing.kind == "tree":
            draw_tree(thing)
        else:
            draw_rock(thing)
        glPopMatrix()
