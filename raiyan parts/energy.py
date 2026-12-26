# food and energy
import math
import random

import settings


# bush
class Food:
    def __init__(self, x, z):
        self.x = x
        self.z = z
        self.radius = settings.FOOD_RADIUS
        self.alive = True  # False when eaten


# is this spot free
def is_free(world, x, z):
    limit = settings.WORLD_HALF_SIZE - settings.FREE_SPACE
    if abs(x) > limit or abs(z) > limit:
        return False
    for obstacle in world.obstacles:
        if math.hypot(x - obstacle.x, z - obstacle.z) < obstacle.radius + settings.FREE_SPACE:
            return False
    return True


# random free spot
def random_free_spot(world):
    limit = settings.WORLD_HALF_SIZE - settings.FREE_SPACE
    for _ in range(100):  # 100 tries max
        x = random.uniform(-limit, limit)
        z = random.uniform(-limit, limit)
        if is_free(world, x, z):
            break
    return x, z


# grow new bushes
def grow_food(world, dt):
    world.food_spawn_timer += dt
    if world.food_spawn_timer >= settings.FOOD_SPAWN_TIME:
        world.food_spawn_timer = 0
        if len(world.foods) < settings.MAX_FOOD:
            x, z = random_free_spot(world)
            world.foods.append(Food(x, z))


# get energy from eating
def feed(animal, amount):
    animal.energy = min(settings.MAX_ENERGY, animal.energy + amount)


# deer eat bushes
def eat_food(world):
    eaters = []
    for deer in world.prey:
        for food in world.foods:
            distance = math.hypot(deer.x - food.x, deer.z - food.z)
            if deer.alive and food.alive and distance < deer.radius + food.radius:
                food.alive = False
                feed(deer, settings.ENERGY_FROM_FOOD)
                deer.food_eaten += 1
                eaters.append(deer)
                break
    world.foods = [food for food in world.foods if food.alive]
    world.total_food_eaten += len(eaters)
    return eaters


# moving uses energy
def use_energy(animal, dt):
    distance = animal.speed * dt
    cost = distance * settings.ENERGY_PER_UNIT
    if animal.sprinting:  # sprinting costs more
        cost *= settings.SPRINT_COST
    cost += settings.RESTING_COST * dt
    animal.energy = max(0, animal.energy - cost)


# no energy = health goes down
def update_health(animal, dt):
    if animal.energy == 0:
        animal.health = max(0, animal.health - settings.STARVING_DAMAGE * dt)
    else:
        animal.health = min(settings.MAX_HEALTH, animal.health + settings.HEALING * dt)


# update food and energy, call this every step
def update_energy(world, dt):
    grow_food(world, dt)
    eaters = eat_food(world)

    starved = []
    for animal in world.all_agents():
        if animal.alive:
            use_energy(animal, dt)
            update_health(animal, dt)
            if animal.health == 0:
                animal.alive = False
                starved.append(animal)
    world.total_starvations += len(starved)
    return eaters, starved
