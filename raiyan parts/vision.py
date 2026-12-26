# vision
import math

import settings

# nothing seen yet
NOTHING_SEEN = {
    "nearest_predator": None,
    "nearest_prey": None,
    "nearest_food": None,
    "nearest_obstacle": None,
    "obstacle_ahead": False,
    "wall_ahead": False,
}


# angle to the target, + is right and - is left
def angle_to(animal, target):
    direction = math.atan2(target.z - animal.z, target.x - animal.x)
    return (direction - animal.angle + math.pi) % (2 * math.pi) - math.pi


# distance to the edge of the target
def gap_to(animal, target):
    return math.hypot(target.x - animal.x, target.z - animal.z) - target.radius


# is it inside the vision cone
def can_see(animal, target):
    gap = gap_to(animal, target)
    if gap > animal.vision_range:  # too far
        return False
    if gap <= 0:  # standing on it
        return True

    half_width = math.asin(target.radius / (gap + target.radius))  # big things look wider
    return abs(angle_to(animal, target)) <= animal.vision_angle / 2 + half_width


# closest thing it can see
def nearest_seen(animal, targets):
    nearest = None
    for target in targets:
        if target is not animal and can_see(animal, target):
            if nearest is None or gap_to(animal, target) < gap_to(animal, nearest):
                nearest = target
    return nearest


# tree or rock in front
def obstacle_ahead(animal, obstacles):
    forward_x = math.cos(animal.angle)
    forward_z = math.sin(animal.angle)
    for obstacle in obstacles:
        dx = obstacle.x - animal.x
        dz = obstacle.z - animal.z
        ahead = dx * forward_x + dz * forward_z  # how far in front
        sideways = abs(dx * forward_z - dz * forward_x)  # how far to the side
        in_reach = 0 < ahead < settings.LOOK_AHEAD + obstacle.radius
        if in_reach and sideways < obstacle.radius + animal.radius:
            return True
    return False


# fence in front
def wall_ahead(animal):
    limit = settings.WORLD_HALF_SIZE - settings.EDGE_GAP
    x = animal.x + math.cos(animal.angle) * settings.LOOK_AHEAD
    z = animal.z + math.sin(animal.angle) * settings.LOOK_AHEAD
    return abs(x) > limit or abs(z) > limit


# update vision for all animals, call this every step
def update_vision(world):
    predators = [animal for animal in world.predators if animal.alive]
    prey = [animal for animal in world.prey if animal.alive]
    foods = [food for food in world.foods if food.alive]

    for animal in predators + prey:
        animal.perception = {
            "nearest_predator": nearest_seen(animal, predators),
            "nearest_prey": nearest_seen(animal, prey),
            "nearest_food": nearest_seen(animal, foods),
            "nearest_obstacle": nearest_seen(animal, world.obstacles),
            "obstacle_ahead": obstacle_ahead(animal, world.obstacles),
            "wall_ahead": wall_ahead(animal),
        }
