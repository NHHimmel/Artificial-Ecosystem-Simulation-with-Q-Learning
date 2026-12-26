# stats for the dashboard
import math
from collections import deque

import settings


# average energy
def average_energy(animals):
    if not animals:
        return 0
    return sum(animal.energy for animal in animals) / len(animals)


# save the trail
def record_trail(animal):
    trail = animal.trail
    if not trail or math.hypot(animal.x - trail[-1][0], animal.z - trail[-1][1]) > settings.TRAIL_GAP:
        trail.append((animal.x, animal.z))
    while len(trail) > settings.TRAIL_POINTS:
        del trail[0]


class Stats:
    def __init__(self):
        self.reset()

    # start from 0
    def reset(self):
        self.wolf_history = deque(maxlen=settings.GRAPH_POINTS)
        self.deer_history = deque(maxlen=settings.GRAPH_POINTS)
        self.food_history = deque(maxlen=settings.GRAPH_POINTS)
        self.graph_timer = 0

        self.failed_hunts = 0
        self.hunt_timers = {}
        self.catches = {}

    # call this every step
    def update(self, world, dt):
        if world.selected_agent and not world.selected_agent.alive:  # died
            world.selected_agent = None
        for animal in world.all_agents():
            record_trail(animal)
        for wolf in world.predators:
            self.follow_hunt(wolf, dt)

        # graph
        self.graph_timer += dt
        if self.graph_timer >= settings.GRAPH_INTERVAL:
            self.graph_timer = 0
            self.wolf_history.append(len(world.predators))
            self.deer_history.append(len(world.prey))
            self.food_history.append(len(world.foods))

    # hunt failed if the wolf can't see a deer anymore
    def follow_hunt(self, wolf, dt):
        if wolf.captures > self.catches.get(wolf.id, 0):  # got one
            self.catches[wolf.id] = wolf.captures
            self.hunt_timers[wolf.id] = 0
        elif wolf.perception["nearest_prey"]:  # still chasing
            self.hunt_timers[wolf.id] = settings.GIVE_UP_TIME
        elif self.hunt_timers.get(wolf.id, 0) > 0:  # lost it
            self.hunt_timers[wolf.id] -= dt
            if self.hunt_timers[wolf.id] <= 0:
                self.failed_hunts += 1

    # how many hunts worked
    def hunting_success(self, world):
        hunts = world.total_captures + self.failed_hunts
        if hunts == 0:
            return 0
        return world.total_captures / hunts
