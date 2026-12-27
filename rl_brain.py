import math
import random
from collections import defaultdict, deque
import config

ACTION_NAMES = {
    0: "FORWARD",
    1: "TURN LEFT",
    2: "TURN RIGHT",
    3: "SPRINT",
}


def target_direction(agent, target):
    if target is None:
        return "none"
    angle = math.atan2(target.z - agent.z, target.x - agent.x)
    difference = (angle - agent.angle + math.pi) % math.tau - math.pi
    if abs(difference) < 0.35:
        return "front"
    return "left" if difference > 0 else "right"


def distance_and_angle(agent, target):
    """Measure distance and how far the animal must turn to face the target."""
    if target is None:
        return None
    dx, dz = target.x - agent.x, target.z - agent.z
    angle = math.atan2(dz, dx) - agent.angle
    return math.hypot(dx, dz), abs((angle + math.pi) % math.tau - math.pi)


class SharedPolicy:
    """Wolves share one table of move scores. Deer share another."""

    def __init__(self, species):
        self.species = species
        self.action_count = 4
        self.q_table = defaultdict(lambda: [0.0] * self.action_count)
        self.total_updates = 0
        self.random_move_chance = config.INITIAL_RANDOM_MOVE_CHANCE
        self.recent_rewards = deque(maxlen=400)
        self.reward_history = deque(maxlen=160)

    def reset(self):
        self.q_table.clear()
        self.total_updates = 0
        self.random_move_chance = config.INITIAL_RANDOM_MOVE_CHANCE
        self.recent_rewards.clear()
        self.reward_history.clear()

    def get_state(self, agent):
        visible = agent.perception
        blocked = visible["obstacle_ahead"] or visible["wall_ahead"]
        if self.species == "predator":
            return (target_direction(agent, visible["nearest_prey"]), blocked)
        return (
            target_direction(agent, visible["nearest_predator"]),
            target_direction(agent, visible["nearest_food"]),
            blocked,
        )

    def choose_action(self, state):
        # Sometimes try a random move, even when another move has a better score.
        if random.random() < self.random_move_chance:
            return random.randint(0, self.action_count - 1)
        scores = self.q_table[state]
        best_score = max(scores)
        best_moves = [move for move, score in enumerate(scores) if score == best_score]
        return random.choice(best_moves)

    def best_action_name(self, state):
        if state not in self.q_table:
            return "LEARNING..."
        scores = self.q_table[state]
        if max(scores) == min(scores):
            return "LEARNING..."
        return ACTION_NAMES[max(range(self.action_count), key=lambda i: scores[i])]

    def average_recent_reward(self):
        if not self.recent_rewards:
            return 0.0
        return sum(self.recent_rewards) / len(self.recent_rewards)

    def learn(self, state, action, reward, next_state, done=False):
        if state is None:
            return
        # Update just the chosen move using its reward and the best next score.
        current_score = self.q_table[state][action]
        next_score = 0.0 if done else max(self.q_table[next_state])
        target = reward + config.FUTURE_REWARD_WEIGHT * next_score
        self.q_table[state][action] = current_score + config.LEARNING_RATE * (target - current_score)
        self.total_updates += 1
        self.recent_rewards.append(reward)

        if self.random_move_chance > config.MIN_RANDOM_MOVE_CHANCE:
            self.random_move_chance = max(
                config.MIN_RANDOM_MOVE_CHANCE, self.random_move_chance * config.RANDOM_MOVE_DECAY
            )


class EcosystemLearning:
    def __init__(self):
        self.predator_policy = SharedPolicy("predator")
        self.prey_policy = SharedPolicy("prey")
        self._history_timer = 0.0

    def reset(self):
        self.predator_policy.reset()
        self.prey_policy.reset()
        self._history_timer = 0.0

    def decide_actions(self, world):
        actions = {}
        for agent in world.all_agents():
            policy = self.predator_policy if agent.species == "predator" else self.prey_policy
            state = policy.get_state(agent)
            action = policy.choose_action(state)
            agent.last_state = state
            agent.last_action = action
            agent.step_reward = 0.04 if agent.species == "prey" else -0.02

            # Remember where food or prey was before the move. A deer can
            # still be escaping the same wolf after it turns away from it.
            visible = agent.perception
            if agent.species == "predator":
                target = visible["nearest_prey"]
                agent.previous_threat = None
            else:
                target = visible["nearest_food"]
                agent.previous_threat = visible["nearest_predator"]
            agent.target_before_move = distance_and_angle(agent, target)
            agent.threat_before_move = distance_and_angle(agent, agent.previous_threat)
            actions[agent.id] = action
        return actions

    def reward_movement(self, world):
        for agent in world.all_agents():
            if not agent.alive:
                continue

            # Reward a deer for getting farther from a wolf and facing away.
            threat = agent.previous_threat
            if threat is not None and threat.alive:
                old_distance, old_angle = agent.threat_before_move
                distance, angle = distance_and_angle(agent, threat)
                agent.step_reward += (distance - old_distance) * 4.5 + (angle - old_angle) * 18.0
                continue

            # Otherwise reward moving closer to food or prey and facing it.
            hunting = agent.species == "predator"
            target = agent.perception["nearest_prey" if hunting else "nearest_food"]
            if target is not None and agent.target_before_move is not None:
                old_distance, old_angle = agent.target_before_move
                distance, angle = distance_and_angle(agent, target)
                distance_weight, angle_weight = (4.5, 14.0) if hunting else (3.5, 12.0)
                agent.step_reward += (old_distance - distance) * distance_weight
                agent.step_reward += (old_angle - angle) * angle_weight
            elif agent.sprinting:
                agent.step_reward -= 0.10

    def update_policies(self, world, seconds=0.016):
        self.reward_movement(world)

        for agent in world.all_agents():
            policy = self.predator_policy if agent.species == "predator" else self.prey_policy
            next_state = policy.get_state(agent)
            policy.learn(
                agent.last_state, agent.last_action, agent.step_reward, next_state, done=not agent.alive
            )

        self._history_timer += seconds
        if self._history_timer >= 0.5:
            self._history_timer = 0.0
            self.predator_policy.reward_history.append(self.predator_policy.average_recent_reward())
            self.prey_policy.reward_history.append(self.prey_policy.average_recent_reward())
