# rl_brain.py — Shared Q-Learning Policies with Reward Shaping & Learning Observability
import math
import random
from collections import defaultdict, deque
import config

ACTION_NAMES = {
    0: "FORWARD",
    1: "TURN L",
    2: "TURN R",
    3: "SPRINT",
}


def _direction_bucket(agent, target):
    """Returns where a target is relative to the agent: 'none', 'front', 'left', or 'right'."""
    if target is None:
        return "none"
    dx = target.x - agent.x
    dz = target.z - agent.z
    target_angle = math.atan2(dz, dx)
    diff = (target_angle - agent.angle + math.pi) % (2 * math.pi) - math.pi

    if abs(diff) < 0.35:
        return "front"
    return "left" if diff > 0 else "right"


class SharedPolicy:
    """One shared Q-learning brain used by every member of a species."""

    def __init__(self, species):
        self.species = species
        self.num_actions = 4  # 0: straight, 1: left, 2: right, 3: sprint
        self.q_table = defaultdict(lambda: [0.0] * self.num_actions)
        self.total_updates = 0
        self.epsilon = config.RL_EXPLORATION_START
        self.recent_rewards = deque(maxlen=400)
        self.reward_history = deque(maxlen=160)

    def reset(self):
        self.q_table.clear()
        self.total_updates = 0
        self.epsilon = config.RL_EXPLORATION_START
        self.recent_rewards.clear()
        self.reward_history.clear()

    def get_state(self, agent):
        p = agent.perception
        blocked = p["obstacle_ahead"] or p["wall_ahead"]

        if self.species == "predator":
            prey_dir = _direction_bucket(agent, p["nearest_prey"])
            return (prey_dir, blocked)
        else:
            threat_dir = _direction_bucket(agent, p["nearest_predator"])
            food_dir = _direction_bucket(agent, p["nearest_food"])
            return (threat_dir, food_dir, blocked)

    def choose_action(self, state):
        # Epsilon-greedy with gradual decay from exploration to learned exploitation
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        q_values = self.q_table[state]
        max_q = max(q_values)
        best_actions = [i for i, q in enumerate(q_values) if q == max_q]
        return random.choice(best_actions)

    def best_action_name(self, state):
        if state not in self.q_table:
            return "LEARNING..."
        q_vals = self.q_table[state]
        if max(q_vals) == min(q_vals):
            return "LEARNING..."
        best_idx = max(range(self.num_actions), key=lambda i: q_vals[i])
        return ACTION_NAMES[best_idx]

    def avg_recent_reward(self):
        if not self.recent_rewards:
            return 0.0
        return sum(self.recent_rewards) / len(self.recent_rewards)

    def learn(self, state, action, reward, next_state, done=False):
        """Standard Q-learning update: nudge the action's value toward the reward it earned."""
        if state is None:
            return
        current_q = self.q_table[state][action]
        future_best = 0.0 if done else max(self.q_table[next_state])
        target = reward + config.RL_DISCOUNT * future_best
        self.q_table[state][action] = current_q + config.RL_LEARNING_RATE * (target - current_q)
        self.total_updates += 1
        self.recent_rewards.append(reward)

        if self.epsilon > config.RL_EXPLORATION_MIN:
            self.epsilon = max(config.RL_EXPLORATION_MIN, self.epsilon * config.RL_EXPLORATION_DECAY)


class EcosystemRL:
    """Holds the two separate shared brains: one for predators, one for prey."""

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

            # Store pre-move distances & bearing angles for continuous reward shaping
            p = agent.perception
            if agent.species == "predator":
                t = p["nearest_prey"]
                if t is not None:
                    agent.prev_target_dist = math.hypot(t.x - agent.x, t.z - agent.z)
                    ang = math.atan2(t.z - agent.z, t.x - agent.x)
                    agent.prev_target_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                else:
                    agent.prev_target_dist = None
                    agent.prev_target_abs_ang = None
                agent.prev_threat_dist = None
                agent.prev_threat_abs_ang = None
                agent.prev_threat_ref = None
            else:
                f = p["nearest_food"]
                th = p["nearest_predator"]
                if f is not None:
                    agent.prev_target_dist = math.hypot(f.x - agent.x, f.z - agent.z)
                    ang = math.atan2(f.z - agent.z, f.x - agent.x)
                    agent.prev_target_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                else:
                    agent.prev_target_dist = None
                    agent.prev_target_abs_ang = None
                if th is not None:
                    agent.prev_threat_dist = math.hypot(th.x - agent.x, th.z - agent.z)
                    ang = math.atan2(th.z - agent.z, th.x - agent.x)
                    agent.prev_threat_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                    agent.prev_threat_ref = th
                else:
                    agent.prev_threat_dist = None
                    agent.prev_threat_abs_ang = None
                    agent.prev_threat_ref = None

            actions[agent.id] = action
        return actions

    def apply_shaped_rewards(self, world):
        """
        Adds dense, physically meaningful shaping feedback (distance + bearing alignment)
        so predators learn to turn toward & sprint after prey, and prey learn to turn away
        from predators & steer toward food.
        """
        for agent in world.all_agents():
            if not agent.alive:
                continue
            p = agent.perception
            if agent.species == "predator":
                t = p["nearest_prey"]
                if t is not None and agent.prev_target_dist is not None:
                    new_dist = math.hypot(t.x - agent.x, t.z - agent.z)
                    delta_dist = agent.prev_target_dist - new_dist  # positive when closing gap
                    ang = math.atan2(t.z - agent.z, t.x - agent.x)
                    new_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                    delta_ang = (agent.prev_target_abs_ang - new_abs_ang) if agent.prev_target_abs_ang is not None else 0.0
                    agent.step_reward += delta_dist * 4.5 + delta_ang * 14.0
                elif agent.sprinting:
                    agent.step_reward -= 0.10  # conserve stamina when no prey is in sight
            else:
                th = agent.prev_threat_ref
                if th is not None and th.alive and agent.prev_threat_dist is not None:
                    new_th_dist = math.hypot(th.x - agent.x, th.z - agent.z)
                    delta_escape = new_th_dist - agent.prev_threat_dist  # positive when escaping
                    ang = math.atan2(th.z - agent.z, th.x - agent.x)
                    new_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                    delta_turn_away = (new_abs_ang - agent.prev_threat_abs_ang) if agent.prev_threat_abs_ang is not None else 0.0
                    agent.step_reward += delta_escape * 4.5 + delta_turn_away * 18.0
                elif p["nearest_food"] is not None and agent.prev_target_dist is not None:
                    f = p["nearest_food"]
                    new_f_dist = math.hypot(f.x - agent.x, f.z - agent.z)
                    delta_food = agent.prev_target_dist - new_f_dist
                    ang = math.atan2(f.z - agent.z, f.x - agent.x)
                    new_abs_ang = abs((ang - agent.angle + math.pi) % (2 * math.pi) - math.pi)
                    delta_ang = (agent.prev_target_abs_ang - new_abs_ang) if agent.prev_target_abs_ang is not None else 0.0
                    agent.step_reward += delta_food * 3.5 + delta_ang * 12.0
                elif agent.sprinting:
                    agent.step_reward -= 0.10  # conserve stamina when wandering safely

    def update_policies(self, world, dt=0.016):
        self.apply_shaped_rewards(world)

        for agent in world.all_agents():
            policy = self.predator_policy if agent.species == "predator" else self.prey_policy
            next_state = policy.get_state(agent)
            policy.learn(
                agent.last_state,
                agent.last_action,
                agent.step_reward,
                next_state,
                done=not agent.alive,
            )

        self._history_timer += dt
        if self._history_timer >= 0.5:
            self._history_timer = 0.0
            self.predator_policy.reward_history.append(self.predator_policy.avg_recent_reward())
            self.prey_policy.reward_history.append(self.prey_policy.avg_recent_reward())

    def get_learned_policy_summary(self):
        """Returns concise, human-readable learned decisions for the HUD."""
        return [
            f"Predator [Prey Ahead]   -> {self.predator_policy.best_action_name(('front', False))}",
            f"Predator [Prey Left]    -> {self.predator_policy.best_action_name(('left', False))}",
            f"Prey [Threat Ahead]     -> {self.prey_policy.best_action_name(('front', 'none', False))}",
            f"Prey [Food Ahead]       -> {self.prey_policy.best_action_name(('none', 'front', False))}",
        ]
