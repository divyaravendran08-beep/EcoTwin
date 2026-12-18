
import json
import pickle
import random
from pathlib import Path

import numpy as np

from app.services.rl_environment import EcoTwinEnvironment


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "q_learning_agent.pkl"
METRICS_PATH = RESULTS_DIR / "q_learning_metrics.json"


# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# ==========================================
# Q-LEARNING CONFIGURATION
# ==========================================

WEATHER_STATES = [
    "favorable",
    "moderate",
    "severe"
]

ACTIONS = [0, 1, 2]

ACTION_NAMES = {
    0: "standard_route",
    1: "eco_route",
    2: "express_route"
}

LEARNING_RATE = 0.10
DISCOUNT_FACTOR = 0.95

INITIAL_EPSILON = 1.0
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.99

EPISODES = 600
MAX_STEPS = 100
EVALUATION_EPISODES = 50


# ==========================================
# INITIALIZE Q TABLE
# ==========================================

q_table = {
    state: np.zeros(len(ACTIONS), dtype=np.float64)
    for state in WEATHER_STATES
}


# ==========================================
# ACTION SELECTION
# ==========================================

def choose_action(state, epsilon):

    if random.random() < epsilon:
        return random.choice(ACTIONS)

    return int(np.argmax(q_table[state]))


# ==========================================
# TRAINING
# ==========================================

def train_agent(env):

    epsilon = INITIAL_EPSILON

    episode_rewards = []

    print("\n========== Q-LEARNING TRAINING ==========")

    print(f"Training episodes: {EPISODES}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Discount factor: {DISCOUNT_FACTOR}")

    for episode in range(EPISODES):

        # Random starting position for each episode.
        max_start = max(0, env.total_steps - MAX_STEPS - 1)

        start_index = random.randint(0, max_start)

        _, reset_info = env.reset(start_index=start_index)

        state = reset_info["weather_state"]

        total_reward = 0.0

        for step in range(MAX_STEPS):

            # Select an action.
            action = choose_action(state, epsilon)

            # Perform the action.
            (
                next_observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            total_reward += reward

            # Determine the next weather state.
            if terminated:
                next_state = state
            else:
                next_state = env.get_weather_state()

            # Q-learning update.
            old_value = q_table[state][action]

            if terminated:
                target = reward
            else:
                future_value = np.max(q_table[next_state])

                target = (
                    reward
                    + DISCOUNT_FACTOR * future_value
                )

            q_table[state][action] = (
                old_value
                + LEARNING_RATE * (target - old_value)
            )

            state = next_state

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)

        # Reduce exploration gradually.
        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

        if (episode + 1) % 100 == 0:

            recent_rewards = episode_rewards[-100:]

            average_reward = np.mean(recent_rewards)

            print(
                f"Episode {episode + 1}/{EPISODES} | "
                f"Average reward: {average_reward:.4f} | "
                f"Epsilon: {epsilon:.4f}"
            )

    return episode_rewards, epsilon


# ==========================================
# POLICY EVALUATION
# ==========================================

def evaluate_strategy(env, action, start_indices):

    total_reward = 0.0
    total_emissions = 0.0
    total_time = 0.0
    total_cost = 0.0
    total_steps = 0

    for start_index in start_indices:

        env.reset(start_index=start_index)

        steps = 0

        while steps < MAX_STEPS:

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            total_reward += reward
            total_emissions += info["simulated_emissions"]
            total_time += info["simulated_delivery_hours"]
            total_cost += info["simulated_cost"]

            total_steps += 1
            steps += 1

            if terminated or truncated:
                break

    return {
        "average_reward": total_reward / total_steps,
        "average_emissions": total_emissions / total_steps,
        "average_delivery_hours": total_time / total_steps,
        "average_cost": total_cost / total_steps
    }


def evaluate_learned_policy(env, start_indices):

    total_reward = 0.0
    total_emissions = 0.0
    total_time = 0.0
    total_cost = 0.0
    total_steps = 0

    action_counts = {
        name: 0 for name in ACTION_NAMES.values()
    }

    for start_index in start_indices:

        _, reset_info = env.reset(start_index=start_index)

        state = reset_info["weather_state"]

        steps = 0

        while steps < MAX_STEPS:

            # Greedy action: choose the best learned action.
            action = int(np.argmax(q_table[state]))

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            total_reward += reward
            total_emissions += info["simulated_emissions"]
            total_time += info["simulated_delivery_hours"]
            total_cost += info["simulated_cost"]

            action_counts[ACTION_NAMES[action]] += 1

            total_steps += 1
            steps += 1

            if terminated or truncated:
                break

            state = env.get_weather_state()

    return {
        "average_reward": total_reward / total_steps,
        "average_emissions": total_emissions / total_steps,
        "average_delivery_hours": total_time / total_steps,
        "average_cost": total_cost / total_steps,
        "action_counts": action_counts
    }


# ==========================================
# MAIN
# ==========================================

def main():

    env = EcoTwinEnvironment()

    print("\nEcoTwin dataset loaded.")
    print(f"Total observations: {env.total_steps}")

    # Train the Q-learning agent.
    episode_rewards, final_epsilon = train_agent(env)

    # Create a reproducible set of evaluation starting points.
    evaluation_rng = random.Random(SEED)

    max_start = max(0, env.total_steps - MAX_STEPS - 1)

    evaluation_starts = [
        evaluation_rng.randint(0, max_start)
        for _ in range(EVALUATION_EPISODES)
    ]

    # Evaluate all three fixed strategies.
    print("\n========== FIXED STRATEGY EVALUATION ==========")

    strategy_results = {}

    for action, name in ACTION_NAMES.items():

        results = evaluate_strategy(
            env,
            action,
            evaluation_starts
        )

        strategy_results[name] = results

        print(f"\n{name.upper()}")

        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

    # Evaluate the learned policy.
    print("\n========== LEARNED POLICY EVALUATION ==========")

    learned_results = evaluate_learned_policy(
        env,
        evaluation_starts
    )

    for metric, value in learned_results.items():

        if metric == "action_counts":
            print("Action selection counts:")

            for action_name, count in value.items():
                print(f"  {action_name}: {count}")

        else:
            print(f"{metric}: {value:.4f}")

    # Display the learned policy.
    learned_policy = {}

    print("\n========== LEARNED ROUTE POLICY ==========")

    for state in WEATHER_STATES:

        best_action = int(np.argmax(q_table[state]))

        learned_policy[state] = ACTION_NAMES[best_action]

        print(
            f"{state.capitalize()} weather: "
            f"{ACTION_NAMES[best_action]}"
        )

    # Save the trained model.
    model_data = {
        "project": "EcoTwin",
        "algorithm": "Tabular Q-Learning",
        "q_table": {
            state: values.tolist()
            for state, values in q_table.items()
        },
        "weather_states": WEATHER_STATES,
        "actions": ACTION_NAMES,
        "learned_policy": learned_policy,
        "learning_rate": LEARNING_RATE,
        "discount_factor": DISCOUNT_FACTOR,
        "episodes": EPISODES,
        "seed": SEED
    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model_data, file)

    # Save training and evaluation metrics.
    metrics = {
        "project": "EcoTwin",
        "algorithm": "Tabular Q-Learning",
        "training_episodes": EPISODES,
        "evaluation_episodes": EVALUATION_EPISODES,
        "learning_rate": LEARNING_RATE,
        "discount_factor": DISCOUNT_FACTOR,
        "final_epsilon": final_epsilon,
        "average_training_reward_last_100": float(
            np.mean(episode_rewards[-100:])
        ),
        "learned_policy": learned_policy,
        "q_table": model_data["q_table"],
        "fixed_strategy_results": strategy_results,
        "learned_policy_results": learned_results,
        "simulation_note": (
            "Route outcomes are illustrative simulation assumptions, "
            "not measured real-world transport data."
        )
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:

        json.dump(metrics, file, indent=4)

    print("\n========== FILES SAVED ==========")
    print(f"Q-learning model: {MODEL_PATH}")
    print(f"Evaluation metrics: {METRICS_PATH}")

    print("\nEcoTwin Q-learning training completed!")


if __name__ == "__main__":
    main()
