
import json
import pickle
import random
from pathlib import Path
from collections import Counter

import numpy as np

from app.services.rl_environment import EcoTwinEnvironment


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save separately. Do not overwrite the existing production model.
MODEL_PATH = MODEL_DIR / "q_learning_agent_balanced.pkl"
METRICS_PATH = RESULTS_DIR / "q_learning_metrics_balanced.json"


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

rng = np.random.default_rng(SEED)
python_rng = random.Random(SEED)


# ============================================================
# CONFIGURATION
# ============================================================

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

TOTAL_TRAINING_DECISIONS = 12000

LEARNING_RATE = 0.10

# The route action does not affect future weather.
# Therefore, use an immediate-reward learning target.
DISCOUNT_FACTOR = 0.0

INITIAL_EPSILON = 1.0
MIN_EPSILON = 0.10
EPSILON_DECAY = 0.9995


# ============================================================
# ENVIRONMENT AND DATASET
# ============================================================

env = EcoTwinEnvironment()

data = env.data.copy()

rainfall = (
    data["precipitation_mm"].astype(float) / 10.0
).clip(0, 1)

wind = (
    data["wind_speed_kmh"].astype(float) / 60.0
).clip(0, 1)

data["severity"] = (
    0.60 * rainfall + 0.40 * wind
)

data["weather_state"] = np.select(
    [
        data["severity"] < 0.25,
        data["severity"] < 0.60
    ],
    [
        "favorable",
        "moderate"
    ],
    default="severe"
)

STATE_INDICES = {
    state: data.index[
        data["weather_state"] == state
    ].to_numpy()
    for state in WEATHER_STATES
}

for state in WEATHER_STATES:
    if len(STATE_INDICES[state]) == 0:
        raise ValueError(
            f"No observations available for state: {state}"
        )


# ============================================================
# INITIALIZE Q TABLE
# ============================================================

q_table = {
    state: np.zeros(
        len(ACTIONS),
        dtype=np.float64
    )
    for state in WEATHER_STATES
}


# ============================================================
# ACTION SELECTION
# ============================================================

def choose_action(state, epsilon):

    if python_rng.random() < epsilon:
        return python_rng.choice(ACTIONS)

    return int(np.argmax(q_table[state]))


# ============================================================
# TRAINING
# ============================================================

def train_agent():

    epsilon = INITIAL_EPSILON

    state_visits = Counter()
    action_visits = {
        state: Counter()
        for state in WEATHER_STATES
    }

    episode_rewards = []

    print("\n========== BALANCED Q-LEARNING ==========")
    print("Training decisions:", TOTAL_TRAINING_DECISIONS)
    print("Learning rate:", LEARNING_RATE)
    print("Discount factor:", DISCOUNT_FACTOR)

    print("\nBalanced sampling is enabled.")

    for decision in range(TOTAL_TRAINING_DECISIONS):

        # Cycle through all weather states equally.
        state = WEATHER_STATES[
            decision % len(WEATHER_STATES)
        ]

        # Randomly choose an actual observation
        # belonging to the selected weather state.
        observation_indices = STATE_INDICES[state]

        row_index = int(
            rng.choice(observation_indices)
        )

        # Reset environment to this observation.
        _, reset_info = env.reset(
            start_index=row_index
        )

        actual_state = reset_info["weather_state"]

        if actual_state != state:
            raise RuntimeError(
                "Sampled weather state does not match "
                "the environment state."
            )

        # Choose a route.
        action = choose_action(state, epsilon)

        # Execute one simulated decision.
        (
            next_observation,
            reward,
            terminated,
            truncated,
            info
        ) = env.step(action)

        # One-step Q-learning update.
        old_value = q_table[state][action]

        target = (
            reward
            + DISCOUNT_FACTOR * 0.0
        )

        q_table[state][action] = (
            old_value
            + LEARNING_RATE * (target - old_value)
        )

        state_visits[state] += 1
        action_visits[state][ACTION_NAMES[action]] += 1

        episode_rewards.append(float(reward))

        # Decay exploration.
        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

        if (decision + 1) % 3000 == 0:

            recent_average = np.mean(
                episode_rewards[-3000:]
            )

            print(
                f"Decision {decision + 1}/"
                f"{TOTAL_TRAINING_DECISIONS} | "
                f"Recent reward: {recent_average:.5f} | "
                f"Epsilon: {epsilon:.4f}"
            )

    return {
        "state_visits": dict(state_visits),
        "action_visits": {
            state: dict(action_visits[state])
            for state in WEATHER_STATES
        },
        "episode_rewards": episode_rewards,
        "final_epsilon": epsilon
    }


# ============================================================
# EVALUATION HELPERS
# ============================================================

def calculate_route_metrics(subset, action):

    severity = subset["severity"]

    if action == 0:

        emissions_multiplier = (
            1.00 + 0.08 * severity
        )

        time_multiplier = (
            1.00 + 0.20 * severity
        )

        cost_multiplier = (
            1.00 + 0.08 * severity
        )

    elif action == 1:

        emissions_multiplier = (
            0.75 + 0.50 * severity
        )

        time_multiplier = (
            1.15 + 0.10 * severity
        )

        cost_multiplier = (
            1.10 + 0.05 * severity
        )

    else:

        emissions_multiplier = (
            1.30 + 0.10 * severity
        )

        time_multiplier = (
            0.75 + 0.15 * severity
        )

        cost_multiplier = (
            1.35 + 0.10 * severity
        )

    emissions = 100.0 * emissions_multiplier
    delivery_hours = 24.0 * time_multiplier
    cost = 1000.0 * cost_multiplier

    reward = -(
        0.50 * emissions_multiplier
        + 0.30 * time_multiplier
        + 0.20 * cost_multiplier
    )

    return {
        "average_reward": float(reward.mean()),
        "average_emissions": float(emissions.mean()),
        "average_delivery_hours": float(
            delivery_hours.mean()
        ),
        "average_cost": float(cost.mean())
    }


# ============================================================
# WEATHER-SPECIFIC STRATEGY EVALUATION
# ============================================================

def evaluate_strategies():

    results = {}

    for state in WEATHER_STATES:

        subset = data[
            data["weather_state"] == state
        ]

        results[state] = {
            "observation_count": int(len(subset)),
            "strategies": {}
        }

        for action, name in ACTION_NAMES.items():

            results[state]["strategies"][name] = (
                calculate_route_metrics(
                    subset,
                    action
                )
            )

    return results


# ============================================================
# LEARNED POLICY EVALUATION
# ============================================================

def evaluate_learned_policy():

    results = {}

    for state in WEATHER_STATES:

        best_action = int(
            np.argmax(q_table[state])
        )

        subset = data[
            data["weather_state"] == state
        ]

        results[state] = {
            "selected_action": ACTION_NAMES[best_action],
            "q_values": {
                ACTION_NAMES[action]: float(
                    q_table[state][action]
                )
                for action in ACTIONS
            },
            "metrics": calculate_route_metrics(
                subset,
                best_action
            )
        }

    return results


# ============================================================
# OVERALL FIXED STRATEGY EVALUATION
# ============================================================

def evaluate_overall_strategies():

    results = {}

    for action, name in ACTION_NAMES.items():

        results[name] = calculate_route_metrics(
            data,
            action
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nEcoTwin dataset loaded.")
    print("Total observations:", len(data))

    print("\nOriginal weather distribution:")

    for state in WEATHER_STATES:

        count = len(STATE_INDICES[state])

        percentage = (
            count / len(data) * 100
        )

        print(
            f"{state.capitalize():12}: "
            f"{count:6} observations "
            f"({percentage:.2f}%)"
        )

    # Train agent.
    training = train_agent()

    # Evaluate every route separately for every state.
    fixed_results = evaluate_strategies()

    # Evaluate the learned policy.
    learned_results = evaluate_learned_policy()

    # Evaluate overall route strategies.
    overall_results = evaluate_overall_strategies()

    # Construct learned policy.
    learned_policy = {
        state: learned_results[state]["selected_action"]
        for state in WEATHER_STATES
    }

    # Save model.
    model_data = {
        "project": "EcoTwin",
        "algorithm": (
            "Tabular Q-Learning "
            "(one-step contextual decision formulation)"
        ),
        "q_table": {
            state: values.tolist()
            for state, values in q_table.items()
        },
        "weather_states": WEATHER_STATES,
        "actions": ACTION_NAMES,
        "learned_policy": learned_policy,
        "learning_rate": LEARNING_RATE,
        "discount_factor": DISCOUNT_FACTOR,
        "training_decisions": TOTAL_TRAINING_DECISIONS,
        "seed": SEED,
        "simulation_note": (
            "Route outcomes are illustrative simulation "
            "assumptions, not measured real-world data."
        )
    }

    with open(MODEL_PATH, "wb") as file:

        pickle.dump(
            model_data,
            file
        )

    # Build metrics.
    metrics = {
        "project": "EcoTwin",
        "algorithm": model_data["algorithm"],
        "training_decisions": TOTAL_TRAINING_DECISIONS,
        "learning_rate": LEARNING_RATE,
        "discount_factor": DISCOUNT_FACTOR,
        "final_epsilon": training["final_epsilon"],
        "seed": SEED,

        "original_dataset_distribution": {
            state: int(len(STATE_INDICES[state]))
            for state in WEATHER_STATES
        },

        "training_state_visits": (
            training["state_visits"]
        ),

        "training_action_visits": (
            training["action_visits"]
        ),

        "average_training_reward": float(
            np.mean(training["episode_rewards"])
        ),

        "q_table": model_data["q_table"],

        "learned_policy": learned_policy,

        "weather_specific_strategy_results": (
            fixed_results
        ),

        "weather_specific_learned_policy_results": (
            learned_results
        ),

        "overall_fixed_strategy_results": (
            overall_results
        ),

        "methodology_notes": [
            "Training samples weather states equally.",
            "Sampling repeats existing observations; it does not create new data.",
            "The route action does not influence future weather.",
            "A zero discount factor is used for immediate route decisions.",
            "Route emissions, delivery times and costs are illustrative simulations.",
            "Severe-weather results have limited real-world representativeness."
        ]
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Display results.
    print("\n========== LEARNED POLICY ==========")

    for state in WEATHER_STATES:

        print(
            f"{state.capitalize():12}: "
            f"{learned_policy[state]}"
        )

    print("\n========== WEATHER-SPECIFIC EVALUATION ==========")

    for state in WEATHER_STATES:

        print(f"\n{state.upper()}")

        print(
            "Observations:",
            fixed_results[state]["observation_count"]
        )

        for action_name, values in (
            fixed_results[state]["strategies"].items()
        ):

            print(
                f"{action_name}: "
                f"reward={values['average_reward']:.5f}, "
                f"emissions={values['average_emissions']:.3f}, "
                f"time={values['average_delivery_hours']:.3f}, "
                f"cost={values['average_cost']:.3f}"
            )

    print("\n========== SAVED FILES ==========")
    print("Model:", MODEL_PATH)
    print("Metrics:", METRICS_PATH)

    print("\nBalanced Q-learning training completed.")


if __name__ == "__main__":
    main()
