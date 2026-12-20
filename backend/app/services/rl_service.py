
import pickle
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

# Load the newly validated balanced Q-learning model.
MODEL_PATH = BASE_DIR / "models" / "q_learning_agent_balanced.pkl"

ACTIONS = {
    0: "standard_route",
    1: "eco_route",
    2: "express_route"
}

BASELINE_EMISSIONS = 100.0
BASELINE_DELIVERY_HOURS = 24.0
BASELINE_COST = 1000.0


def load_rl_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Balanced Q-learning model not found: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:
        model_data = pickle.load(file)

    required_keys = [
        "q_table",
        "learned_policy",
        "training_decisions"
    ]

    for key in required_keys:
        if key not in model_data:
            raise ValueError(
                f"Required model field missing: {key}"
            )

    q_table = model_data["q_table"]

    for state in ["favorable", "moderate", "severe"]:
        if state not in q_table:
            raise ValueError(
                f"Weather state missing from Q-table: {state}"
            )

        if len(q_table[state]) != len(ACTIONS):
            raise ValueError(
                f"Invalid Q-values for weather state: {state}"
            )

    return model_data


rl_model = load_rl_model()

q_table = rl_model["q_table"]

learned_policy = rl_model["learned_policy"]


def classify_weather(precipitation_mm, wind_speed_kmh):

    rainfall = np.clip(
        float(precipitation_mm) / 10.0,
        0,
        1
    )

    wind = np.clip(
        float(wind_speed_kmh) / 60.0,
        0,
        1
    )

    severity = 0.60 * rainfall + 0.40 * wind

    if severity < 0.25:
        state = "favorable"

    elif severity < 0.60:
        state = "moderate"

    else:
        state = "severe"

    return state, float(severity)


def simulate_route(action, severity):

    if action == 0:

        emissions_multiplier = 1.00 + 0.08 * severity
        time_multiplier = 1.00 + 0.20 * severity
        cost_multiplier = 1.00 + 0.08 * severity

    elif action == 1:

        emissions_multiplier = 0.75 + 0.50 * severity
        time_multiplier = 1.15 + 0.10 * severity
        cost_multiplier = 1.10 + 0.05 * severity

    else:

        emissions_multiplier = 1.30 + 0.10 * severity
        time_multiplier = 0.75 + 0.15 * severity
        cost_multiplier = 1.35 + 0.10 * severity

    return {
        "simulated_emissions": round(
            BASELINE_EMISSIONS * emissions_multiplier, 2
        ),
        "simulated_delivery_hours": round(
            BASELINE_DELIVERY_HOURS * time_multiplier, 2
        ),
        "simulated_cost": round(
            BASELINE_COST * cost_multiplier, 2
        )
    }


def recommend_route(precipitation_mm, wind_speed_kmh):

    state, severity = classify_weather(
        precipitation_mm,
        wind_speed_kmh
    )

    state_values = q_table[state]

    best_action = int(np.argmax(state_values))

    simulation = simulate_route(
        best_action,
        severity
    )

    return {
        "project": "EcoTwin",
        "algorithm": rl_model["algorithm"],
        "weather_state": state,
        "weather_severity": round(severity, 4),
        "recommended_action": best_action,
        "recommended_route": ACTIONS[best_action],
        "learned_policy": learned_policy[state],
        "q_values": {
            ACTIONS[action]: float(state_values[action])
            for action in range(3)
        },
        "route_simulation": simulation,
        "simulation_note": (
            "Illustrative simulation assumptions, "
            "not measured real-world transport data."
        )
    }
