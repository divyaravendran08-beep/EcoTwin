
import pandas as pd
import numpy as np
from pathlib import Path


class EcoTwinEnvironment:

    ACTIONS = {
        0: "standard_route",
        1: "eco_route",
        2: "express_route"
    }

    # Illustrative route assumptions.
    # These are simulation multipliers, not measured transport data.
    BASELINE_EMISSIONS = 100.0
    BASELINE_DELIVERY_HOURS = 24.0
    BASELINE_COST = 1000.0

    def __init__(self, dataset_path=None):

        if dataset_path is None:
            base_dir = Path(__file__).resolve().parents[2]
            dataset_path = (
                base_dir / "data" / "processed" /
                "rl_observations_2025.csv"
            )

        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

        self.data = pd.read_csv(self.dataset_path)

        if self.data.empty:
            raise ValueError("The weather dataset is empty.")

        required_columns = [
            "city",
            "timestamp",
            "precipitation_mm",
            "wind_speed_kmh"
        ]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(
                    f"Required column missing: {column}"
                )

        self.data = self.data.fillna(0)

        self.feature_columns = [
            column for column in self.data.columns
            if column not in ["timestamp", "city"]
        ]

        self.current_index = 0
        self.total_steps = len(self.data)
        self.episode_steps = 0
        self.max_episode_steps = min(100, self.total_steps)

    def _get_weather_severity(self, row):

        rainfall = np.clip(
            float(row["precipitation_mm"]) / 10.0,
            0,
            1
        )

        wind = np.clip(
            float(row["wind_speed_kmh"]) / 60.0,
            0,
            1
        )

        severity = (0.60 * rainfall) + (0.40 * wind)

        return float(severity)

    def get_weather_state(self, row=None):

        if row is None:
            row = self.data.iloc[self.current_index]

        severity = self._get_weather_severity(row)

        if severity < 0.25:
            return "favorable"

        elif severity < 0.60:
            return "moderate"

        return "severe"

    def _get_observation(self):

        row = self.data.iloc[self.current_index]

        return row[self.feature_columns].to_numpy(
            dtype=np.float32
        )

    def reset(self, start_index=0):

        if start_index < 0 or start_index >= self.total_steps:
            raise ValueError("Invalid starting index.")

        self.current_index = start_index
        self.episode_steps = 0

        row = self.data.iloc[self.current_index]

        observation = self._get_observation()

        info = {
            "city": str(row["city"]),
            "timestamp": str(row["timestamp"]),
            "weather_state": self.get_weather_state(row),
            "weather_severity": self._get_weather_severity(row),
            "action": None
        }

        return observation, info

    def step(self, action):

        if action not in self.ACTIONS:
            raise ValueError("Invalid action. Use 0, 1, or 2.")

        row = self.data.iloc[self.current_index]

        weather_severity = self._get_weather_severity(row)
        weather_state = self.get_weather_state(row)

        # Weather-sensitive simulated route multipliers.
        if action == 0:

            emissions_multiplier = (
                1.00 + 0.08 * weather_severity
            )

            time_multiplier = (
                1.00 + 0.20 * weather_severity
            )

            cost_multiplier = (
                1.00 + 0.08 * weather_severity
            )

        elif action == 1:

            emissions_multiplier = (
                0.75 + 0.50 * weather_severity
            )

            time_multiplier = (
                1.15 + 0.10 * weather_severity
            )

            cost_multiplier = (
                1.10 + 0.05 * weather_severity
            )

        else:

            emissions_multiplier = (
                1.30 + 0.10 * weather_severity
            )

            time_multiplier = (
                0.75 + 0.15 * weather_severity
            )

            cost_multiplier = (
                1.35 + 0.10 * weather_severity
            )

        emissions = (
            self.BASELINE_EMISSIONS * emissions_multiplier
        )

        delivery_time = (
            self.BASELINE_DELIVERY_HOURS * time_multiplier
        )

        cost = self.BASELINE_COST * cost_multiplier

        emissions_score = (
            emissions / self.BASELINE_EMISSIONS
        )

        time_score = (
            delivery_time / self.BASELINE_DELIVERY_HOURS
        )

        cost_score = (
            cost / self.BASELINE_COST
        )

        reward = -(
            0.50 * emissions_score
            + 0.30 * time_score
            + 0.20 * cost_score
        )

        self.episode_steps += 1
        self.current_index += 1

        terminated = self.current_index >= self.total_steps

        truncated = (
            self.episode_steps >= self.max_episode_steps
            and not terminated
        )

        if terminated:
            next_observation = np.zeros(
                len(self.feature_columns),
                dtype=np.float32
            )
            next_city = str(row["city"])
        else:
            next_observation = self._get_observation()
            next_city = str(
                self.data.iloc[self.current_index]["city"]
            )

        info = {
            "action_name": self.ACTIONS[action],
            "weather_state": weather_state,
            "weather_severity": weather_severity,
            "simulated_emissions": emissions,
            "simulated_delivery_hours": delivery_time,
            "simulated_cost": cost,
            "city": next_city
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info
        )
