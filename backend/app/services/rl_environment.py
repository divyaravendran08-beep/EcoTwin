
import pandas as pd
import numpy as np
from pathlib import Path


class EcoTwinEnvironment:
    """
    EcoTwin Supply Chain Sustainability Simulation.

    Uses prepared weather observations and simulates
    supply-chain decisions with emissions, time, and cost tradeoffs.

    Note:
    Action effects are illustrative simulation assumptions,
    not measured real-world transport outcomes.
    """

    ACTIONS = {
        0: "standard_route",
        1: "eco_route",
        2: "express_route",
    }

    # Illustrative action parameters:
    # emissions multiplier, delivery-time multiplier, cost multiplier
    ACTION_EFFECTS = {
        0: (1.00, 1.00, 1.00),
        1: (0.75, 1.15, 1.10),
        2: (1.30, 0.75, 1.35),
    }

    def __init__(self, dataset_path=None):

        if dataset_path is None:
            base_dir = Path(__file__).resolve().parents[2]

            dataset_path = (
                base_dir
                / "data"
                / "processed"
                / "rl_observations_2025.csv"
            )

        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"RL dataset not found: {self.dataset_path}"
            )

        self.data = pd.read_csv(self.dataset_path)

        if self.data.empty:
            raise ValueError("RL dataset is empty.")

        self.data = self.data.fillna(0)

        self.feature_columns = [
            column
            for column in self.data.columns
            if column not in ["timestamp", "city"]
        ]

        if not self.feature_columns:
            raise ValueError("No observation features found.")

        self.current_index = 0
        self.total_steps = len(self.data)
        self.episode_steps = 0

        # Illustrative baseline values for a simulated shipment
        self.baseline_emissions = 100.0
        self.baseline_delivery_hours = 24.0
        self.baseline_cost = 1000.0

        self.max_episode_steps = min(100, self.total_steps)

    def _get_observation(self):
        row = self.data.iloc[self.current_index]

        observation = row[self.feature_columns].to_numpy(
            dtype=np.float32
        )

        return observation

    def reset(self, start_index=0):
        """
        Reset the environment.

        Returns:
            observation, info
        """

        if start_index < 0 or start_index >= self.total_steps:
            raise ValueError("Invalid start_index.")

        self.current_index = start_index
        self.episode_steps = 0

        observation = self._get_observation()

        info = {
            "city": str(self.data.iloc[self.current_index]["city"]),
            "timestamp": str(
                self.data.iloc[self.current_index]["timestamp"]
            ),
            "action": None,
        }

        return observation, info

    def step(self, action):
        """
        Perform one supply-chain simulation step.

        Returns:
            observation, reward, terminated, truncated, info
        """

        if action not in self.ACTIONS:
            raise ValueError(
                "Invalid action. Choose 0, 1, or 2."
            )

        emissions_multiplier, time_multiplier, cost_multiplier = (
            self.ACTION_EFFECTS[action]
        )

        emissions = (
            self.baseline_emissions * emissions_multiplier
        )

        delivery_time = (
            self.baseline_delivery_hours * time_multiplier
        )

        cost = self.baseline_cost * cost_multiplier

        # Normalize each metric against its baseline
        emissions_score = emissions / self.baseline_emissions
        time_score = delivery_time / self.baseline_delivery_hours
        cost_score = cost / self.baseline_cost

        # Lower emissions, time, and cost produce a higher reward
        reward = -(
            0.50 * emissions_score
            + 0.30 * time_score
            + 0.20 * cost_score
        )

        self.episode_steps += 1

        # Move to the next weather observation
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
        else:
            next_observation = self._get_observation()

        info = {
            "action_name": self.ACTIONS[action],
            "simulated_emissions": emissions,
            "simulated_delivery_hours": delivery_time,
            "simulated_cost": cost,
            "city": str(
                self.data.iloc[
                    min(self.current_index, self.total_steps - 1)
                ]["city"]
            ),
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
