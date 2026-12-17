
from app.services.rl_environment import EcoTwinEnvironment


def main():
    print("\n========== ECOTWIN RL ENVIRONMENT TEST ==========\n")

    env = EcoTwinEnvironment()

    print("Dataset loaded successfully!")
    print("Total observations:", env.total_steps)
    print("Observation features:", len(env.feature_columns))
    print("Available actions:", env.ACTIONS)

    observation, info = env.reset()

    print("\nEnvironment Reset")
    print("Initial city:", info["city"])
    print("Initial timestamp:", info["timestamp"])
    print("Observation shape:", observation.shape)

    print("\nTesting supply-chain actions...\n")

    for action in range(3):
        env.reset()

        observation, reward, terminated, truncated, info = env.step(action)

        print("Action:", info["action_name"])
        print("Simulated emissions:", info["simulated_emissions"])
        print("Delivery time:", info["simulated_delivery_hours"], "hours")
        print("Cost:", info["simulated_cost"])
        print("Reward:", round(reward, 4))
        print("Terminated:", terminated)
        print("Truncated:", truncated)
        print("-" * 45)

    print("\nRL Environment Test Completed Successfully!")


if __name__ == "__main__":
    main()
