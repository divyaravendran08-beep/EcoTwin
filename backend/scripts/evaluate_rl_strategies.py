
from app.services.rl_environment import EcoTwinEnvironment


def evaluate_strategy(action, strategy_name):
    env = EcoTwinEnvironment()
    observation, info = env.reset()

    total_reward = 0
    total_emissions = 0
    total_delivery_time = 0
    total_cost = 0
    steps = 0

    while steps < 100:
        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        total_emissions += info["simulated_emissions"]
        total_delivery_time += info["simulated_delivery_hours"]
        total_cost += info["simulated_cost"]

        steps += 1

        if terminated or truncated:
            break

    print(f"\nStrategy: {strategy_name}")
    print("Simulation steps:", steps)
    print("Total reward:", round(total_reward, 3))
    print("Average emissions:", round(total_emissions / steps, 2))
    print("Average delivery time:", round(total_delivery_time / steps, 2))
    print("Average cost:", round(total_cost / steps, 2))


def main():
    print("\n========== ECOTWIN STRATEGY EVALUATION ==========")

    evaluate_strategy(0, "Standard Route")
    evaluate_strategy(1, "Eco Route")
    evaluate_strategy(2, "Express Route")

    print("\nStrategy evaluation completed!")


if __name__ == "__main__":
    main()
