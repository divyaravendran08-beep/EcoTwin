import pickle
from pathlib import Path

path = Path("backend/models/q_learning_agent_balanced.pkl")

with open(path, "rb") as file:
    model = pickle.load(file)

print("MODEL VALIDATION")
print("----------------")
print("Project:", model["project"])
print("Algorithm:", model["algorithm"])
print("Training decisions:", model["training_decisions"])
print("Discount factor:", model["discount_factor"])

print("\nLearned policy:")
for state, action in model["learned_policy"].items():
    print(f"{state}: {action}")

print("\nQ-table:")
for state, values in model["q_table"].items():
    print(f"{state}: {values}")

print("\nValidation completed.")
