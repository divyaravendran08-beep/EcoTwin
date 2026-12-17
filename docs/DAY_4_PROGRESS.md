
# EcoTwin — Day 4 Progress Report

## Reinforcement Learning Environment Development

**Project:** EcoTwin: Supply Chain Ripple Effect Predictor  
**Day:** 4  
**Date:** December 17, 2026

## Objectives

- Develop an initial supply-chain simulation environment.
- Define observation features from prepared environmental data.
- Model multiple supply-chain decision strategies.
- Implement a reward function balancing emissions, delivery time, and operational cost.
- Evaluate route strategies through repeated simulation steps.

## Implementation

### RL Environment

Created:
`backend/app/services/rl_environment.py`

Implemented:
- Environmental observation loading
- Environment reset functionality
- Three supply-chain actions
- Simulation step functionality
- Reward calculation
- Episode termination and truncation
- Simulation metrics reporting

### Available Actions

| Action | Strategy |
|---|---|
| 0 | Standard Route |
| 1 | Eco Route |
| 2 | Express Route |

### Observation Dataset

Dataset:
`backend/data/processed/rl_observations_2025.csv`

- Total observations: 52,560
- Observation features: 14
- Data source: Prepared 2025 city weather observations

## Reward Function

The simulation evaluates:

- Greenhouse gas emissions
- Delivery duration
- Operational cost

The reward function assigns weights of 50%, 30%, and 20%, respectively, to normalized emissions, delivery time, and cost.

## Evaluation Results

| Strategy | Reward (100 steps) | Emissions | Delivery Time | Cost |
|---|---:|---:|---:|---:|
| Standard | -100.0 | 100 | 24 hrs | 1000 |
| Eco | -94.0 | 75 | 27.6 hrs | 1100 |
| Express | -114.5 | 130 | 18 hrs | 1350 |

The Eco Route achieved the highest reward in the initial simulation.

## Validation

- RL environment loaded successfully.
- Observation vector shape verified.
- All three actions executed successfully.
- Reward calculation validated.
- Strategy evaluation completed for 100 steps per strategy.

## Important Limitations

The route emissions, delivery times, and costs currently use illustrative baseline assumptions and action multipliers.

The current implementation is a simulation environment, not a trained reinforcement learning agent.

## Next Steps

- Improve simulation realism.
- Incorporate environmental factors into action outcomes.
- Train a reinforcement learning agent.
- Evaluate learned policies against baseline strategies.
- Integrate simulation results with the EcoTwin API and dashboard.

## Day 4 Status

Initial RL simulation environment and baseline strategy evaluation completed successfully.
