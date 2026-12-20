# Day 7 Progress - Balanced Q-Learning and API Integration

## 1. Project Update

Improved the EcoTwin reinforcement learning component by implementing a balanced
Q-learning training experiment and integrating the resulting model with the
FastAPI route recommendation service.

## 2. Balanced Q-Learning

- Algorithm: Tabular Q-Learning (one-step contextual decision formulation).
- Training decisions: 12,000.
- Learning rate: 0.1.
- Discount factor: 0.0.
- Final exploration rate: 0.1.
- Random seed: 42.
- Weather states: Favorable, Moderate, Severe.
- Training visits: 4,000 per weather state.

### Learned Route Policy

| Weather State | Recommended Route |
|---|---|
| Favorable | eco_route |
| Moderate | standard_route |
| Severe | standard_route |

## 3. Model Evaluation

The training experiment evaluated standard, eco-friendly, and express routes
under each weather condition.

The balanced training procedure repeats existing observations when sampling
underrepresented weather states. It does not create additional real-world data.

Important limitations:
- Severe weather has only 94 original observations.
- Moderate-weather route differences are relatively small.
- Route actions do not influence subsequent weather observations.
- A zero discount factor is used for immediate contextual route decisions.
- Emissions, delivery times, and costs are illustrative simulation outputs,
  not measured real-world transport data.

## 4. API Integration

Updated the RL service to load and validate the balanced Q-learning model.

Successfully tested the following endpoints through FastAPI Swagger UI:

### GET /rl/recommend

| Rainfall (mm) | Wind (km/h) | Expected Weather | Recommended Route | Result |
|---:|---:|---|---|---|
| 0 | 5 | Favorable | eco_route | HTTP 200 |
| 5 | 20 | Moderate | standard_route | HTTP 200 |
| 10 | 60 | Severe | standard_route | HTTP 200 |

### GET /weather/forecast

Test input:
- Temperature: 30 C
- Humidity: 70%
- Rainfall: 0 mm
- Wind speed: 5 km/h
- Latitude: 13.0827
- Longitude: 80.2707
- Timestamp: 2026-12-20T13:00:00

Results:
- Weather model: RandomForestRegressor
- Prediction target: next_hour_temperature_c
- Predicted next-hour temperature: 29.1 C
- Route recommendation: eco_route
- API response: HTTP 200

The weather model predicts temperature only. The route recommendation uses
the supplied current rainfall and wind speed.

## 5. Files Updated

- backend/scripts/train_q_learning.py
- backend/scripts/validate_balanced_model.py
- backend/app/services/rl_service.py
- backend/models/q_learning_agent_balanced.pkl
- backend/results/q_learning_metrics_balanced.json

## 6. Outcome

Balanced Q-learning training completed successfully.
The trained model was validated and integrated into the RL service.
All three route recommendation tests and the combined weather forecast
integration test returned successful HTTP 200 responses.

## 7. Next Steps

- Continue improving the weather and route recommendation components.
- Expand validation with more representative severe-weather observations.
- Improve documentation and frontend integration.
