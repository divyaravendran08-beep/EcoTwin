
# EcoTwin – Day 3 Progress Report

## Project Title
EcoTwin – Reinforcement Learning for Urban Carbon Dispersal

## Day 3 Objective
To collect, preprocess, validate and analyse real-world environmental datasets for selected global cities.

## 1. Historical Weather Data Collection

Source: Open-Meteo Historical Weather API

Dataset: global_city_weather_2025.csv

Cities:
- Chennai
- London
- New Delhi
- New York
- Tokyo
- Singapore

Data collected:
- Temperature
- Relative humidity
- Precipitation
- Wind speed

Total observations: 52,560 hourly records.

## 2. Weather Data Preprocessing

- Converted timestamps and numerical columns.
- Handled missing values.
- Removed duplicate records.
- Validated geographical coordinates.
- Created time-based and cyclical features.

Output: cleaned_weather_2025.csv

## 3. RL Observation Feature Preparation

Prepared environmental observation features for future reinforcement learning experiments.

Output: rl_observations_2025.csv

Note: This dataset contains observation features only. It is not yet a trained reinforcement learning environment.

## 4. Greenhouse-Gas Emissions Data Integration

Source: European Commission Joint Research Centre – EDGAR City Emissions Database.

Original dataset:
EDGAR_GHG_AP_by_UCDB_2026.xlsx

Measurement year: 2024

Selected cities:
- Chennai
- London
- New Delhi
- New York City
- Tokyo
- Singapore

Seven emissions sectors:
- Agriculture
- Energy
- Industry
- International
- Residential
- Transport
- Waste

Unit: tonnes of CO2 equivalent (tCO2e).

Output: edgar_city_ghg_2024.csv

## 5. Emissions Data Validation

Validation results:
- Six cities successfully extracted.
- Zero missing values.
- Zero duplicate cities.
- Zero negative emissions values.
- Seven sector values available for every selected city.

## 6. Environmental Analysis Engine

Developed a Python-based analysis script to:

- Calculate total greenhouse-gas emissions by city.
- Calculate emissions per person.
- Calculate emissions per square kilometre.
- Identify the highest contributing sector for each city.
- Calculate sector-wise contributions.
- Rank cities by total emissions.

Generated outputs:
- city_environment_analysis.csv
- sector_environment_analysis.csv

## 7. Important Scientific Considerations

- Weather and greenhouse-gas emissions are different environmental variables.
- EDGAR values are modelled estimates, not live sensor measurements.
- Weather data represents 2025, while emissions data represents 2024.
- The two datasets must retain their original measurement years.
- Future reinforcement learning experiments require documented assumptions, validated baselines and scientifically defensible reward functions.

## 8. Day 3 Outcome

Successfully established a multi-source environmental data pipeline and completed initial city-level greenhouse-gas analysis for six selected global cities.

## Next Development Stage

Develop the environmental intelligence engine, followed by machine learning experiments, global visualisation and reinforcement learning scenario evaluation.
