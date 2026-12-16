
import requests
import pandas as pd
from pathlib import Path
import time

# Open-Meteo historical weather API
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# Six EcoTwin cities
CITIES = [
    {"city": "Chennai", "country": "India", "latitude": 13.0827, "longitude": 80.2707},
    {"city": "London", "country": "United Kingdom", "latitude": 51.5072, "longitude": -0.1276},
    {"city": "New Delhi", "country": "India", "latitude": 28.6139, "longitude": 77.2090},
    {"city": "New York", "country": "USA", "latitude": 40.7128, "longitude": -74.0060},
    {"city": "Tokyo", "country": "Japan", "latitude": 35.6762, "longitude": 139.6503},
    {"city": "Singapore", "country": "Singapore", "latitude": 1.3521, "longitude": 103.8198}
]

# Historical data period
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"

# Output directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_city_data = []

for city_info in CITIES:
    print(f"Collecting weather data for {city_info['city']}...")

    params = {
        "latitude": city_info["latitude"],
        "longitude": city_info["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m"
        ],
        "timezone": "UTC"
    }

    try:
        response = requests.get(API_URL, params=params, timeout=60)
        response.raise_for_status()

        weather = response.json()
        hourly = weather["hourly"]

        city_df = pd.DataFrame({
            "timestamp": hourly["time"],
            "city": city_info["city"],
            "country": city_info["country"],
            "latitude": city_info["latitude"],
            "longitude": city_info["longitude"],
            "temperature_c": hourly["temperature_2m"],
            "humidity_percent": hourly["relative_humidity_2m"],
            "precipitation_mm": hourly["precipitation"],
            "wind_speed_kmh": hourly["wind_speed_10m"]
        })

        all_city_data.append(city_df)
        print(f"Collected {len(city_df)} records for {city_info['city']}.")

    except (requests.RequestException, KeyError, ValueError) as error:
        print(f"Error collecting {city_info['city']}: {error}")

    time.sleep(1)

if all_city_data:
    final_df = pd.concat(all_city_data, ignore_index=True)

    output_file = OUTPUT_DIR / "global_city_weather_2025.csv"
    final_df.to_csv(output_file, index=False)

    print("\nWeather data collection completed!")
    print(f"Total records: {len(final_df)}")
    print(f"Cities collected: {final_df['city'].nunique()}")
    print(f"Saved to: {output_file}")
else:
    print("No weather data was collected. Please check your internet connection.")
