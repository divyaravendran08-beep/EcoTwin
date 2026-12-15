
from fastapi import APIRouter
from backend.app.models.carbon import CarbonData

router = APIRouter(
    prefix="/carbon",
    tags=["Carbon Data"]
)

sample_cities = [
    CarbonData(
        city="Chennai",
        country="India",
        latitude=13.0827,
        longitude=80.2707,
        carbon_emission=12.5,
        temperature=32.0,
        population=11000000
    ),
    CarbonData(
        city="London",
        country="United Kingdom",
        latitude=51.5072,
        longitude=-0.1276,
        carbon_emission=8.2,
        temperature=15.0,
        population=9000000
    ),
    CarbonData(
        city="New Delhi",
        country="India",
        latitude=28.6139,
        longitude=77.2090,
        carbon_emission=14.2,
        temperature=30.0,
        population=32000000
    ),
    CarbonData(
        city="New York",
        country="USA",
        latitude=40.7128,
        longitude=-74.0060,
        carbon_emission=10.8,
        temperature=18.0,
        population=8300000
    ),
    CarbonData(
        city="Tokyo",
        country="Japan",
        latitude=35.6762,
        longitude=139.6503,
        carbon_emission=9.6,
        temperature=19.0,
        population=14000000
    ),
    CarbonData(
        city="Singapore",
        country="Singapore",
        latitude=1.3521,
        longitude=103.8198,
        carbon_emission=11.3,
        temperature=29.0,
        population=5900000
    )
]


@router.get("/")
def get_carbon_data():
    return sample_cities


@router.get("/search")
def search_city(city: str):
    results = [
        item for item in sample_cities
        if item.city.lower() == city.lower()
    ]

    if not results:
        return {"message": "City not found"}

    return results

@router.get("/analysis")
def analyze_carbon():
    analysis = []

    for item in sample_cities:
        if item.carbon_emission < 9:
            level = "Low"
        elif item.carbon_emission < 12:
            level = "Moderate"
        else:
            level = "High"

        analysis.append({
            "city": item.city,
            "country": item.country,
            "carbon_emission": item.carbon_emission,
            "emission_level": level
        })

    return analysis

@router.get("/summary")
def carbon_summary():
    total_cities = len(sample_cities)

    average_emission = sum(
        item.carbon_emission for item in sample_cities
    ) / total_cities

    highest_city = max(
        sample_cities,
        key=lambda item: item.carbon_emission
    )

    lowest_city = min(
        sample_cities,
        key=lambda item: item.carbon_emission
    )

    return {
        "total_cities": total_cities,
        "average_emission": round(average_emission, 2),
        "highest_emission_city": highest_city.city,
        "highest_emission": highest_city.carbon_emission,
        "lowest_emission_city": lowest_city.city,
        "lowest_emission": lowest_city.carbon_emission
    }
