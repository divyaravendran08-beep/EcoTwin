
from fastapi import APIRouter, HTTPException, Query

from backend.app.services.weather_service import (
    predict_next_hour_temperature
)

router = APIRouter(
    prefix="/weather",
    tags=["Weather Forecasting"]
)


@router.get("/forecast")
def get_weather_forecast(
    temperature_c: float = Query(),
    humidity_percent: float = Query(ge=0, le=100),
    precipitation_mm: float = Query(ge=0),
    wind_speed_kmh: float = Query(ge=0),
    latitude: float = Query(ge=-90, le=90),
    longitude: float = Query(ge=-180, le=180),
    timestamp: str = Query()
):
    try:
        result = predict_next_hour_temperature(
            temperature_c=temperature_c,
            humidity_percent=humidity_percent,
            precipitation_mm=precipitation_mm,
            wind_speed_kmh=wind_speed_kmh,
            latitude=latitude,
            longitude=longitude,
            timestamp=timestamp
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
