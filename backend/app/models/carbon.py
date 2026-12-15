from pydantic import BaseModel
from typing import Optional


class CarbonData(BaseModel):
    city: str
    country: str
    latitude: float
    longitude: float
    carbon_emission: float
    temperature: Optional[float] = None
    population: Optional[int] = None