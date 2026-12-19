
from fastapi import APIRouter, HTTPException, Query

from backend.app.services.rl_service import recommend_route


router = APIRouter(
    prefix="/rl",
    tags=["Reinforcement Learning"]
)


@router.get("/recommend")
def get_route_recommendation(
    precipitation_mm: float = Query(ge=0),
    wind_speed_kmh: float = Query(ge=0)
):

    try:

        result = recommend_route(
            precipitation_mm=precipitation_mm,
            wind_speed_kmh=wind_speed_kmh
        )

        return result

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
