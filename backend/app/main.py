
from fastapi import FastAPI

from backend.app.api.carbon import router as carbon_router
from backend.app.api.rl import router as rl_router
from backend.app.api.weather import router as weather_router


app = FastAPI(
    title="EcoTwin API",
    description="Reinforcement Learning for Urban Carbon Dispersal",
    version="1.2.0"
)

app.include_router(carbon_router)
app.include_router(rl_router)
app.include_router(weather_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to EcoTwin API!",
        "project": "EcoTwin",
        "status": "Backend is running",
        "features": [
            "Carbon Data Analysis",
            "RL Route Recommendations",
            "Weather Forecasting",
            "Combined ML and RL Predictions"
        ]
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "EcoTwin"
    }
