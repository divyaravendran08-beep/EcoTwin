from fastapi import FastAPI
from backend.app.api.carbon import router as carbon_router

app = FastAPI(
    title="EcoTwin API",
    description="Reinforcement Learning for Urban Carbon Dispersal",
    version="1.0.0"
)


app.include_router(carbon_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to EcoTwin API!",
        "project": "EcoTwin",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "EcoTwin"
    }