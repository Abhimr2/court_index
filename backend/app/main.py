from fastapi import FastAPI

app = FastAPI(
    title="Court Index API",
    description="NBA player impact analytics and ratings",
    version="1.0.0"
)

@app.get("/")
def root():
    return {"message": "Welcome to Court Index"}

@app.get("/health")
def example():
    return {
        "status": "healthy",
        "service": "Court Index API"
    }

@app.get("/api/v1/players/{player_id}")
def get_player(player_id: int):
    return {"player_id": player_id}