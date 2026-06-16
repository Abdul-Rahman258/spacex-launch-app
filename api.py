from fastapi import FastAPI
from fastapi.responses import FileResponse
import pandas as pd
import joblib
from pydantic import BaseModel
import os

app = FastAPI()

class PredictionInput(BaseModel):
    payload_mass: float
    temperature: float
    wind_speed: float
    precipitation: int
    rocket: str
    launch_site: str
    orbit: str

@app.get("/data")
async def get_data():
    """Return processed launch data."""
    df = pd.read_csv('data/processed_launches.csv')
    return df.to_dict(orient='records')

@app.get("/plots/{plot_name}")
async def get_plot(plot_name: str):
    """Serve EDA plots."""
    plot_path = f'static/plots/{plot_name}'
    if os.path.exists(plot_path):
        return FileResponse(plot_path)
    return {"error": "Plot not found"}

@app.post("/predict")
async def predict(input: PredictionInput):
    """Predict launch success probability."""
    model = joblib.load('models/rf_model.pkl')
    df = pd.read_csv('data/processed_launches.csv')
    feature_columns = [col for col in df.columns if col not in ['success', 'date', 'flight_number']]
    
    # Prepare input
    params = input.dict()
    for key in ['rocket', 'launch_site', 'orbit']:
        params[f"{key}_{params[key]}"] = 1
        del params[key]
    
    prob = model.predict_proba(pd.DataFrame([params]).reindex(columns=feature_columns, fill_value=0))[0][1]
    return {"success_probability": prob}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)