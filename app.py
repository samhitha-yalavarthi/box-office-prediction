from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load("model/boxoffice_model.pkl")

@app.get("/")
def home():
    return {"message": "Box Office Prediction API Running"}

@app.post("/predict")
def predict(budget: float, popularity: float, runtime: float,
            vote_average: float, vote_count: float):

    features = np.array([[budget, popularity, runtime,
                          vote_average, vote_count]])

    prediction = model.predict(features)

    return {"predicted_revenue": float(prediction[0])}