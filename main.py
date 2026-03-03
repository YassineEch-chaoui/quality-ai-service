from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import uvicorn

app = FastAPI()

# 1. Nwajdo l'modèle
df = pd.read_csv('knitting_mock_data.csv')
X = df[['diameter', 'weight']]
y = df['quality_status']

model = RandomForestClassifier()
model.fit(X, y)

# 2. La structure dyal data
class MachineData(BaseModel):
    machine_number: str
    style: str
    diameter: int
    weight: float

# 3. L'Endpoint
@app.post("/predict")
def predict_quality(data: MachineData):
    input_data = pd.DataFrame([[data.diameter, data.weight]], columns=['diameter', 'weight'])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    status = "Defective" if prediction == 1 else "Good"

    return {
        "machine": data.machine_number,
        "predicted_status": status,
        "defect_probability": round(probability * 100, 2)
    }