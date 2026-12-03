import os
import torch
import torch.nn as nn
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from typing import List
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import secrets

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pth")
SCALER_PATH = os.getenv("SCALER_PATH", "models/scaler.pkl")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "secret123")
NUM_CLASSES = int(os.getenv("NUM_CLASSES", 3))
INPUT_SIZE = int(os.getenv("INPUT_SIZE", 5))


class SimpleNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SimpleNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, num_classes)
        )
    def forward(self, x):
        return self.net(x)


model = None
scaler = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, scaler
    try:
        model = SimpleNet(INPUT_SIZE, NUM_CLASSES)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        scaler = joblib.load(SCALER_PATH)
        print("Модель и scaler успешно загружены")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
    yield

app = FastAPI(title="ML Model API", lifespan=lifespan)
security = HTTPBasic()

def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    correct_user = secrets.compare_digest(credentials.username, API_USER)
    correct_pass = secrets.compare_digest(credentials.password, API_PASSWORD)
    if not (correct_user and correct_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

def preprocess_input(data: List[float]) -> np.ndarray:
    try:
        input_array = np.array(data).reshape(1, -1)
        scaled_data = scaler.transform(input_array)
        return torch.tensor(scaled_data, dtype=torch.float32)
    except Exception:
        raise HTTPException(status_code=400, detail="Ошибка предобработки данных. Проверьте формат.")

@app.get("/info")
def get_info():
    """Возвращает информацию о модели (Требование: классы, размер входа)"""
    return {
        "classes": ["Class_0", "Class_1", "Class_2"],
        "input_size": INPUT_SIZE,
        "status": "ready"
    }

class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_items=INPUT_SIZE, max_items=INPUT_SIZE)

@app.post("/predict")
def predict(request: PredictRequest, username: str = Depends(verify_credentials)):
    """Делает предсказание (Требование: предсказание, уверенность, top-k)"""
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Модель не готова к работе")
    
    if len(request.features) != INPUT_SIZE:
        raise HTTPException(status_code=422, detail=f"Ожидается {INPUT_SIZE} признаков, получено {len(request.features)}")

    try:
        
        tensor_input = preprocess_input(request.features)
        
        with torch.no_grad():
            logits = model(tensor_input)
            probs = torch.softmax(logits, dim=1)[0]
            pred_class = torch.argmax(probs).item()
            confidence = probs[pred_class].item()
        
        
        top_k = [{"class": f"Class_{i}", "confidence": float(probs[i])} for i in range(NUM_CLASSES)]
        top_k.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "prediction": f"Class_{pred_class}",
            "confidence": round(confidence, 4),
            "top_k": top_k
        }
    except Exception as e:
        
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера при предсказании")


@app.exception_handler(Exception)
def global_exception_handler(request, exc):
    return {"detail": "Внутренняя ошибка сервера"}
