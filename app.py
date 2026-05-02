import pandas as pd
import numpy as np
import torch
from torch import nn
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib

app = FastAPI()

templates = Jinja2Templates(directory="templates")

class CustomerModel(nn.Module):
    def __init__(self, input_features, num_classes):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3), 
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        return self.layer_stack(x)

# Global değişkenler
model = None
le = None
encoder = None
scaler = None

@app.on_event("startup")
def load_models():
    global model, le, encoder, scaler
    # Ön işlemcileri yükle
    le = joblib.load("saved_models/label_encoder.pkl")
    encoder = joblib.load("saved_models/onehot_encoder.pkl")
    scaler = joblib.load("saved_models/scaler.pkl")
    
    cat_cols = ["Gender", "Ever_Married", "Graduated", "Profession", "Var_1", "Spending_Score"]
    num_cols = ["Age", "Work_Experience", "Family_Size"]
    
    # Giriş özellik boyutunu hesapla
    input_features = len(encoder.get_feature_names_out(cat_cols)) + len(num_cols)
    
    # Modeli yükle
    model = CustomerModel(input_features=input_features, num_classes=4)
    # PyTorch 2.0+ uyumluluğu için weights_only=True eklenebilir ancak eski versiyonlar için kullanmıyoruz
    model.load_state_dict(torch.load("saved_models/customer_model.pt"))
    model.eval()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.post("/predict")
async def predict(
    Gender: str = Form(...),
    Ever_Married: str = Form(...),
    Age: float = Form(...),
    Graduated: str = Form(...),
    Profession: str = Form(...),
    Work_Experience: float = Form(...),
    Family_Size: float = Form(...),
    Var_1: str = Form(...),
    Spending_Score: str = Form(...)
):
    try:
        # 1. Gelen veriyi DataFrame'e dönüştür
        data = {
            "Gender": [Gender],
            "Ever_Married": [Ever_Married],
            "Graduated": [Graduated],
            "Profession": [Profession],
            "Var_1": [Var_1],
            "Spending_Score": [Spending_Score],
            "Age": [Age],
            "Work_Experience": [Work_Experience],
            "Family_Size": [Family_Size]
        }
        df = pd.DataFrame(data)
        
        cat_cols = ["Gender", "Ever_Married", "Graduated", "Profession", "Var_1", "Spending_Score"]
        num_cols = ["Age", "Work_Experience", "Family_Size"]
        
        # 2. Ön işleme
        X_encoded = encoder.transform(df[cat_cols])
        X_scaled = scaler.transform(df[num_cols])
        
        # 3. Birleştirme ve Tensor
        X_final = np.hstack((X_encoded, X_scaled))
        X_tensor = torch.tensor(X_final, dtype=torch.float32)
        
        # 4. Tahmin Etme
        with torch.inference_mode():
            logits = model(X_tensor)
            pred_idx = torch.argmax(logits, dim=1).item()
            
        # 5. Sayısal etiketi tekrar yazıya ("A", "B", "C", "D") çevirme
        prediction = le.inverse_transform([pred_idx])[0]
        
        return {"prediction": prediction}
    except Exception as e:
        return {"error": str(e)}
