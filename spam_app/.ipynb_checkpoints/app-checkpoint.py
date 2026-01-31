from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import os
import joblib
#server
app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/")
def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))



# ✅ CORS: يخلي الbrowser يسمح للـ HTML يهضر مع API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


model = joblib.load("../model/spam_pipeline.joblib")
#verifie si les donnees arrives sont en json
class Message(BaseModel):
    message: str

    
@app.post("/predict")

def predict(msg: Message):
    #text envoye par user en lenvoie au model
    text = msg.message
    proba = model.predict_proba([text])[0]
    #en prend la probabilite que sa soit un spam
    spam_proba = proba[1]
    
    label = "spam" if spam_proba >= 0.3 else "ham"

    return {
        "label": label,
        "spam_probability": spam_proba
    }

