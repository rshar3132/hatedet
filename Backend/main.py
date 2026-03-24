from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = FastAPI()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this to your needs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define your labels manually
ID2LABEL = {
    0: "hate_speech",
    1: "offensive_language", 
    2: "neither"
}

print("loading model...")
try:
    model = AutoModelForSequenceClassification.from_pretrained('./model_save/')
    tokenizer = AutoTokenizer.from_pretrained('./model_save/')
    model.eval()
    print("model loaded.")
except Exception as e:
    print(f"Error loading model: {e}")
    raise 

class TextInput(BaseModel):
    text: str

class TextOutput(BaseModel):
    label : str
    confidence: float

@app.get("/")
def read_root():
    return {"status": "Model is loaded and API is running."}

@app.post("/predict", response_model=TextOutput)
def predict(input: TextInput):
    try:
        inputs = tokenizer(input.text, return_tensors="pt", truncation=True, padding=True, max_length=512)  
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        confidence, predicted_class = torch.max(probabilities, dim=-1)

        # Map the class ID to actual label
        class_id = predicted_class.item()
        label = ID2LABEL.get(class_id, f"unknown_class_{class_id}")
        
        return TextOutput(label=label, confidence=confidence.item())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch")
def predict_batch(texts: list[str]):
    try:
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        confidences, predicted_classes = torch.max(probabilities, dim=-1)
        
        results = [
            {
                "text": text,
                "label": ID2LABEL.get(pred.item(), f"unknown_class_{pred.item()}"),
                "confidence": float(conf.item())
            }
            for text, pred, conf in zip(texts, predicted_classes, confidences)
        ]
        
        return {"predictions": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model_info")
def model_info():
    return {
        "model_type": model.config.model_type,
        "num_labels": model.config.num_labels,
        "labels": ID2LABEL
    }