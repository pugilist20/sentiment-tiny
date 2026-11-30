from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI(title="Sentiment & Toxicity API")

# --- Модель 1: Анализ тональности (через pipeline) ---
sentiment_classifier = pipeline(
    "text-classification",
    model="Facececersek/bedrock-sentiment-tiny"
)

# --- Модель 2: Детекция токсичности (ручная загрузка) ---
toxicity_tokenizer = AutoTokenizer.from_pretrained(
    "AmritJain/dendritic-bert-tiny-toxicity"
)
toxicity_model = AutoModelForSequenceClassification.from_pretrained(
    "AmritJain/dendritic-bert-tiny-toxicity"
)
toxicity_model.eval()


class TextRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    """Health check для Render."""
    return {"status": "ok"}


@app.post("/predict")
def predict_sentiment(request: TextRequest):
    """Классифицирует тональность текста (positive / negative)."""
    result = sentiment_classifier(request.text)[0]
    return {
        "label": result["label"],
        "score": round(result["score"], 4)
    }


@app.post("/predict/toxicity")
def predict_toxicity(request: TextRequest):
    """Классифицирует текст на токсичность (toxic / non-toxic)."""
    inputs = toxicity_tokenizer(
        request.text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    )
    with torch.no_grad():
        outputs = toxicity_model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)

    # Индекс 1 — токсичность (0: non-toxic, 1: toxic)
    toxic_score = probabilities[0][1].item()
    label = "TOXIC" if toxic_score > 0.5 else "NON-TOXIC"

    return {
        "label": label,
        "score": round(toxic_score, 4)
    }