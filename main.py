from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Sentiment & Toxicity API")

templates = Jinja2Templates(directory="templates")

# --- Модель 1: Тональность ---
sentiment_classifier = pipeline(
    "text-classification",
    model="Facececersek/bedrock-sentiment-tiny"
)

# --- Модель 2: Токсичность (рабочая) ---
toxicity_classifier = pipeline(
    "text-classification",
    model="martin-ha/toxic-comment-model"
)


class TextRequest(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Отдаёт главную страницу с формой."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_sentiment(request: TextRequest):
    """Классифицирует тональность текста."""
    result = sentiment_classifier(request.text)[0]
    return {
        "label": result["label"],
        "score": round(result["score"], 4)
    }


@app.post("/predict/toxicity")
def predict_toxicity(request: TextRequest):
    """Классифицирует текст на токсичность."""
    result = toxicity_classifier(request.text)[0]

    print(f"DEBUG: Модель вернула label={result['label']}, score={result['score']}")

    raw_label = result["label"].lower()

    if raw_label in ("toxic", "label_0"):
        label = "TOXIC"
    else:
        label = "NON-TOXIC"

    return {
        "label": label,
        "score": round(result["score"], 4)
    }