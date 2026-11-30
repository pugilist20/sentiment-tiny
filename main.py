from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI(title="Sentiment & Toxicity API")

templates = Jinja2Templates(directory="templates")

sentiment_classifier = pipeline(
    "text-classification",
    model="Facececersek/bedrock-sentiment-tiny"
)

toxicity_tokenizer = AutoTokenizer.from_pretrained(
    "AmritJain/dendritic-bert-tiny-toxicity"
)
toxicity_model = AutoModelForSequenceClassification.from_pretrained(
    "AmritJain/dendritic-bert-tiny-toxicity"
)
toxicity_model.eval()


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
    result = sentiment_classifier(request.text)[0]
    return {
        "label": result["label"],
        "score": round(result["score"], 4)
    }


@app.post("/predict/toxicity")
def predict_toxicity(request: TextRequest):
    inputs = toxicity_tokenizer(
        request.text, return_tensors="pt", max_length=128, truncation=True, padding=True
    )
    with torch.no_grad():
        outputs = toxicity_model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)

    toxic_score = probabilities[0][1].item()

    threshold = 0.65
    label = "TOXIC" if toxic_score > threshold else "NON-TOXIC"

    return {"label": label, "score": round(toxic_score, 4)}