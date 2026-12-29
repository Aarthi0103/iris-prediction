from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["pipeline"] = joblib.load(BASE / "iris_pipeline.pkl")
    yield
    ml_models.clear()


app = FastAPI(lifespan=lifespan)

if (BASE / "static").is_dir():
    app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def home():
    for folder in ("templates", "static", "."):
        page = BASE / folder / "index.html"
        if page.exists():
            return FileResponse(page)
    raise HTTPException(404, "index.html dorakaledu")


def clean_name(label):
    if isinstance(label, (int, np.integer)):
        return ["setosa", "versicolor", "virginica"][int(label)]
    return str(label).replace("Iris-", "").replace("Iris ", "")


@app.post("/predict")
async def predict(request: Request):
    if "application/json" in request.headers.get("content-type", ""):
        payload = await request.json()
    else:
        payload = await request.form()

    values = list(payload.values())
    if len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    if len(values) != 4:
        raise HTTPException(400, "4 values kavali")

    data = np.array([values], dtype=float)
    model = ml_models["pipeline"]
    result = {"predicted_class": clean_name(model.predict(data)[0])}



    return result
    