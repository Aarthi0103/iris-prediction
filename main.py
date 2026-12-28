
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import traceback

app = FastAPI()

# Load model
model = joblib.load("iris_pipeline.pkl")

templates = Jinja2Templates(directory="templates")

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


@app.post("/predict")
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    try:
        data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        print("Input Data:", data)

        prediction = model.predict(data)[0]

        print("Prediction:", prediction)

        # Handle model output
        if isinstance(prediction, (int, np.integer)):
            flower_names = {
                0: "Iris Setosa",
                1: "Iris Versicolor",
                2: "Iris Virginica"
            }
            result = flower_names.get(int(prediction), str(prediction))
        else:
            result = str(prediction)

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": result
            }
        )

    except Exception as e:
        traceback.print_exc()

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": str(e)
            },
            status_code=500
        )
