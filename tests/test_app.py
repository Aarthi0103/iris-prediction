from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_css():
    response = client.get("/static/style.css")
    assert response.status_code == 200

def test_predict():
    data = {"sepal_length": 5.1, "sepal_width": 3.5,
            "petal_length": 1.4, "petal_width": 0.2}
    with TestClient(app) as c:
        response = c.post("/predict", json=data)
    assert response.status_code == 200
    assert "setosa" in response.json()["predicted_class"].lower()