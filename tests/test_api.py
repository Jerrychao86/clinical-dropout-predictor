from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Clinical dropout prediction API is running"
    }


def test_valid_prediction():
    response = client.post(
        "/predict",
        json={
            "age": 70,
            "treatment_group": "Drug",
            "distance_km": 80,
            "missed_visits": 3,
            "adverse_events": 2,
        },
    )

    result = response.json()

    assert response.status_code == 200
    assert result["prediction"] in [0, 1]
    assert 0 <= result["dropout_probability"] <= 1
    assert result["prediction_label"] in ["May drop out", "May remain"]


def test_invalid_age_is_rejected():
    response = client.post(
        "/predict",
        json={
            "age": 10,
            "treatment_group": "Drug",
            "distance_km": 80,
            "missed_visits": 3,
            "adverse_events": 2,
        },
    )

    assert response.status_code == 422