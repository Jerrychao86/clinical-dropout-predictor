# Clinical Trial Dropout Predictor

This portfolio project trains a logistic regression model on 500 fictional clinical-trial records and serves predictions through FastAPI. It covers the workflow from generating and exploring data to testing the API, packaging it with Docker, and deploying it to Google Cloud Run.

## Live Demo

Open the [interactive API documentation](https://clinical-dropout-api-189538853289.northamerica-south1.run.app/docs), expand `POST /predict`, and select **Try it out**. Use this fictional example and select **Execute**.

```json
{
  "age": 70,
  "treatment_group": "Drug",
  "distance_km": 80,
  "missed_visits": 3,
  "adverse_events": 2
}
```

The API returns a predicted class (`1` for dropout or `0` for remaining in the study), an estimated dropout probability, and a readable label. `GET /` returns a status message.

## Run Locally

From the repository root, run these commands in PowerShell with Python 3.14 installed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path models | Out-Null
python src\train_model.py
python -m uvicorn app.main:app --reload
```

Open the [local API documentation](http://127.0.0.1:8000/docs). The synthetic dataset is included in the repository. Run `python src\generate_data.py` to regenerate it.

## Run Tests

After training, run `python -m pytest -v` from the repository root. The three tests check the status endpoint, a valid prediction, and rejection of an out-of-range age.

## Run With Docker

```powershell
docker build -t clinical-dropout-api .
docker run --rm -p 127.0.0.1:8000:8000 clinical-dropout-api
```

The Docker build trains the model from the included CSV and stores the trained artifact in the image. Cloud Build uses the same Dockerfile, Artifact Registry stores the image, and Cloud Run serves the API. Run the local Python and Docker examples separately because they use the same port.

## Model Results and Limitations

The held-out test set contained 100 fictional records. The model reached **72% accuracy**, compared with **69%** for always predicting that a participant would remain in the study. Dropout precision was **71%** and dropout recall was **16%**. The model identified 5 of the 31 dropouts and missed 26. Run `python src\evaluate_model.py` to reproduce the evaluation.

These results describe a synthetic dataset. The public API is for educational demonstrations with fictional inputs only. The model has no clinical validation.
