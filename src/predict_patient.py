from pathlib import Path

import joblib
import pandas as pd


project_folder = Path(__file__).resolve().parent.parent
model_file = project_folder / "models" / "dropout_model.pkl"

model = joblib.load(model_file)

patient = pd.DataFrame(
    [
        {
            "age": 70,
            "treatment_group": 1,
            "distance_km": 80,
            "missed_visits": 3,
            "adverse_events": 2,
        }
    ]
)

prediction = model.predict(patient)[0]
dropout_probability = model.predict_proba(patient)[0][1]

print(f"Predicted class: {prediction}")
print(f"Dropout probability: {dropout_probability:.1%}")

if prediction == 1:
    print("Prediction: patient may drop out")
else:
    print("Prediction: patient may remain in the study")