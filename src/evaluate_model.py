from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


project_folder = Path(__file__).resolve().parent.parent
data_file = project_folder / "data" / "patients.csv"
model_file = project_folder / "models" / "dropout_model.pkl"

patients = pd.read_csv(data_file)

patients["treatment_group"] = patients["treatment_group"].map(
    {"Placebo": 0, "Drug": 1}
)

feature_names = [
    "age",
    "treatment_group",
    "distance_km",
    "missed_visits",
    "adverse_events",
]

X = patients[feature_names]
y = patients["dropped_out"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

model = joblib.load(model_file)
predictions = model.predict(X_test)

matrix = confusion_matrix(y_test, predictions)
true_negative, false_positive, false_negative, true_positive = matrix.ravel()

print("Confusion matrix results:")
print(f"Correctly predicted remaining: {true_negative}")
print(f"Incorrectly predicted dropout: {false_positive}")
print(f"Missed actual dropouts: {false_negative}")
print(f"Correctly predicted dropouts: {true_positive}")

print()
print("Classification report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Remained", "Dropped out"],
    )
)