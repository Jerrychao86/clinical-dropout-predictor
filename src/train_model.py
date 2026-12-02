from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
baseline_accuracy = (y_test == 0).mean()

joblib.dump(model, model_file)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Model accuracy: {accuracy:.1%}")
print(f"Baseline accuracy: {baseline_accuracy:.1%}")
print(f"Saved model to: {model_file}")