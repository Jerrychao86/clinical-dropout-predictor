from pathlib import Path

import pandas as pd


project_folder = Path(__file__).resolve().parent.parent
data_file = project_folder / "data" / "patients.csv"

patients = pd.read_csv(data_file)

total_patients = len(patients)
dropout_count = int(patients["dropped_out"].sum())
dropout_rate = patients["dropped_out"].mean() * 100

print("First five records:")
print(patients.head())

print()
print(f"Number of patients: {total_patients}")
print(f"Number who dropped out: {dropout_count}")
print(f"Dropout rate: {dropout_rate:.1f}%")

print()
print("Missing values in each column:")
print(patients.isna().sum())