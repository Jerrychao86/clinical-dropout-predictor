import csv
import random
from pathlib import Path


random.seed(42)

project_folder = Path(__file__).resolve().parent.parent
output_file = project_folder / "data" / "patients.csv"

number_of_patients = 500

with output_file.open("w", newline="", encoding="utf-8") as file:
    column_names = [
        "patient_id",
        "age",
        "treatment_group",
        "distance_km",
        "missed_visits",
        "adverse_events",
        "dropped_out",
    ]

    writer = csv.DictWriter(file, fieldnames=column_names)
    writer.writeheader()

    for patient_number in range(1, number_of_patients + 1):
        age = random.randint(18, 85)
        treatment_group = random.choice(["Drug", "Placebo"])
        distance_km = round(random.uniform(1, 100), 1)

        missed_visits = random.choices(
            [0, 1, 2, 3, 4],
            weights=[55, 25, 12, 6, 2],
        )[0]

        adverse_events = random.choices(
            [0, 1, 2, 3],
            weights=[50, 30, 15, 5],
        )[0]

        dropout_probability = (
            0.05
            + 0.12 * missed_visits
            + 0.004 * distance_km
            + 0.06 * adverse_events
        )

        dropout_probability = min(dropout_probability, 0.90)

        dropped_out = int(random.random() < dropout_probability)

        writer.writerow(
            {
                "patient_id": f"P{patient_number:04d}",
                "age": age,
                "treatment_group": treatment_group,
                "distance_km": distance_km,
                "missed_visits": missed_visits,
                "adverse_events": adverse_events,
                "dropped_out": dropped_out,
            }
        )

print(f"Created {number_of_patients} fictional patient records.")
print(f"Saved dataset to: {output_file}")