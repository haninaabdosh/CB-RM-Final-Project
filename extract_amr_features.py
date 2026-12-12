import csv
import os
import pandas as pd

genomes = ["1328432.3", "1328433.3"]

mutation_features = [
    "gyrA_S83L",
    "gyrA_D87N",
    "parC_S80I",
    "parC_E84V",
    "parE_I529L",
    "acrR_S30HfsTer59",
    "marR_V84WfsTer14"
]

rows = []

for genome_id in genomes:
    filepath = f"results/{genome_id}_amrfinder.tsv"

    detected = set()

    with open(filepath, newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        for record in reader:
            detected.add(record["Element symbol"])

    row = {"genome_id": genome_id}

    for feature in mutation_features:
        row[feature] = int(feature in detected)

    rows.append(row)

os.makedirs("processed_data", exist_ok=True)

df = pd.DataFrame(rows)
df.to_csv("processed_data/test_amr_features.csv", index=False)

print(df.to_string(index=False))
print("\nSaved: processed_data/test_amr_features.csv")
