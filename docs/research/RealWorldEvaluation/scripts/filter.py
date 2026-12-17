"""Keep the GBIF observations from VIC that are identified to species."""
import csv
import os

import pandas as pd

GBIF_FILE = "data/0027786-261118162104854.csv"
COLUMNS = ["occurrenceID", "countryCode", "stateProvince", "taxonRank", "species"]

# QUOTE_NONE stops stray quote marks breaking rows, fun fact.
gbif = pd.read_csv(GBIF_FILE, sep="\t", quoting=csv.QUOTE_NONE, usecols=COLUMNS, dtype=str)
counts = [{"step": "GBIF export", "observations": len(gbif)}]

gbif = gbif[(gbif["countryCode"] == "AU") & (gbif["stateProvince"] == "Victoria")]
counts.append({"step": "In Victoria", "observations": len(gbif)})

# Subspecies are kept. GBIF gives their species in the species column.
gbif = gbif[gbif["taxonRank"].isin(["SPECIES", "SUBSPECIES"]) & gbif["species"].notna()]
counts.append({"step": "Identified to species", "observations": len(gbif)})

observations = pd.DataFrame({
    "obs_id": gbif["occurrenceID"].str.split("/").str[-1],
    "species": gbif["species"],
})
observations.to_csv("data/observations.csv", index=False)

os.makedirs("results", exist_ok=True)
pd.DataFrame(counts).to_csv("results/filter_counts.csv", index=False)

for row in counts:
    print(f"{row['step']}: {row['observations']}")
print(f"Species: {observations['species'].nunique()}")
print("Saved data/observations.csv and results/filter_counts.csv")
