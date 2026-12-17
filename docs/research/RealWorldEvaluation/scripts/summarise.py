"""Summarise the predictions made by evaluate.py."""
import pandas as pd

predictions = pd.read_csv("results/predictions.csv")

# Overall accuracy
summary = pd.DataFrame([{"clips": len(predictions),
                         "species": predictions["species"].nunique(),
                         "top1_percent": round(predictions["correct_top1"].mean() * 100, 1),
                         "top5_percent": round(predictions["correct_top5"].mean() * 100, 1)}])
summary.to_csv("results/summary.csv", index=False)

# Accuracy for each species
per_species = predictions.groupby("species").agg(
    clips=("correct_top1", "size"),
    top1_percent=("correct_top1", "mean"),
    top5_percent=("correct_top5", "mean")).reset_index()
per_species["top1_percent"] = (per_species["top1_percent"] * 100).round(1)
per_species["top5_percent"] = (per_species["top5_percent"] * 100).round(1)
per_species.to_csv("results/per_species.csv", index=False)

# The ten labels the model picks first most often
top_predictions = predictions["top1_label"].value_counts().head(10).reset_index()
top_predictions.columns = ["label", "clips"]
top_predictions["percent_of_clips"] = (top_predictions["clips"] / len(predictions) * 100).round(1)
top_predictions.to_csv("results/top_predictions.csv", index=False)

print("Accuracy (one guess from 123 labels by chance: 0.8%)")
print(summary.to_string(index=False))
print()
print("Most common first guesses")
print(top_predictions.to_string(index=False))
print()
print("Saved results/summary.csv, results/per_species.csv and results/top_predictions.csv")
