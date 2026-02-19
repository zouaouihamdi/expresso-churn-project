import pandas as pd
import numpy as np

df = pd.read_csv("Expresso_churn_dataset.csv")

print("Initial shape:", df.shape)

df = df.drop(columns=["user_id"])

df["TENURE"] = df["TENURE"].str.extract(r'(\d+)').astype(float)

num_cols = df.select_dtypes(include=["float64", "int64"]).columns

df[num_cols] = df[num_cols].fillna(0)

cat_cols = df.select_dtypes(include=["object"]).columns
df[cat_cols] = df[cat_cols].fillna("Unknown")

df = df.drop_duplicates()

print("After cleaning:", df.shape)

df.to_csv("cleaned_data.csv", index=False)

print("Cleaned data saved.")
