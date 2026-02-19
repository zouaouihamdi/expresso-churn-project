import pandas as pd

df = pd.read_csv("Expresso_churn_dataset.csv")

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nData Info:")
print(df.info())

print("\nMissing values (top 20):")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\nTarget distribution (if CHURN exists):")
if "CHURN" in df.columns:
    print(df["CHURN"].value_counts(dropna=False))
