import pandas as pd
import numpy as np

# تحميل البيانات
df = pd.read_csv("Expresso_churn_dataset.csv")

print("Initial shape:", df.shape)

# حذف user_id لأنه لا يفيد في التنبؤ
df = df.drop(columns=["user_id"])

# تحويل TENURE إلى رقم (إذا كان يحتوي على نص)
df["TENURE"] = df["TENURE"].str.extract(r'(\d+)').astype(float)

# تعويض القيم المفقودة الرقمية بـ 0
num_cols = df.select_dtypes(include=["float64", "int64"]).columns

df[num_cols] = df[num_cols].fillna(0)

# تعويض القيم المفقودة النصية بكلمة Unknown
cat_cols = df.select_dtypes(include=["object"]).columns
df[cat_cols] = df[cat_cols].fillna("Unknown")

# حذف التكرارات إن وجدت
df = df.drop_duplicates()

print("After cleaning:", df.shape)

# حفظ البيانات المنظفة
df.to_csv("cleaned_data.csv", index=False)

print("Cleaned data saved.")
