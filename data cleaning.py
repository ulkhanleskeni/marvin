import pandas as pd
import numpy as np
import re

# 1. LOAD DATA
file_path = "marvin_5200_final.csv"
df = pd.read_csv(file_path)

df_before = df.copy()

print("Initial shape:", df.shape)

# 2. STANDARDIZE COLUMN NAMES
df.columns = (
    df.columns.str.strip()
              .str.lower()
              .str.replace(" ", "_")
              .str.replace(r"[^\w]", "", regex=True)
)

print("\nStandardized columns:")
print(df.columns.tolist())

# 3. TEXT NORMALIZATION
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype("string").str.strip()
    df[col] = df[col].str.replace(r"\s+", " ", regex=True)

missing_like = ["", "nan", "none", "null", "n/a", "na", "-", "--"]
for col in df.columns:
    df[col] = df[col].replace(missing_like, np.nan)

# lowercase for text columns
for col in ["title", "language", "genre", "publisher"]:
    if col in df.columns:
        df[col] = df[col].astype("string").str.lower().str.strip()

# 4. REMOVE DUPLICATES
full_dups_before = df.duplicated().sum()
df = df.drop_duplicates()

if "record_id" in df.columns:
    subset_dups_before = df.duplicated(subset=["record_id"]).sum()
    df = df.drop_duplicates(subset=["record_id"], keep="first")
elif "source_url" in df.columns:
    subset_dups_before = df.duplicated(subset=["source_url"]).sum()
    df = df.drop_duplicates(subset=["source_url"], keep="first")
else:
    subset_cols = [c for c in ["title", "price_kzt", "isbn", "publisher"] if c in df.columns]
    subset_dups_before = df.duplicated(subset=subset_cols).sum() if subset_cols else 0
    if subset_cols:
        df = df.drop_duplicates(subset=subset_cols, keep="first")

# 5. CLEAN NUMERIC COLUMNS
def extract_number(value):
    if pd.isna(value):
        return np.nan
    value = str(value).replace(",", "").replace(" ", "")
    match = re.findall(r"[-+]?\d*\.?\d+", value)
    if match:
        return float(match[0])
    return np.nan

for col in ["price_kzt", "total_pages"]:
    if col in df.columns:
        df[col] = df[col].apply(extract_number)

# 6. HANDLE MISSING VALUES
missing_summary_before = df.isna().sum()

essential_cols = [c for c in ["title", "price_kzt"] if c in df.columns]
if essential_cols:
    df = df.dropna(subset=essential_cols)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    if df[col].isna().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
for col in text_cols:
    if df[col].isna().sum() > 0:
        df[col] = df[col].fillna("unknown")

# 7. OUTLIER HANDLING
outlier_report = {}

if "price_kzt" in df.columns:
    q1 = df["price_kzt"].quantile(0.25)
    q3 = df["price_kzt"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers_price = ((df["price_kzt"] < lower) | (df["price_kzt"] > upper)).sum()
    outlier_report["price_kzt_outliers"] = int(outliers_price)

    df["price_kzt"] = df["price_kzt"].clip(lower, upper)

if "total_pages" in df.columns:
    q1 = df["total_pages"].quantile(0.25)
    q3 = df["total_pages"].quantile(0.75)
    iqr = q3 - q1
    lower = max(1, q1 - 1.5 * iqr)
    upper = q3 + 1.5 * iqr

    outliers_pages = ((df["total_pages"] < lower) | (df["total_pages"] > upper)).sum()
    outlier_report["total_pages_outliers"] = int(outliers_pages)

    df["total_pages"] = df["total_pages"].clip(lower, upper)

# 8. FEATURE ENGINEERING
if "price_kzt" in df.columns and "total_pages" in df.columns:
    df["price_per_page"] = (df["price_kzt"] / df["total_pages"]).round(2)

if "price_kzt" in df.columns:
    df["price_bucket"] = pd.cut(
        df["price_kzt"],
        bins=[-np.inf, 3000, 7000, 15000, np.inf],
        labels=["low", "medium", "high", "premium"]
    )

if "title" in df.columns:
    df["title_length"] = df["title"].astype("string").str.len()
    df["title_word_count"] = df["title"].astype("string").str.split().str.len()

if "language" in df.columns:
    df["is_kazakh_or_russian"] = df["language"].isin(["kazakh", "russian"]).astype(int)

# 9. BEFORE / AFTER COMPARISON
comparison = pd.DataFrame({
    "Metric": [
        "Rows",
        "Columns",
        "Missing values total",
        "Full duplicate rows",
        "Subset duplicate rows removed"
    ],
    "Before": [
        df_before.shape[0],
        df_before.shape[1],
        df_before.isna().sum().sum(),
        df_before.duplicated().sum(),
        "Not checked yet"
    ],
    "After": [
        df.shape[0],
        df.shape[1],
        df.isna().sum().sum(),
        df.duplicated().sum(),
        subset_dups_before
    ]
})

print("\n=== BEFORE / AFTER COMPARISON ===")
print(comparison)

print("\n=== MISSING VALUES BEFORE CLEANING ===")
print(missing_summary_before[missing_summary_before > 0].sort_values(ascending=False))

print("\n=== OUTLIER REPORT ===")
print(outlier_report)

print("\nFinal shape:", df.shape)

# 10. EXPORT
df.to_csv("marvin_5200_cleaned.csv", index=False)
comparison.to_csv("marvin_5200_before_after_comparison.csv", index=False)

print("\nFiles saved:")
print("- marvin_5200_cleaned.csv")
print("- marvin_5200_before_after_comparison.csv")