import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================
file_path = "marvin_5200_cleaned.csv"
df = pd.read_csv(file_path)

print("Dataset loaded successfully.")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ==========================================
# 2. FIX DATA TYPES SAFELY
# ==========================================
# Convert common numeric columns if they exist
possible_numeric_cols = [
    "record_id", "price_kzt", "total_pages",
    "price_per_page", "title_length", "title_word_count",
    "is_kazakh_or_russian"
]

for col in possible_numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Identify columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

# Container for ALL results in ONE CSV
all_results = []

def add_result(section, analysis, variable="", subgroup="", metric="", value="", note=""):
    all_results.append({
        "section": section,
        "analysis": analysis,
        "variable": variable,
        "subgroup": subgroup,
        "metric": metric,
        "value": value,
        "note": note
    })

# ==========================================
# 3. BASIC DATASET INFO
# ==========================================
add_result("dataset_info", "overview", metric="rows", value=df.shape[0])
add_result("dataset_info", "overview", metric="columns", value=df.shape[1])
add_result("dataset_info", "overview", metric="numeric_columns_count", value=len(numeric_cols))
add_result("dataset_info", "overview", metric="categorical_columns_count", value=len(categorical_cols))

# ==========================================
# 4. DESCRIPTIVE STATISTICS
# ==========================================
for col in numeric_cols:
    series = df[col].dropna()
    if len(series) == 0:
        continue

    mode_val = series.mode()
    mode_val = mode_val.iloc[0] if not mode_val.empty else np.nan

    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="count", value=series.count())
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="mean", value=round(series.mean(), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="median", value=round(series.median(), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="mode", value=round(mode_val, 4) if pd.notna(mode_val) else "")
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="std", value=round(series.std(), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="variance", value=round(series.var(), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="min", value=round(series.min(), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="q1_25%", value=round(series.quantile(0.25), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="q2_50%", value=round(series.quantile(0.50), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="q3_75%", value=round(series.quantile(0.75), 4))
    add_result("descriptive_statistics", "numeric_summary", variable=col, metric="max", value=round(series.max(), 4))

# ==========================================
# 5. DISTRIBUTION ANALYSIS
# ==========================================
for col in numeric_cols:
    series = df[col].dropna()
    if len(series) == 0:
        continue

    skew_val = series.skew()

    if skew_val > 1:
        shape = "highly right-skewed"
    elif skew_val > 0.5:
        shape = "moderately right-skewed"
    elif skew_val < -1:
        shape = "highly left-skewed"
    elif skew_val < -0.5:
        shape = "moderately left-skewed"
    else:
        shape = "approximately symmetric"

    add_result("distribution_analysis", "distribution_shape", variable=col, metric="skewness", value=round(skew_val, 4))
    add_result("distribution_analysis", "distribution_shape", variable=col, metric="shape", value=shape)

    # Histogram-style bin summary without saving images
    try:
        counts, bin_edges = np.histogram(series, bins=10)
        for i in range(len(counts)):
            bin_label = f"{round(bin_edges[i],2)} to {round(bin_edges[i+1],2)}"
            add_result(
                "distribution_analysis",
                "histogram_bins",
                variable=col,
                subgroup=bin_label,
                metric="frequency",
                value=int(counts[i])
            )
    except Exception as e:
        add_result("distribution_analysis", "histogram_bins", variable=col, metric="error", value=str(e))

# ==========================================
# 6. CORRELATION ANALYSIS
# ==========================================
if len(numeric_cols) >= 2:
    corr_matrix = df[numeric_cols].corr(numeric_only=True)

    for row_var in corr_matrix.index:
        for col_var in corr_matrix.columns:
            add_result(
                "correlation_analysis",
                "correlation_matrix",
                variable=row_var,
                subgroup=col_var,
                metric="correlation",
                value=round(corr_matrix.loc[row_var, col_var], 4)
            )

    # Strongest unique correlations only
    corr_pairs = corr_matrix.unstack().reset_index()
    corr_pairs.columns = ["var1", "var2", "correlation"]
    corr_pairs = corr_pairs[corr_pairs["var1"] != corr_pairs["var2"]].copy()
    corr_pairs["pair_key"] = corr_pairs.apply(lambda x: "_".join(sorted([x["var1"], x["var2"]])), axis=1)
    corr_pairs = corr_pairs.drop_duplicates(subset="pair_key").drop(columns="pair_key")
    corr_pairs["abs_corr"] = corr_pairs["correlation"].abs()
    corr_pairs = corr_pairs.sort_values("abs_corr", ascending=False)

    top_corr = corr_pairs.head(10)
    for _, row in top_corr.iterrows():
        add_result(
            "correlation_analysis",
            "strongest_pairs",
            variable=row["var1"],
            subgroup=row["var2"],
            metric="correlation",
            value=round(row["correlation"], 4)
        )
else:
    add_result("correlation_analysis", "correlation_matrix", metric="status", value="Not enough numeric columns")

# ==========================================
# 7. GROUP-BY ANALYSIS
# ==========================================
def safe_groupby_mean(group_col, value_col, analysis_name):
    if group_col in df.columns and value_col in df.columns:
        grouped = (
            df.groupby(group_col, dropna=False)[value_col]
            .agg(["count", "mean", "median", "min", "max"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )

        for _, row in grouped.iterrows():
            subgroup_val = str(row[group_col])
            add_result("groupby_analysis", analysis_name, variable=value_col, subgroup=subgroup_val, metric="count", value=row["count"])
            add_result("groupby_analysis", analysis_name, variable=value_col, subgroup=subgroup_val, metric="mean", value=round(row["mean"], 4))
            add_result("groupby_analysis", analysis_name, variable=value_col, subgroup=subgroup_val, metric="median", value=round(row["median"], 4))
            add_result("groupby_analysis", analysis_name, variable=value_col, subgroup=subgroup_val, metric="min", value=round(row["min"], 4))
            add_result("groupby_analysis", analysis_name, variable=value_col, subgroup=subgroup_val, metric="max", value=round(row["max"], 4))

safe_groupby_mean("language", "price_kzt", "price_by_language")
safe_groupby_mean("genre", "price_kzt", "price_by_genre")
safe_groupby_mean("language", "total_pages", "pages_by_language")
safe_groupby_mean("publisher", "price_per_page", "price_per_page_by_publisher")

# ==========================================
# 8. TOP-N AND BOTTOM-N ANALYSIS
# ==========================================
def save_top_bottom(metric_col, n=10):
    if metric_col in df.columns:
        temp = df.copy()

        selected_cols = [c for c in ["title", "price_kzt", "language", "genre", "publisher", "total_pages", "price_per_page"] if c in temp.columns]

        top_n = temp.sort_values(metric_col, ascending=False).head(n)
        bottom_n = temp.sort_values(metric_col, ascending=True).head(n)

        rank = 1
        for _, row in top_n.iterrows():
            note_parts = []
            for c in selected_cols:
                note_parts.append(f"{c}={row[c]}")
            add_result("top_bottom_analysis", f"top_{n}", variable=metric_col, subgroup=f"rank_{rank}", metric="record", value=row[metric_col], note=" | ".join(note_parts))
            rank += 1

        rank = 1
        for _, row in bottom_n.iterrows():
            note_parts = []
            for c in selected_cols:
                note_parts.append(f"{c}={row[c]}")
            add_result("top_bottom_analysis", f"bottom_{n}", variable=metric_col, subgroup=f"rank_{rank}", metric="record", value=row[metric_col], note=" | ".join(note_parts))
            rank += 1

save_top_bottom("price_kzt", 10)
save_top_bottom("price_per_page", 10)

# ==========================================
# 9. HYPOTHESIS TESTING
# ==========================================
# Hypothesis 1
if "total_pages" in df.columns and "price_kzt" in df.columns:
    corr_val = df["total_pages"].corr(df["price_kzt"])
    if pd.notna(corr_val):
        conclusion = "Supported" if corr_val > 0.30 else "Weak or not supported"
        add_result(
            "hypothesis_testing",
            "hypothesis_1",
            metric="statement",
            value="Books with more pages tend to be more expensive."
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_1",
            metric="test_result",
            value=round(corr_val, 4),
            note="Pearson correlation between total_pages and price_kzt"
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_1",
            metric="conclusion",
            value=conclusion
        )

# Hypothesis 2
if "is_kazakh_or_russian" in df.columns and "price_kzt" in df.columns:
    grp = df.groupby("is_kazakh_or_russian")["price_kzt"].mean()
    if len(grp) == 2:
        diff = grp.get(1, np.nan) - grp.get(0, np.nan)
        conclusion = "Supported" if pd.notna(diff) and abs(diff) > 200 else "Difference is small"
        add_result(
            "hypothesis_testing",
            "hypothesis_2",
            metric="statement",
            value="Kazakh/Russian books have different average prices compared to books in other languages."
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_2",
            metric="mean_price_difference",
            value=round(diff, 4) if pd.notna(diff) else ""
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_2",
            metric="conclusion",
            value=conclusion
        )

# Hypothesis 3
if "genre" in df.columns and "price_kzt" in df.columns:
    genre_means = df.groupby("genre")["price_kzt"].mean().dropna()
    if len(genre_means) > 1:
        spread = genre_means.max() - genre_means.min()
        conclusion = "Supported" if spread > 1000 else "Weak difference"
        add_result(
            "hypothesis_testing",
            "hypothesis_3",
            metric="statement",
            value="Some genres are systematically more expensive than others."
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_3",
            metric="genre_mean_price_spread",
            value=round(spread, 4)
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_3",
            metric="conclusion",
            value=conclusion
        )

# Optional Hypothesis 4
if "title_length" in df.columns and "total_pages" in df.columns:
    corr_val = df["title_length"].corr(df["total_pages"])
    if pd.notna(corr_val):
        conclusion = "Supported" if abs(corr_val) > 0.20 else "Not supported"
        add_result(
            "hypothesis_testing",
            "hypothesis_4",
            metric="statement",
            value="Books with longer titles tend to have more pages."
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_4",
            metric="test_result",
            value=round(corr_val, 4),
            note="Pearson correlation between title_length and total_pages"
        )
        add_result(
            "hypothesis_testing",
            "hypothesis_4",
            metric="conclusion",
            value=conclusion
        )

# ==========================================
# 10. TIME-BASED ANALYSIS
# ==========================================
date_cols = [col for col in df.columns if ("date" in col.lower()) or ("time" in col.lower())]

if date_cols:
    for col in date_cols:
        temp = df.copy()
        temp[col] = pd.to_datetime(temp[col], errors="coerce")
        temp = temp.dropna(subset=[col])

        if len(temp) > 0:
            monthly_counts = temp.groupby(temp[col].dt.to_period("M")).size().reset_index(name="count")
            for _, row in monthly_counts.iterrows():
                add_result(
                    "time_based_analysis",
                    "monthly_counts",
                    variable=col,
                    subgroup=str(row[col]),
                    metric="count",
                    value=row["count"]
                )
        else:
            add_result("time_based_analysis", "monthly_counts", variable=col, metric="status", value="No valid datetime values")
else:
    add_result(
        "time_based_analysis",
        "not_applicable",
        metric="status",
        value="No temporal/date column found in the dataset"
    )

# ==========================================
# 11. SAVE EVERYTHING TO ONE CSV
# ==========================================
results_df = pd.DataFrame(all_results)
results_df.to_csv("marvin_5200_eda_all_results.csv", index=False, encoding="utf-8-sig")

print("\nEDA completed successfully.")
print("All results saved into one file:")
print("marvin_5200_eda_all_results.csv")