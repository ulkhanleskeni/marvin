import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.io as pio

# ==========================================
# 1. SETTINGS
# ==========================================
INPUT_FILE = "marvin_5200_cleaned.csv"
OUTPUT_DIR = "marvin_5200_visualizations"
CAPTION_FILE = "marvin_5200_visualizations_captions.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAIN_COLOR = "#2E86AB"
SECOND_COLOR = "#F18F01"
THIRD_COLOR = "#C73E1D"
PALETTE = [MAIN_COLOR, SECOND_COLOR, THIRD_COLOR, "#7B2CBF", "#2A9D8F", "#E76F51", "#8D99AE"]

sns.set_theme(style="whitegrid", palette=PALETTE)

# ==========================================
# 2. LOAD DATA
# ==========================================
df = pd.read_csv(INPUT_FILE)

possible_numeric_cols = [
    "record_id", "price_kzt", "total_pages",
    "price_per_page", "title_length", "title_word_count",
    "is_kazakh_or_russian"
]

for col in possible_numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

captions = []

def add_caption(chart_no, file_name, chart_type, title, caption):
    captions.append({
        "chart_no": chart_no,
        "file_name": file_name,
        "chart_type": chart_type,
        "title": title,
        "caption": caption
    })

chart_no = 1

top_language_price = None
top_genre_price = None
top_publisher_count = None
top_language_count = None
corr_matrix = None

if "language" in df.columns and "price_kzt" in df.columns:
    top_language_price = (
        df.groupby("language", dropna=False)["price_kzt"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

if "genre" in df.columns and "price_kzt" in df.columns:
    top_genre_price = (
        df.groupby("genre", dropna=False)["price_kzt"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

if "publisher" in df.columns:
    top_publisher_count = df["publisher"].value_counts(dropna=False).head(10)

if "language" in df.columns:
    top_language_count = df["language"].value_counts(dropna=False).head(10)

if len(numeric_cols) >= 2:
    corr_matrix = df[numeric_cols].corr(numeric_only=True)

# 1 Histogram
if "price_kzt" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.histplot(df["price_kzt"].dropna(), bins=30, kde=True, color=MAIN_COLOR)
    plt.title("Distribution of Book Prices")
    plt.xlabel("Price (KZT)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    file_name = "01_hist_price_distribution.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "histogram", "Distribution of Book Prices",
                "This histogram shows the overall distribution of book prices and highlights whether the dataset is skewed toward cheaper or more expensive books.")
    chart_no += 1

# 2 Box plot
if "price_kzt" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df["price_kzt"], color=SECOND_COLOR)
    plt.title("Box Plot of Book Prices")
    plt.xlabel("Price (KZT)")
    plt.tight_layout()
    file_name = "02_box_price.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "box_plot", "Box Plot of Book Prices",
                "This box plot shows the median, spread, and potential outliers in book prices.")
    chart_no += 1

# 3 Bar by language
if top_language_price is not None and len(top_language_price) > 0:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_language_price.values, y=top_language_price.index, palette=PALETTE)
    plt.title("Average Price by Language")
    plt.xlabel("Average Price (KZT)")
    plt.ylabel("Language")
    plt.tight_layout()
    file_name = "03_bar_avg_price_by_language.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "bar_chart", "Average Price by Language",
                "This chart compares average prices across language groups and helps identify language-based pricing differences.")
    chart_no += 1

# 4 Bar by genre
if top_genre_price is not None and len(top_genre_price) > 0:
    plt.figure(figsize=(11, 7))
    sns.barplot(x=top_genre_price.values, y=top_genre_price.index, palette=PALETTE)
    plt.title("Average Price by Genre")
    plt.xlabel("Average Price (KZT)")
    plt.ylabel("Genre")
    plt.tight_layout()
    file_name = "04_bar_avg_price_by_genre.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "bar_chart", "Average Price by Genre",
                "This chart shows which genres tend to be more expensive on average.")
    chart_no += 1

# 5 Scatter
if "total_pages" in df.columns and "price_kzt" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="total_pages", y="price_kzt", color=MAIN_COLOR, alpha=0.7)
    plt.title("Price vs Total Pages")
    plt.xlabel("Total Pages")
    plt.ylabel("Price (KZT)")
    plt.tight_layout()
    file_name = "05_scatter_price_vs_pages.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "scatter_plot", "Price vs Total Pages",
                "This scatter plot explores whether books with more pages tend to have higher prices.")
    chart_no += 1

# 6 Heatmap
if corr_matrix is not None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap of Numeric Variables")
    plt.tight_layout()
    file_name = "06_heatmap_correlation.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "heatmap", "Correlation Heatmap of Numeric Variables",
                "This heatmap shows how strongly numeric variables are related to each other.")
    chart_no += 1

# 7 Line chart
if top_publisher_count is not None and len(top_publisher_count) > 0:
    plt.figure(figsize=(11, 6))
    plt.plot(top_publisher_count.index.astype(str), top_publisher_count.values, marker="o", color=THIRD_COLOR)
    plt.title("Top 10 Publishers by Number of Books")
    plt.xlabel("Publisher")
    plt.ylabel("Number of Books")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    file_name = "07_line_top_publishers_count.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "line_chart", "Top 10 Publishers by Number of Books",
                "This line chart shows which publishers contribute the most titles to the dataset.")
    chart_no += 1

# 8 Pie chart
if "language" in df.columns:
    lang_counts = df["language"].value_counts(dropna=False).head(6)
    plt.figure(figsize=(8, 8))
    plt.pie(lang_counts.values, labels=lang_counts.index.astype(str), autopct="%1.1f%%", startangle=90, colors=PALETTE[:len(lang_counts)])
    plt.title("Share of Books by Language")
    plt.tight_layout()
    file_name = "08_pie_language_share.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "pie_chart", "Share of Books by Language",
                "This pie chart shows the composition of the catalog by language.")
    chart_no += 1

# 9 Violin plot
if "language" in df.columns and "price_kzt" in df.columns:
    top_langs = df["language"].value_counts().head(6).index
    temp = df[df["language"].isin(top_langs)].copy()
    if len(temp) > 0:
        plt.figure(figsize=(11, 6))
        sns.violinplot(data=temp, x="language", y="price_kzt", palette=PALETTE)
        plt.title("Price Distribution by Language")
        plt.xlabel("Language")
        plt.ylabel("Price (KZT)")
        plt.xticks(rotation=30)
        plt.tight_layout()
        file_name = "09_violin_price_by_language.png"
        plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
        plt.close()
        add_caption(chart_no, file_name, "violin_plot", "Price Distribution by Language",
                    "This violin plot compares the full distribution of prices across major language groups.")
        chart_no += 1

# 10 Additional bar chart instead of treemap
if top_language_count is not None and len(top_language_count) > 0:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_language_count.values, y=top_language_count.index, palette=PALETTE)
    plt.title("Top Languages by Number of Books")
    plt.xlabel("Number of Books")
    plt.ylabel("Language")
    plt.tight_layout()
    file_name = "10_bar_top_languages_count.png"
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
    plt.close()
    add_caption(chart_no, file_name, "bar_chart", "Top Languages by Number of Books",
                "This chart shows which languages dominate the dataset in terms of book count.")
    chart_no += 1

# 11 Interactive scatter
if {"total_pages", "price_kzt", "price_per_page"}.issubset(df.columns):
    color_col = "language" if "language" in df.columns else None
    hover_cols = [c for c in ["title", "genre", "publisher"] if c in df.columns]
    fig = px.scatter(
        df,
        x="total_pages",
        y="price_kzt",
        color=color_col,
        size="price_per_page",
        hover_data=hover_cols,
        title="Interactive Multi-variable Scatter: Pages vs Price",
        labels={"total_pages": "Total Pages", "price_kzt": "Price (KZT)", "price_per_page": "Price per Page"},
        color_discrete_sequence=PALETTE
    )
    file_name = "11_interactive_scatter_pages_price.html"
    pio.write_html(fig, os.path.join(OUTPUT_DIR, file_name), auto_open=False)
    add_caption(chart_no, file_name, "interactive_scatter_plot", "Interactive Multi-variable Scatter: Pages vs Price",
                "This interactive scatter plot combines pages, price, language, and price-per-page in one view.")
    chart_no += 1

# 12 Interactive bar
if top_genre_price is not None and len(top_genre_price) > 0:
    temp = top_genre_price.reset_index()
    temp.columns = ["genre", "avg_price"]
    fig = px.bar(
        temp,
        x="genre",
        y="avg_price",
        title="Interactive Average Price by Genre",
        labels={"genre": "Genre", "avg_price": "Average Price (KZT)"},
        color="avg_price",
        color_continuous_scale="Blues"
    )
    file_name = "12_interactive_bar_genre_price.html"
    pio.write_html(fig, os.path.join(OUTPUT_DIR, file_name), auto_open=False)
    add_caption(chart_no, file_name, "interactive_bar_chart", "Interactive Average Price by Genre",
                "This interactive chart allows a more detailed comparison of average genre prices.")
    chart_no += 1

# 13 Interactive box
if "language" in df.columns and "price_kzt" in df.columns:
    top_langs = df["language"].value_counts().head(8).index
    temp = df[df["language"].isin(top_langs)].copy()
    if len(temp) > 0:
        fig = px.box(
            temp,
            x="language",
            y="price_kzt",
            color="language",
            title="Interactive Box Plot of Prices by Language",
            labels={"language": "Language", "price_kzt": "Price (KZT)"},
            color_discrete_sequence=PALETTE
        )
        file_name = "13_interactive_box_language_price.html"
        pio.write_html(fig, os.path.join(OUTPUT_DIR, file_name), auto_open=False)
        add_caption(chart_no, file_name, "interactive_box_plot", "Interactive Box Plot of Prices by Language",
                    "This interactive box plot compares median prices, spread, and outliers across languages.")
        chart_no += 1

# 14 Dashboard
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

if "price_kzt" in df.columns:
    sns.histplot(df["price_kzt"].dropna(), bins=25, kde=True, color=MAIN_COLOR, ax=axes[0, 0])
    axes[0, 0].set_title("Price Distribution")
    axes[0, 0].set_xlabel("Price (KZT)")
    axes[0, 0].set_ylabel("Frequency")

if top_language_price is not None and len(top_language_price) > 0:
    sns.barplot(x=top_language_price.values, y=top_language_price.index, palette=PALETTE, ax=axes[0, 1])
    axes[0, 1].set_title("Avg Price by Language")
    axes[0, 1].set_xlabel("Average Price (KZT)")
    axes[0, 1].set_ylabel("Language")

if "total_pages" in df.columns and "price_kzt" in df.columns:
    sns.scatterplot(data=df, x="total_pages", y="price_kzt", color=THIRD_COLOR, alpha=0.6, ax=axes[1, 0])
    axes[1, 0].set_title("Pages vs Price")
    axes[1, 0].set_xlabel("Total Pages")
    axes[1, 0].set_ylabel("Price (KZT)")

if corr_matrix is not None:
    sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5, ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Matrix")

plt.suptitle("Dashboard Summary of Marvin Book Dataset", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.97])
file_name = "14_dashboard_summary.png"
plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300, bbox_inches="tight")
plt.close()

add_caption(chart_no, file_name, "dashboard", "Dashboard Summary of Marvin Book Dataset",
            "This dashboard combines four important charts into one summary page.")
chart_no += 1

captions_df = pd.DataFrame(captions)
captions_df.to_csv(CAPTION_FILE, index=False, encoding="utf-8-sig")

print("Visualization phase completed successfully.")
print(f"Charts saved in folder: {OUTPUT_DIR}")
print(f"Captions saved in file: {CAPTION_FILE}")
print(f"Total charts created: {len(captions_df)}")