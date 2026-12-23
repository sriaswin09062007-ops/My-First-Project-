"""
Student Performance - ML Beginner Project
Clean, explore and prepare a Student Performance dataset.

Steps:
1. Load and inspect the raw data
2. Remove duplicates, fix inconsistent text
3. Fill missing values (median / mode)
4. Detect and cap outliers (IQR rule)
5. Exploratory Data Analysis (EDA)
6. Feature Engineering (creation, encoding, scaling, selection)

Output: students_ready.csv (200 rows x 9 columns), ready for ML modelling.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    # ---- Step 1: Load and inspect ----
    df = pd.read_csv("students_raw.csv")
    print("Raw shape:", df.shape)
    print(df.head())
    print("\nMissing values:\n", df.isna().sum())

    # ---- Step 2: Duplicates and inconsistent text ----
    print("\nDuplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df["gender"] = (
        df["gender"].astype(str).str.strip().str.lower()
        .map({"m": "Male", "male": "Male", "f": "Female", "female": "Female"})
    )
    df["city"] = df["city"].str.strip().str.title()
    print("Shape after cleaning:", df.shape)
    print(df["gender"].value_counts())
    print(df["city"].value_counts(dropna=False))

    # ---- Step 3: Missing values ----
    print("\nMissing %:\n", (df.isna().sum() / len(df) * 100).round(2))
    for col in ["study_hours", "attendance_pct", "previous_score"]:
        df[col] = df[col].fillna(df[col].median())
    df["city"] = df["city"].fillna(df["city"].mode()[0])
    print("Total missing now:", df.isna().sum().sum())

    # ---- Step 4: Outliers in study_hours (IQR rule) ----
    plt.figure(figsize=(8, 3))
    plt.boxplot(df["study_hours"], vert=False)
    plt.xlabel("Study hours per day")
    plt.title("Box plot of study_hours (before capping)")
    plt.tight_layout()
    plt.savefig("boxplot_before.png")
    plt.close()

    q1 = df["study_hours"].quantile(0.25)
    q3 = df["study_hours"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    print(f"\nQ1={q1:.2f}, Q3={q3:.2f}, limits=({lower:.2f}, {upper:.2f})")
    outliers = df[(df["study_hours"] < lower) | (df["study_hours"] > upper)]
    print(f"{len(outliers)} outlier rows:\n", outliers[["student_id", "study_hours"]])

    df["study_hours"] = df["study_hours"].clip(lower=lower, upper=upper)

    # ---- Step 5: EDA ----
    print("\nSummary statistics:\n", df.describe().round(2))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat,
                       ["study_hours", "attendance_pct", "previous_score", "final_score"]):
        ax.hist(df[col], bins=15, edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("Number of students")
    plt.tight_layout()
    plt.savefig("histograms.png")
    plt.close()

    print("\nAverage final score by internet:\n",
          df.groupby("internet")["final_score"].mean().round(2))
    print("\nAverage final score by gender:\n",
          df.groupby("gender")["final_score"].mean().round(2))

    corr = df.corr(numeric_only=True)
    print("\nCorrelation with final_score:\n",
          corr["final_score"].sort_values(ascending=False).round(3))

    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="left")
    plt.yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Correlation heat-map")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["study_hours"], df["final_score"], alpha=0.6)
    m, b = np.polyfit(df["study_hours"], df["final_score"], 1)
    x = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
    plt.plot(x, m * x + b, color="red", label="Trend line")
    plt.xlabel("Study hours per day")
    plt.ylabel("Final score")
    plt.title("Study hours vs Final score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("scatter_study_vs_final.png")
    plt.close()

    # Insights:
    # 1. study_hours has the strongest correlation with final_score (~0.58),
    #    then previous_score (~0.45) and attendance_pct (~0.28).
    # 2. Students with internet average ~73.4 marks vs ~69.7 without.
    # 3. Age barely matters (correlation ~-0.06).

    # ---- Step 6: Feature Engineering ----
    df["engagement"] = df["study_hours"] * df["attendance_pct"] / 100
    df["result"] = (df["final_score"] >= 50).astype(int)  # 1 = pass, 0 = fail

    df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
    df["internet"] = df["internet"].map({"No": 0, "Yes": 1})
    df = pd.get_dummies(df, columns=["city"], drop_first=True, dtype=int)

    scale_cols = ["age", "study_hours", "attendance_pct", "previous_score", "engagement"]
    for col in scale_cols:
        df[col] = (df[col] - df[col].mean()) / df[col].std()

    feature_corr = df.drop(columns=["student_id"]).corr()["final_score"].drop("final_score")
    feature_corr = feature_corr.reindex(
        feature_corr.abs().sort_values(ascending=False).index)
    print("\nFeature correlation with final_score:\n", feature_corr.round(3))

    plt.figure(figsize=(8, 5))
    colors = ["green" if abs(v) > 0.10 else "grey" for v in feature_corr]
    plt.barh(feature_corr.index[::-1], feature_corr.values[::-1], color=colors[::-1])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Correlation with final_score")
    plt.title("Feature correlation with final_score (green = kept)")
    plt.tight_layout()
    plt.savefig("feature_correlation.png")
    plt.close()

    selected = [c for c in feature_corr.index if abs(feature_corr[c]) > 0.10]
    students_ready = df[selected + ["final_score"]]
    students_ready.to_csv("students_ready.csv", index=False)
    print("\nSaved students_ready.csv with shape:", students_ready.shape)
    print(students_ready.head())


if __name__ == "__main__":
    main()
