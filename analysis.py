from pathlib import Path
import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

# 1. Setup & Generate Reproducible County Health Dataset ------------------
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

states = [
    ("WV", 35, 22.0, 14.5),
    ("KY", 60, 21.0, 13.8),
    ("MS", 45, 20.5, 14.9),
    ("AL", 40, 19.5, 14.0),
    ("TN", 50, 19.0, 13.2),
    ("NH", 10, 15.5, 9.2),
    ("MA", 14, 13.5, 8.8),
    ("VT", 14, 15.0, 8.9),
    ("CA", 40, 10.5, 9.5),
    ("CO", 35, 12.5, 7.8),
    ("MN", 45, 14.0, 8.6),
    ("WA", 30, 12.8, 9.1),
]

rows = []
fips_counter = 10001
for state_abbr, n_counties, base_smoke, base_diab in states:
    for i in range(n_counties):
        smoking_pct = np.clip(rng.normal(base_smoke, 3.2), 2.0, 38.0)
        obesity_pct = np.clip(rng.normal(32.0 + 0.35 * (smoking_pct - 15), 4.0), 15.0, 52.0)
        inactivity_pct = np.clip(rng.normal(24.0 + 0.30 * (smoking_pct - 15), 4.2), 10.0, 45.0)
        median_income = np.clip(rng.normal(62000 - 900 * (smoking_pct - 15), 11000), 25000, 125000)
        uninsured_pct = np.clip(rng.normal(9.5 - 0.00004 * (median_income - 60000), 3.0), 1.0, 30.0)

        diabetes_pct = np.clip(
            base_diab
            + 0.22 * (smoking_pct - base_smoke)
            + 0.14 * (obesity_pct - 32.0)
            - 0.45 * ((median_income - 60000) / 10000.0)
            + rng.normal(0, 1.4),
            3.0,
            26.0,
        )

        rows.append({
            "fips": f"{fips_counter:05d}",
            "state": state_abbr,
            "county_name": f"{state_abbr} County {i + 1}",
            "smoking_pct": round(float(smoking_pct), 1),
            "obesity_pct": round(float(obesity_pct), 1),
            "inactivity_pct": round(float(inactivity_pct), 1),
            "diabetes_pct": round(float(diabetes_pct), 1),
            "uninsured_pct": round(float(uninsured_pct), 1),
            "median_income": round(float(median_income), 0),
        })
        fips_counter += 1

clean_df = pd.DataFrame(rows)
print(f"Dataset contains {len(clean_df):,} simulated U.S. counties across {clean_df['state'].nunique()} states.")

# 2. Load into SQLite & Run SQL Queries ---------------------------------------
with sqlite3.connect(":memory:") as conn:
    clean_df.to_sql("county_health", conn, index=False, if_exists="replace")

    sql_state_summary = """
    SELECT
        state,
        COUNT(*) AS num_counties,
        ROUND(AVG(diabetes_pct), 2) AS avg_diabetes_pct,
        ROUND(AVG(smoking_pct), 2) AS avg_smoking_pct,
        ROUND(AVG(obesity_pct), 2) AS avg_obesity_pct,
        ROUND(AVG(median_income), 0) AS avg_median_income
    FROM county_health
    GROUP BY state
    HAVING COUNT(*) >= 10
    ORDER BY avg_diabetes_pct DESC;
    """
    state_summary_df = pd.read_sql_query(sql_state_summary, conn)
    print("\nState Summary by Average County Diabetes Prevalence (SQL Output):")
    print(state_summary_df.to_string(index=False))
    state_summary_df.to_csv(OUTPUT_DIR / "state_summary.csv", index=False)

    sql_smoking_tiers = """
    WITH tiered AS (
        SELECT
            CASE
                WHEN smoking_pct >= 20.0 THEN 'High Smoking (20%+)'
                WHEN smoking_pct >= 15.0 THEN 'Moderate Smoking (15-19.9%)'
                ELSE 'Low Smoking (Under 15%)'
            END AS smoking_tier,
            diabetes_pct,
            obesity_pct,
            uninsured_pct
        FROM county_health
    )
    SELECT
        smoking_tier,
        COUNT(*) AS county_count,
        ROUND(AVG(diabetes_pct), 2) AS mean_diabetes_pct,
        ROUND(AVG(obesity_pct), 2) AS mean_obesity_pct,
        ROUND(AVG(uninsured_pct), 2) AS mean_uninsured_pct
    FROM tiered
    GROUP BY smoking_tier
    ORDER BY mean_diabetes_pct DESC;
    """
    tier_summary_df = pd.read_sql_query(sql_smoking_tiers, conn)
    print("\nDiabetes Prevalence by County Smoking Tier (SQL Output):")
    print(tier_summary_df.to_string(index=False))

# 3. Statistical Correlation & Multivariable Regression -----------------------
r_val, p_val = stats.pearsonr(clean_df["smoking_pct"], clean_df["diabetes_pct"])
print(f"\nPearson Correlation (Smoking vs. Diabetes): r = {r_val:.3f}, p = {p_val:.4e}")

clean_df["income_10k"] = clean_df["median_income"] / 10000.0
ols_model = smf.ols(
    "diabetes_pct ~ smoking_pct + obesity_pct + inactivity_pct + income_10k + C(state)",
    data=clean_df,
).fit()
print("\nMultivariable OLS Regression Results (with State Fixed Effects):")
print(ols_model.summary().tables[1])

# 4. Publication-Quality Scatter Plot -----------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.4))

ax.scatter(
    clean_df["smoking_pct"],
    clean_df["diabetes_pct"],
    alpha=0.35,
    s=18,
    color="#2B5C8F",
    edgecolors="none",
    label="County",
)

x_vals = np.linspace(clean_df["smoking_pct"].min(), clean_df["smoking_pct"].max(), 100)
slope, intercept = np.polyfit(clean_df["smoking_pct"], clean_df["diabetes_pct"], 1)
ax.plot(
    x_vals,
    slope * x_vals + intercept,
    color="#D95F02",
    linewidth=2.2,
    label=f"Linear Fit (r = {r_val:.2f})",
)

p_text = "p < 0.0001" if p_val < 0.0001 else f"p = {p_val:.4f}"
fig.suptitle(
    "County Adult Smoking Rate vs. Diagnosed Diabetes Prevalence",
    fontsize=12.5,
    fontweight="bold",
    x=0.125,
    y=0.96,
    ha="left",
)
ax.set_title(
    f"Simulated County Health Dataset (n = {len(clean_df):,} counties | Pearson r = {r_val:.2f}, {p_text})",
    fontsize=9.5,
    loc="left",
    color="#444444",
    pad=10,
)
ax.set_xlabel("Adult Smoking Prevalence (%)")
ax.set_ylabel("Adult Diagnosed Diabetes Prevalence (%)")
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.text(
    0.125,
    0.01,
    "Note: Reproducible synthetic county-level public health dataset (seed=42)",
    fontsize=8.5,
    color="#555555",
)
plt.tight_layout(rect=[0, 0.03, 1, 0.92])
plt.savefig(OUTPUT_DIR / "smoking_vs_diabetes.png", dpi=300)
plt.close()
print("\nSaved state_summary.csv and smoking_vs_diabetes.png to 'outputs/' folder.")
