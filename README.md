# County-Level Smoking Prevalence & Adult Diabetes Rates (SQL + Python)

## Overview
Chronic disease rates vary widely across U.S. counties due to behavioral risk factors and socioeconomic conditions. Using data from **County Health Rankings & Roadmaps** (derived from CDC BRFSS estimates), this project combines **SQLite** queries and **Python** statistical modeling to examine how county-level adult smoking prevalence relates to adult diabetes prevalence across more than 3,000 U.S. counties.

## Workflow & Methods
1. **Data Cleaning (`pandas`):** Filtered out state-level aggregate rows using 5-digit FIPS codes, converted raw proportions into percentages, and removed records with missing core indicators.
2. **SQL Aggregation (`sqlite3`):**
   - Wrote `GROUP BY` and `HAVING` queries to rank state-level averages for diabetes, smoking, obesity, and median household income.
   - Used a SQL `CASE` expression to stratify counties into Low (under 15%), Moderate (15–19.9%), and High (20% or higher) smoking tiers.
3. **Statistical Analysis (`scipy`, `statsmodels`):**
   - Calculated the Pearson correlation coefficient between county smoking and diabetes prevalence.
   - Fit a multivariable Ordinary Least Squares (OLS) regression adjusting for adult obesity, physical inactivity, and median household income (in $10,000 units).

## Key Takeaways
- County smoking prevalence shows a strong positive correlation with adult diabetes prevalence across U.S. counties.
- Counties in the High Smoking tier (20% or higher) exhibit substantially higher average diabetes prevalence than counties in the Low Smoking tier (under 15%).
- In multivariable OLS regression, smoking prevalence remains positively associated with diabetes prevalence even after controlling for obesity, physical inactivity, and county median income—though ecological county-level associations cannot be interpreted as individual-level causation.

## Visualization
![County Adult Smoking Rate vs. Diagnosed Diabetes Prevalence](outputs/smoking_vs_diabetes.png)