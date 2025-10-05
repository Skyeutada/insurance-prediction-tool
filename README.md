# Predicting Insurance Charges Using Linear Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-yellowgreen)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.3%2B-green)](https://pandas.pydata.org/)

## Overview

This repository contains a complete Jupyter Notebook for a data science project focused on predicting health insurance charges using linear regression. Drawing from a real-world-inspired dataset of over 1,300 policyholders, the project demonstrates end-to-end machine learning: from wrangling messy data to building an interpretable model that helps insurers set fairer premiums and identify key risk factors like smoking and age.

The model achieves an R² score of **0.79** on log-transformed charges, explaining nearly 80% of cost variance with low error rates—proving simple techniques can deliver big insights for risk management and pricing optimization.

## Project Objectives

- Clean and preprocess a "dirty" dataset with inconsistencies, negatives, and missing values.
- Perform exploratory data analysis (EDA) to uncover patterns in demographics and costs.
- Engineer features to enhance predictive power (e.g., interactions, binning, transformations).
- Train and evaluate a linear regression model for premium forecasting.
- Extract actionable insights, such as smoking's outsized impact (240%+ cost spike).

This aligns with insurer needs: Smarter tools for spotting high-risk groups, tailoring wellness incentives, and reducing claims through data-driven decisions.

## Dataset

- **Source**: Synthetic insurance data mimicking real beneficiary records (inspired by Kaggle's Medical Cost dataset).
- **Size**: 1,338 rows × 7 columns.
- **Features**:
  - `age`: Age in years (18–64).
  - `sex`: Gender (male/female, with inconsistencies to clean).
  - `bmi`: Body Mass Index (float, ~15–53).
  - `children`: Number of dependents (0–5, including negatives to fix).
  - `smoker`: Smoking status (yes/no).
  - `region`: U.S. region (northeast, northwest, southeast, southwest; inconsistent labels).
  - `charges`: Annual medical costs (target; $1,122–$63,770, right-skewed).
- **Challenges**: NaNs, negative values, categorical mismatches—handled via imputation, standardization, and validation.

Load the data in the notebook with:
```python
import pandas as pd
df = pd.read_csv('insurance.csv')  # Or your data file
```

## Workflow

The notebook follows a structured pipeline:

1. **Data Loading & Cleaning**:
   - Import libraries (pandas, numpy, seaborn, scikit-learn).
   - Fix negatives (e.g., age/children → medians), NaNs (imputation), and categories (standardization).
   - Verify with `df.describe()` and spot-checks.

2. **Exploratory Data Analysis (EDA)**:
   - Descriptive stats: Means, medians, spreads (e.g., charges SD $12K+).
   - Visuals: Histograms (age right-skewed, BMI bell-shaped), countplots (53% male, 17% smokers), boxplots (minimal regional variance), scatterplots/pairplots (age-BMI-charges correlations), heatmap (weak links, age-charges 0.29).

3. **Outlier Detection**:
   - Boxplots flag charges extremes and BMI highs.

4. **Feature Engineering**:
   - Interactions: `age_smoker`, `bmi_smoker`.
   - Binning: Age groups (19-35, 36-50, 51+), BMI categories (underweight, normal, overweight, obese1-3).
   - Transformations: `log_charges` for skewness; `bmi_age_ratio`.
   - Encoding: One-hot for sex, smoker, region (drop first to avoid multicollinearity).

5. **Model Preparation**:
   - Split: 80/20 train-test (random_state=42).
   - Scaling: StandardScaler on numerics (age, BMI, etc.).

6. **Modeling & Evaluation**:
   - LinearRegression: Fit on train, predict on test.
   - Metrics: MSE 0.18, RMSE 0.43, MAE 0.24, R² 0.79.
   - Diagnostics: Residuals plots (random, near-normal distribution).

7. **Insights**:
   - Coefficients: Smoking dominates (+1.23 log-scale), amplified by age/BMI interactions.
   - Key Takeaways: Quit-smoking programs could cut claims 20-30%; age adds 5-10% yearly.

Run the full notebook in Jupyter for interactive visuals and code.

## Results & Insights

- **Performance**: Strong baseline—79% variance explained, errors ~24% on raw scale.
- **Top Drivers**:
  - Smoking: +240% premiums; +300% with age/BMI.
  - Age: +5-10% per year.
  - BMI: +10-15% for higher weights.
  - Surprises: Underweight discounts; regional tweaks (Southwest/Northeast savings).
- **Business Value**: Enables precise quoting, risk segmentation, and wellness targeting—e.g., BMI rebates to lower claims.

Visuals like residual plots confirm model reliability (no biases).

## How to Run

1. Clone the repo: `git clone https://github.com/Skyeutada/Insurance-Prediction-Tool.git`
2. Install dependencies: `pip install -r requirements.txt` (or see below).
3. Open `Insurance_Charges_Prediction.ipynb` in Jupyter: `jupyter notebook`.
4. Run all cells—data loads automatically (provide your CSV if needed).

### Dependencies
```txt
pandas>=1.3.0
numpy>=1.21.0
seaborn>=0.11.0
matplotlib>=3.4.0
scikit-learn>=1.0.0
jupyter
```

## Future Work

- Ensemble models (e.g., Random Forest) for nonlinearity.
- Add claims history or external data (e.g., comorbidities).
- Deploy as Streamlit app for real-time quoting.

## Contributing & Contact

Fork, star, or open issues—let's iterate! Questions? Reach me at LinkedIn.

Inspired by real insurer challenges—data for good, one premium at a time.

---


*Last Updated: October 05, 2025*
