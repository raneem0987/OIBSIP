# Predicting House Prices with Linear Regression

**Internship:** Oasis Infobyte (SIP) | **Track:** Data Analytics | **Level 2, Task 1**

## Overview
A linear regression model is built to predict the sale price of houses from their characteristics. The project covers exploratory analysis, missing-value handling, One-Hot Encoding, model training and evaluation (MSE, RMSE, R²), residual analysis, and coefficient interpretation. It ends with a comparison of missing-value strategies and a bonus test of Ridge and Lasso regularization.

## Dataset
- **Source:** [House Prices: Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques), file `train.csv`
- **Size:** 1460 houses and 81 columns: the target `SalePrice`, an identifier (`Id`), 36 numerical features and 43 categorical features
- **Included in this folder:** `train.csv` (0.5 MB)

## Method
1. **Explore:** distribution of `SalePrice`, relationships with quality and living area, missing values, correlation heatmap.
2. **Feature selection discussion:** correlation for the numerical features and the share of price variance explained (eta squared) for the categorical features.
3. **Split:** 80% train (1168 houses) and 20% test (292 houses), `random_state=42`.
4. **Preprocessing pipeline:** numerical features are filled with the median and standardised; categorical features are filled with the most frequent value and One-Hot Encoded (285 features in total). All steps are fitted on the training data only.
5. **Model:** Linear Regression.
6. **Evaluate:** MSE, RMSE, MAE and R², actual vs. predicted prices, residual analysis, and coefficient analysis.
7. **Extra experiments:** three ways to fill missing categories, and Ridge and Lasso regularization.

## Results

| Metric | Linear Regression (test set) |
|---|---|
| RMSE | about 29474 |
| MAE | about 18300 |
| R² | **0.8867** |
| R² on the training set | 0.9361 |

The RMSE is roughly 16% of the average price (180921). The gap between the training R² and the test R² shows a small amount of overfitting.

### Bonus: Ridge and Lasso

| Model | RMSE | MAE | R² (test) | R² (train) |
|---|---|---|---|---|
| Linear Regression | 29474 | 18288 | 0.8867 | 0.9361 |
| Ridge | 30975 | 18863 | 0.8749 | 0.8927 |
| Lasso | 29581 | 17512 | 0.8859 | 0.9008 |

Lasso has almost the same accuracy as Linear Regression with only 79 of the 285 encoded features, and overfits less.

### How missing categories are filled

| Strategy | RMSE | R² |
|---|---|---|
| Most frequent value (main model) | 29474 | 0.8867 |
| Fill with "None" | 65387 | 0.4426 |
| Fill with "None" and group rare categories | 31063 | 0.8742 |

In this dataset a missing value often means that the house does not have the feature (no pool, no fireplace), so "None" is the correct meaning. With plain linear regression, however, rare categories make the model unstable: one test house was predicted at a price of about -840000. Grouping rare categories fixes this.

## Key Findings
- **Quality and size drive the price:** `OverallQual` (correlation 0.79) and `GrLivArea` (0.71) are the strongest numerical predictors, followed by garage and basement size.
- **Location matters:** `Neighborhood` alone explains 55% of the variance of the price.
- **The price is right-skewed** (skewness 1.88) and the model is less accurate for expensive houses: the mean absolute error is about 25800 for the top third of prices, against about 14000 to 15100 for the rest.
- **The model underpredicts the highest prices** (for example a 755000 house is predicted at about 570000).
- **Coefficients of rare categories are unreliable.** The numerical coefficients are more meaningful: `GrLivArea`, `2ndFlrSF`, `YearBuilt`, `TotalBsmtSF` and `OverallQual` have the largest effects.

## Screenshots

### Sale price distribution
![Price distribution](screenshots/01_price_distribution.png)

### Price vs. quality and living area
![Price relationships](screenshots/03_price_relationships.png)

### Missing values
![Missing values](screenshots/04_missing_values.png)

### Correlation heatmap
![Correlation heatmap](screenshots/05_correlation_heatmap.png)

### Actual vs. predicted prices
![Actual vs predicted](screenshots/06_actual_vs_predicted.png)

### Residual analysis
![Residual analysis](screenshots/07_residual_analysis.png)

### Most influential features
![Coefficients](screenshots/08_coefficients.png)

## Limitations
- The results come from a single 80/20 split; cross-validation would be more reliable.
- Correlated features make individual coefficients unreliable.
- The price is right-skewed and the error grows with the price, so a log transform of `SalePrice` could improve the fit.
- The main pipeline fills missing categories with the most frequent value, although a missing value often means that the house does not have the feature (see the comparison above).
- The coefficients show association, not causation.

## Tools
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, Jupyter Notebook

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook HousePrices.ipynb
```
Keep `train.csv` in the same folder as the notebook, then run **Kernel > Restart & Run All**.

## Files
- `HousePrices.ipynb`: full analysis with observations
- `train.csv`: dataset
- `screenshots/`: charts from the notebook
