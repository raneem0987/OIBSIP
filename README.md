# Cleaning Data: Dirty Cafe Sales

**Internship:** Oasis Infobyte (SIP) | **Track:** Data Analytics | **Level 1, Task 3**

## Overview
This project takes a deliberately messy cafe sales dataset and turns it into a clean, analysis-ready one. Every cleaning decision is documented in the notebook, with a before/after comparison at the end.

**Key principle:** missing values are *derived* from other columns wherever possible (for example `Total Spent = Quantity x Price Per Unit`) instead of being filled with averages.

## Dataset
- **Source:** Dirty Cafe Sales dataset (Kaggle)
- **Size:** 10,000 transactions, 8 columns
- **Columns:** Transaction ID, Item, Quantity, Price Per Unit, Total Spent, Payment Method, Location, Transaction Date
- **Problems found:** placeholder values (`ERROR`, `UNKNOWN`, blanks), missing values in every column except the ID, duplicate records, and every column stored as text.

## Cleaning Steps
1. **Data quality report:** shape, dtypes, null counts, duplicates, descriptive statistics.
2. **Standardised placeholders:** `ERROR`, `UNKNOWN` and blank strings converted to `NaN`.
3. **Fixed data types:** dates to `datetime`, numeric columns to numbers, Transaction ID to string, text columns stripped and title-cased.
4. **Recovered missing numbers logically:**
   - `Price Per Unit` from the item's fixed price
   - `Total Spent = Quantity x Price Per Unit`
   - `Quantity = Total Spent / Price Per Unit`
   - `Price Per Unit = Total Spent / Quantity`
5. **Missing categories** (`Item`, `Payment Method`, `Location`) labelled `Unknown` rather than guessed.
6. **Dropped rows with no valid date** (460 rows, 4.6%): a date cannot be derived from other columns and the rows are unusable for time-based analysis.
7. **Removed duplicates** (214 rows): rows identical in every column except `Transaction ID`.
8. **Outliers:** detected with the IQR method on `Total Spent` (255 values). **Decision: retain.** They are legitimate large orders (max 25.0, e.g. 5 x $5) and each item has one fixed price, so they are not entry errors.
9. **Exported** the result to `cleaned_cafe_sales.csv`.

## Before vs After

| Metric | Before | After |
|---|---|---|
| Rows | 10,000 | 9,326 |
| Null values | 10,082 | 52 |
| Duplicates (excl. ID) | 255 | 0 |

Missing numeric values recovered:

| Column | Nulls before recovery | Nulls after recovery |
|---|---|---|
| Quantity | 479 | 23 |
| Price Per Unit | 533 | 6 |
| Total Spent | 502 | 23 |

Data types: all 8 columns started as `object`. After cleaning: `Quantity` is `Int64`, `Price Per Unit` and `Total Spent` are `float64`, and `Transaction Date` is `datetime64`.

## Screenshots

### Data quality report
![Data quality report](OIBSIP/DataAnalytics-L1-CleaningData/screens/1.png)

### Missing numeric values recovered
![Recovery before and after](OIBSIP/DataAnalytics-L1-CleaningData/screens/2.png)

### Outlier detection (decision: retain)
![Outliers decision](OIBSIP/DataAnalytics-L1-CleaningData/screens/3.png)

### Before vs after: summary, data types, Unknown labels and remaining nulls
![Summary table](OIBSIP/DataAnalytics-L1-CleaningData/screens/4.png)

## Limitations and Honest Notes
- The drop in nulls (10,082 to 52) is partly because missing categories were labelled `Unknown` (Item: 925, Payment Method: 2,935, Location: 3,681), not because the information was recovered.
- The 52 remaining nulls (Quantity 23, Price Per Unit 6, Total Spent 23) could not be derived from other columns, so they were left as-is instead of guessed.
- The dataset has no time-of-day column, so two identical rows could in theory be genuine separate sales. They were treated as duplicates because matching on all other fields at once is unlikely by chance.

## Tools
Python, pandas, numpy, Jupyter Notebook

## How to Run
```bash
pip install pandas numpy jupyter
jupyter notebook Cafe_fixed.ipynb
```
Keep `dirty_cafe_sales.csv` in the same folder as the notebook, then run **Kernel > Restart & Run All**.

## Files
- `Cafe_fixed.ipynb`: full cleaning workflow with documented decisions
- `dirty_cafe_sales.csv`: original raw dataset
- `cleaned_cafe_sales.csv`: cleaned output
- `screenshots/`: before/after tables and key outputs

## Key Learnings
- Deriving values from relationships between columns is safer than filling with averages.
- A before/after table can mislead unless you also report how missing values were relabelled.
- Every cleaning decision (drop, keep, impute, retain) should be justified in writing.
