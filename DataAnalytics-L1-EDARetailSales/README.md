# EDA on Retail Sales Data

**Internship:** Oasis Infobyte (SIP) | **Track:** Data Analytics | **Level 1, Task 1**

## Overview
Exploratory data analysis of a retail sales dataset to uncover sales trends, customer behaviour and product performance, ending with three data-backed business recommendations.

## Dataset
- **Source:** Retail Sales Dataset (Kaggle)
- **Size:** 1,000 transactions, 9 columns: Transaction ID, Date, Customer ID, Gender, Age, Product Category, Quantity, Price per Unit, Total Amount
- **Quality:** already clean (no nulls, no duplicates), so no cleaning was needed.
- **Period:** all of 2023, plus 2 transactions on 1 January 2024 (excluded from the time-series charts).

## What the Notebook Covers
1. Data inspection: shape, dtypes, nulls, duplicates
2. Descriptive statistics: mean, median, mode, standard deviation
3. Time series: monthly and quarterly sales (2023)
4. Customer demographics: age distribution, age groups, gender
5. Product analysis: revenue by category, top 10 best-selling products, share of revenue by price point
6. Correlation heatmap
7. Additional insight: spending by age group and category
8. Conclusion with three business recommendations

## Key Findings
- **Revenue is driven by price, not volume.** Items priced at 300 or 500 are about 40% of orders but about 88% of revenue (the 500 tier alone is 54%). `Total Amount` correlates 0.85 with `Price per Unit` and only 0.37 with `Quantity`.
- **Order values are right-skewed.** Mean order is 456 but the median is 135, so a minority of expensive orders pulls the average up.
- **Sales are volatile month to month.** Peak in May (53,150), low in September (23,620). Q4 (126,190) and Q2 (123,735) are the strongest quarters, Q3 the weakest.
- **Customers are balanced by gender** (51% female, 49% male) with near-identical spending. Age alone does not predict spending (correlation -0.06).
- **Category preferences differ by age.** Clothing is strongest for ages 26-35 (40.6% of their spending), Beauty is weakest for ages 56-64 (22.2%), and Electronics matters more for older groups.

## Business Recommendations
1. **Protect and promote high-priced items** (300 and 500 price points), and use bundles or upsells to move buyers of cheap items towards them.
2. **Plan inventory and campaigns around the sales calendar:** stock ahead of May and Q4, and run promotions in weak periods (September, March).
3. **Target categories by age group:** Beauty campaigns for ages 56-64, Clothing for 26-35, Electronics for older customers, and a loyalty offer for ages 18-25 (highest spend per order).

## Screenshots

### Monthly and quarterly sales
![Monthly and quarterly sales](screenshots/01_monthly_quarterly_sales.png)

### Customer demographics
![Customer demographics](screenshots/02_customer_demographics.png)

### Revenue by product category
![Revenue by category](screenshots/03_revenue_by_category.png)

### Top 10 best-selling products
![Top 10 products](screenshots/04_top10_products.png)

### Share of orders vs share of revenue by price point
![Price tier share](screenshots/05_price_tier_share.png)

### Correlation heatmap
![Correlation heatmap](screenshots/06_correlation_heatmap.png)

### Spending by age group and category
![Age and category heatmap](screenshots/07_age_category_heatmap.png)

## Limitations and Honest Notes
- **No product names:** the dataset only has 3 categories. To rank "top 10 products", each **category + price point** was treated as a product (15 combinations).
- **One purchase per customer:** repeat-purchase behaviour cannot be analysed.
- **One year of data:** the apparent year-end lift cannot be confirmed as seasonality.
- **Small differences:** some differences (for example spend per order by age group) are small compared with the variability in order size and should be tested with more data before acting on them.

## Tools
Python, pandas, numpy, matplotlib, seaborn, Jupyter Notebook

## How to Run
```bash
pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook EDA_Retail_Sales.ipynb
```
Keep `retail_sales_dataset.csv` in the same folder as the notebook, then run **Kernel > Restart & Run All**.

## Files
- `EDA_Retail_Sales.ipynb`: full analysis with observations
- `retail_sales_dataset.csv`: dataset
- `screenshots/`: charts from the notebook
