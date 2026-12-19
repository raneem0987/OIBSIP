# Customer Segmentation Analysis

**Internship:** Oasis Infobyte (SIP) | **Track:** Data Analytics | **Level 1, Task 2**

## Overview
Customers of an online retailer are grouped by purchasing behaviour using **RFM analysis** (Recency, Frequency, Monetary) and **K-Means clustering**. Each segment is profiled and given a concrete marketing recommendation.

## Dataset
- **Source:** [Online Retail II (UCI Machine Learning Repository)](https://docs.google.com/spreadsheets/d/1pRu6xlXh-wYS4zQuCDc3dtCsi9_Y8V2F/edit?usp=sharing&ouid=100950583168533009064&rtpof=true&sd=true), also available on Kaggle
- **Content:** transactions of a UK online gift retailer, December 2009 to December 2011, in two sheets (2009-2010 and 2010-2011)
- **Size:** 1,067,371 rows and 8 columns (Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country)
- **Not included in this repository:** the Excel file is 45 MB, which is above GitHub's upload limit. Download `online_retail_II.xlsx` from the link above and place it next to the notebook.

## Method
1. **Inspect and clean:** removed duplicates (the two sheets overlap on 1-9 December 2010), rows without a Customer ID, cancelled invoices and invalid quantities or prices.
2. **Descriptive statistics:** average purchase value, purchase frequency and customer lifetime value (total spend).
3. **RFM table:** one row per customer. Recency = days since last purchase, Frequency = number of invoices, Monetary = total spend.
4. **Scaling:** a log transform (the RFM variables are heavily right-skewed) followed by `StandardScaler`.
5. **Choosing k:** Elbow Method and silhouette score. **k = 4** was chosen as the best balance between statistical fit and explainable segments.
6. **K-Means** with k = 4, cluster profiling, visualisation and segment naming.

## Data Cleaning Summary

| Step | Rows remaining |
|---|---|
| Raw rows | 1,067,371 |
| After removing duplicates | 1,033,036 |
| After removing missing Customer ID | 797,885 |
| After removing cancellations | 779,495 |
| After removing invalid quantity or price | **779,425** (5,878 customers) |

## Results

| Segment | Customers | Avg recency (days) | Avg orders | Avg spend | % of customers | % of revenue |
|---|---|---|---|---|---|---|
| **Champions** | 1,196 | 27.7 | 19.3 | 10,731 | 20.3% | **73.9%** |
| **At Risk** | 1,459 | 230.1 | 5.1 | 1,949 | 24.8% | 16.4% |
| **Recent Buyers** | 1,250 | 28.3 | 3.1 | 858 | 21.3% | 6.2% |
| **Lost** | 1,973 | 394.9 | 1.4 | 317 | 33.6% | 3.6% |

## Key Findings
- **Revenue is highly concentrated:** the 20% of customers in the Champions segment generate about 74% of revenue.
- **The largest segment is the least valuable:** Lost customers are 34% of the base but bring only 3.6% of revenue.
- **At Risk customers are the best win-back opportunity:** they bought 5 times on average but have been inactive for about 8 months.
- **Averages mislead:** mean customer spend (2,956) is 3.4 times the median (868).

## Marketing Recommendations

| Segment | Recommended action |
|---|---|
| **Champions** | Reward and retain: VIP or loyalty programme, early access to new products, request reviews and referrals. Avoid heavy discounts. |
| **At Risk** | Win-back campaign: personalised email with their favourite categories and a time-limited offer. |
| **Recent Buyers** | Nurture: welcome series, product recommendations, and an incentive for the next order to move them towards Champions. |
| **Lost** | Low-cost reactivation: one "we miss you" email with a discount, then remove from paid campaigns. |

## Screenshots

### RFM distributions
![RFM distributions](screenshots/1.png)

### Elbow method and silhouette score
![Elbow and silhouette](screenshots/2.png)

### Customer segments
![Cluster scatter plots](screenshots/3.png)

### Customers per segment
![Customers per segment](screenshots/4.png)

## Limitations and Honest Notes
- Only Recency, Frequency and Monetary were used (no product, country or seasonality information).
- A log transform was applied before scaling. Without it, K-Means created tiny clusters driven by a few extreme customers.
- The choice of k = 4 is partly a judgment call. The silhouette score (0.365) is moderate and k = 2 scores higher (0.439), but two clusters are too coarse for marketing use. Segment boundaries are soft.
- Monetary is historical spend, not a prediction of future customer value.
- The data covers a single UK-based retailer.

## Tools
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, Jupyter Notebook

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter
jupyter notebook Customer_Segmentation.ipynb
```
Place `online_retail_II.xlsx` in the same folder as the notebook, then run **Kernel > Restart & Run All**. Reading the Excel file takes a few minutes.

## Files
- `Customer_Segmentation.ipynb`: full analysis with observations
- `customerSegments.csv`: RFM values and segment for each of the 5,878 customers
- `screenshots/`: charts from the notebook
