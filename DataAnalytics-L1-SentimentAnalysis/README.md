# Sentiment Analysis: US Airline Tweets

**Internship:** Oasis Infobyte (SIP) | **Track:** Data Analytics | **Level 1, Task 4**

## Overview
Machine learning models are trained to classify the sentiment of tweets about US airlines as **positive, negative or neutral**. Three models are compared, the best one is selected on metrics that suit imbalanced data, and its mistakes are analysed.

An interactive **Streamlit dashboard** built on this project is available in [`DataAnalytics-Extra-SentimentDashboard`](../DataAnalytics-Extra-SentimentDashboard/).

## Dataset
- **Source:** [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- **Size:** 14640 tweets about six airlines (United, US Airways, American, Southwest, Delta, Virgin America), 15 columns
- **Used columns:** `text` (the tweet) and `airline_sentiment` (the label)
- **Class balance:** negative 9178 (62.7%), neutral 3099 (21.2%), positive 2363 (16.1%)

## Method
1. **Inspect:** class distribution and sentiment per airline.
2. **Preprocess:** lowercase, remove links, mentions, hashtag symbols, numbers and punctuation, expand "n't" to "not", remove stopwords **except negations** (not, no, nor, never), lemmatise. 213 duplicate tweets and 21 tweets left empty after cleaning were removed (14406 tweets remain).
3. **Split:** 80% train (11524) and 20% test (2882), stratified by class.
4. **TF-IDF:** single words and word pairs (13624 features), fitted on the training data only to avoid data leakage.
5. **Models:** Multinomial Naive Bayes, Logistic Regression, and Logistic Regression with balanced class weights.
6. **Evaluate:** accuracy, macro precision, macro recall, macro F1, classification reports and confusion matrices.
7. **Interpret:** word clouds, most influential words and an analysis of misclassified tweets.

## Results

Always predicting "negative" scores an accuracy of **0.630**, so accuracy alone is misleading on this data.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Naive Bayes | 0.710 | 0.788 | 0.490 | 0.519 |
| Logistic Regression | **0.791** | 0.774 | 0.667 | 0.703 |
| **Logistic Regression (balanced)** | 0.779 | 0.717 | **0.744** | **0.729** |

**Best model: Logistic Regression (balanced)**, chosen on macro F1 and macro recall. It detects 82.7% of negative tweets (precision 0.891) and far more neutral and positive tweets than the other models (neutral recall 0.665 and positive recall 0.740, against 0.448 and 0.596 for the unbalanced version).

## Key Findings
- **Naive Bayes is almost a baseline:** it predicts "negative" for nearly every tweet (negative recall 0.992, neutral recall 0.169).
- **Class weights help:** balancing the classes costs a little accuracy but gives the best macro F1.
- **Neutral is the hardest class** (F1 0.619), because questions and requests share vocabulary with complaints.
- **Sentiment differs by airline:** US Airways (77.7% negative), American (71.0%) and United (68.9%) are the most negative; Virgin America (35.9%) and Delta (43.0%) the least.
- **Influential words are intuitive:** negations, delays and luggage drive negative sentiment; thanks, great, love and awesome drive positive sentiment.

## Error Analysis
The best model misclassifies 637 of 2882 test tweets (22.1%). Typical causes found in five examples:
- **Sarcasm** ("Y'all have made this a day to remember")
- **Neutral status updates** containing words common in complaints ("waiting")
- **Off-topic tweets** with positive-sounding words
- **Hashtags** such as `#thanksamericanairlines` that are a single unknown word
- **Lost signals** such as capital letters and exclamation marks removed by cleaning

## Screenshots

### Sentiment distribution and sentiment by airline
![Sentiment distribution](screenshots/01_sentiment_distribution.png)

### Confusion matrices
![Confusion matrices](screenshots/02_confusion_matrices.png)

### Word clouds by sentiment
![Word clouds](screenshots/03_word_clouds.png)

### Executive Overview
![Executive Overview](screenshots/4.png)

### Sentiment Intelligence
![Sentiment Intelligence](screenshots/5.png)

### Customer Complaints
![Customer Complaints](screenshots/6.png)

### AI Prediction Studio
![AI Prediction Studio](screenshots/7.png)

### Model Performance
![Model Performance](screenshots/8.png)

### Data Explorer
![Data Explorer](screenshots/9.png)

## Interactive Dashboard (Bonus)
The results of this project are also available as an interactive dashboard built with **Streamlit** and **Plotly**, in the folder [`DataAnalytics-Extra-SentimentDashboard`](../DataAnalytics-Extra-SentimentDashboard/).

- **Filters:** airline, sentiment and date range update every chart and number instantly.
- **KPI cards:** number of tweets, share of negative, neutral and positive tweets, and a net sentiment score.
- **Charts:** sentiment distribution, sentiment by airline, tweets per day, top complaint reasons, a reasons-by-airline heatmap and the most frequent words per sentiment.
- **Try the model:** type any tweet and get the predicted sentiment with its probabilities, using the best model of this project (Logistic Regression with balanced class weights).
- **Data table** with a CSV download of the filtered tweets.

To run it locally:
```bash
cd ../DataAnalytics-Extra-SentimentDashboard
pip install -r requirements.txt
streamlit run app.py
```
Steps to deploy it for free are in the dashboard's own README.

## Limitations
- Sarcasm and tweets without clear sentiment words are often misclassified.
- The data covers one domain (airline tweets) and one period.
- The models use words and word pairs only, so they cannot fully understand context.
- The human labels are subjective (average label confidence 0.90).

## Tools
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, NLTK, WordCloud, Jupyter Notebook

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud jupyter
jupyter notebook Sentiment_Analysis.ipynb
```
Keep `Tweets.csv` in the same folder as the notebook, then run **Kernel > Restart & Run All**. The NLTK stopwords and wordnet data are downloaded automatically on the first run.

## Files
- `Sentiment_Analysis.ipynb`: full analysis with observations
- `Tweets.csv`: original dataset
- `tweets_cleaned.csv`: tweets after cleaning, used for modelling
- `screenshots/`: charts from the notebook
- Dashboard (bonus): see the [`DataAnalytics-Extra-SentimentDashboard`](../DataAnalytics-Extra-SentimentDashboard/) folder
