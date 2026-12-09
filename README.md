# TCS Stock Market Trend Analysis and Prediction

## Project Overview
This project focuses on analyzing historical stock market data of Tata Consultancy Services (TCS), listed on the National Stock Exchange (NSE).

The project uses Python, Data Analysis, Data Visualization, and Machine Learning techniques to understand historical stock trends and explore predictive models.

## Objectives
- Collect historical TCS stock market data.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Analyze stock price trends and returns.
- Calculate technical indicators.
- Develop and evaluate Machine Learning models.
- Build an interactive Streamlit dashboard.

## Technologies
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Yahoo Finance
- Streamlit
- Plotly
- yfinance
- pandas-market-calendars

## Project Status
In Development.

## Dashboard Preview

![TCS Stock Market Dashboard](screenshots/dashboard.png)

## Disclaimer
This project is for educational and research purposes only. Stock market predictions are uncertain and should not be considered financial advice.

## Model Evaluation

Three approaches were evaluated for predicting the next trading day's TCS closing price:

- Linear Regression
- Random Forest
- Baseline (today's closing price predicts tomorrow's closing price)

### Model Comparison

| Model | MAE |
|---|---:|
| Linear Regression | 33.15 |
| Random Forest | 65.30 |
| Baseline | 32.55 |

### Key Findings

- Baseline achieved the lowest MAE.
- Linear Regression performed better than Random Forest.
- Neither machine learning model outperformed the baseline.
- Further experimentation may improve prediction performance.