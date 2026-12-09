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

### Screenshot 1
![Dashboard 1](screenshots/dashboard.png)

### Screenshot 2
![Dashboard 2](screenshots/dashboard%20(1).png)

### Screenshot 3
![Dashboard 3](screenshots/dashboard%20(2).png)

### Screenshot 4
![Dashboard 4](screenshots/dashboard%20(3).png)

### Screenshot 5
![Dashboard 5](screenshots/dashboard%20(4).png)

### Screenshot 6
![Dashboard 6](screenshots/dashboard%20(5).png)

### Screenshot 7
![Dashboard 7](screenshots/dashboard%20(6).png)

### Screenshot 8
![Dashboard 8](screenshots/dashboard%20(7).png)

### Screenshot 9
![Dashboard 9](screenshots/dashboard%20(8).png)

### Screenshot 10
![Dashboard 10](screenshots/dashboard%20(9).png)

### Screenshot 11
![Dashboard 11](screenshots/dashboard%20(10).png)

### Screenshot 12
![Dashboard 12](screenshots/dashboard%20(11).png)

### Screenshot 13
![Dashboard 13](screenshots/dashboard%20(12).png)

### Screenshot 14
![Dashboard 14](screenshots/dashboard%20(13).png)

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