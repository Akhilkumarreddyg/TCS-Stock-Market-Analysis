
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import yfinance as yf
import pandas_market_calendars as mcal

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="TCS Stock Analysis",
    page_icon="📈",
    layout="wide"
)


# --------------------------------------------------
# 2. Professional Dark Theme
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #FFFFFF !important;
        font-family: Arial, sans-serif;
    }

    p, label, span {
        color: #D1D5DB;
    }

    [data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #38BDF8;
    }

    .stButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
        border: 1px solid #60A5FA;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. Project Directory
# --------------------------------------------------

project_dir = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# 4. Load Trained Model
# --------------------------------------------------

model_path = project_dir / "models" / "linear_regression_model.pkl"

model = joblib.load(model_path)


# --------------------------------------------------
# 5. Application Title
# --------------------------------------------------

st.title("TCS Stock Market Trend Analysis and Prediction")

st.write(
    "This application analyzes TCS stock market data "
    "and predicts the next trading day's closing price."
)


# --------------------------------------------------
# 6. Project Overview
# --------------------------------------------------

st.subheader("Project Overview")

st.markdown("""
This project analyzes Tata Consultancy Services (TCS) stock market
data using historical NSE stock prices.

**Key objectives:**

- Analyze historical stock price movements.
- Visualize closing prices and trading volume.
- Calculate technical indicators such as SMA, EMA and RSI.
- Predict the next trading day's closing price using Machine Learning.
- Analyze stock market news and sentiment.
- Evaluate stock risk using financial metrics.
""")


# --------------------------------------------------
# 7. Load Historical Stock Data
# --------------------------------------------------

data_path = project_dir / "data" / "raw" / "tcs_stock_data.csv"

df = pd.read_csv(
    data_path,
    header=[0, 1],
    index_col=0
)

df.columns = df.columns.get_level_values(0)
df.index = pd.to_datetime(df.index)


# --------------------------------------------------
# 8. Stock Summary
# --------------------------------------------------

st.subheader("Stock Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Company", "TCS")
col2.metric("Stock Symbol", "TCS.NS")
col3.metric("Exchange", "NSE")
col4.metric(
    "Historical Records",
    "{:,}".format(len(df))
)

st.success("Machine Learning model loaded successfully!")


# --------------------------------------------------
# 9. Display Historical Data
# --------------------------------------------------

st.subheader("TCS Historical Stock Data")

st.dataframe(df.tail(5), width="stretch")


# --------------------------------------------------
# 10. Historical Closing Price Chart
# --------------------------------------------------

st.subheader("TCS Historical Closing Price")

st.line_chart(df["Close"], width="stretch")


# --------------------------------------------------
# 11. Candlestick Chart with Moving Averages
# --------------------------------------------------

st.subheader("TCS Candlestick Chart")

df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["SMA_50"] = df["Close"].rolling(window=50).mean()

date_range = st.selectbox(
    "Select Date Range",
    ["1 Month", "3 Months", "6 Months", "1 Year", "All Data"],
    index=1
)

if date_range == "1 Month":
    candlestick_data = df.tail(22)

elif date_range == "3 Months":
    candlestick_data = df.tail(65)

elif date_range == "6 Months":
    candlestick_data = df.tail(130)

elif date_range == "1 Year":
    candlestick_data = df.tail(252)

else:
    candlestick_data = df.copy()


fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=candlestick_data.index,
        open=candlestick_data["Open"],
        high=candlestick_data["High"],
        low=candlestick_data["Low"],
        close=candlestick_data["Close"],
        increasing_line_color="#00C853",
        decreasing_line_color="#FF1744",
        name="TCS"
    )
)

fig.add_trace(
    go.Scatter(
        x=candlestick_data.index,
        y=candlestick_data["SMA_20"],
        mode="lines",
        name="SMA 20",
        line=dict(color="orange", width=2)
    )
)

fig.add_trace(
    go.Scatter(
        x=candlestick_data.index,
        y=candlestick_data["SMA_50"],
        mode="lines",
        name="SMA 50",
        line=dict(color="blue", width=2)
    )
)

fig.update_layout(
    title="TCS Daily Stock Price",
    xaxis_title="Date",
    yaxis_title="Price (₹)",
    template="plotly_dark",
    height=650,
    xaxis_rangeslider_visible=False,
    dragmode="zoom"
)

st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# 12. Candlestick Trading Volume
# --------------------------------------------------

st.subheader("Trading Volume")

volume_fig = go.Figure(
    data=[
        go.Bar(
            x=candlestick_data.index,
            y=candlestick_data["Volume"],
            marker_color=[
                "#00C853" if close >= open_price else "#FF1744"
                for close, open_price in zip(
                    candlestick_data["Close"],
                    candlestick_data["Open"]
                )
            ],
            name="Volume"
        )
    ]
)

volume_fig.update_layout(
    title="TCS Daily Trading Volume",
    xaxis_title="Date",
    yaxis_title="Volume",
    template="plotly_dark",
    height=300
)

st.plotly_chart(volume_fig, width="stretch")


# --------------------------------------------------
# 13. Historical Trading Volume Chart
# --------------------------------------------------

st.subheader("TCS Historical Trading Volume")

st.bar_chart(df["Volume"], width="stretch")


# --------------------------------------------------
# 14. Latest Stock Information
# --------------------------------------------------

latest_close = df["Close"].iloc[-1]
latest_volume = df["Volume"].iloc[-1]

st.subheader("Latest TCS Stock Information")

col1, col2 = st.columns(2)

col1.metric(
    "Latest Closing Price",
    "₹" + str(round(latest_close, 2))
)

col2.metric(
    "Trading Volume",
    str(int(latest_volume))
)


# --------------------------------------------------
# 15. Prepare Features for Prediction
# --------------------------------------------------

prediction_df = df.copy()

prediction_df["Daily_Return"] = (
    prediction_df["Close"].pct_change() * 100
)

prediction_df["SMA_20"] = (
    prediction_df["Close"].rolling(window=20).mean()
)

prediction_df["SMA_50"] = (
    prediction_df["Close"].rolling(window=50).mean()
)

prediction_df["EMA_20"] = (
    prediction_df["Close"].ewm(
        span=20,
        adjust=False
    ).mean()
)

prediction_df["EMA_50"] = (
    prediction_df["Close"].ewm(
        span=50,
        adjust=False
    ).mean()
)


# RSI Calculation

delta = prediction_df["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss

prediction_df["RSI"] = (
    100 - (100 / (1 + rs))
)


# Feature Engineering

prediction_df["Price_Change"] = (
    prediction_df["Close"].diff()
)

prediction_df["High_Low_Diff"] = (
    prediction_df["High"] - prediction_df["Low"]
)

prediction_df["Open_Close_Diff"] = (
    prediction_df["Close"] - prediction_df["Open"]
)


# Lag Features

prediction_df["Close_Lag_1"] = prediction_df["Close"].shift(1)
prediction_df["Close_Lag_2"] = prediction_df["Close"].shift(2)
prediction_df["Close_Lag_3"] = prediction_df["Close"].shift(3)
prediction_df["Close_Lag_5"] = prediction_df["Close"].shift(5)


# --------------------------------------------------
# 16. Select Model Features
# --------------------------------------------------

features = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Daily_Return",
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "EMA_50",
    "RSI",
    "Price_Change",
    "High_Low_Diff",
    "Open_Close_Diff",
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Lag_3",
    "Close_Lag_5"
]


# --------------------------------------------------
# 17. Next Trading Day Prediction
# --------------------------------------------------

latest_features = prediction_df[features].iloc[[-1]]

st.subheader("Next Trading Day Stock Price Prediction")

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if st.button("Predict Next Closing Price"):

    if latest_features.isnull().values.any():

        st.error(
            "Unable to predict. Some feature values are missing."
        )

    else:

        predicted_price = model.predict(latest_features)[0]

        latest_date = prediction_df.index[-1]

        # Get NSE trading calendar
        nse_calendar = mcal.get_calendar("NSE")

        # Find the next NSE trading session after the latest data date
        schedule = nse_calendar.schedule(
            start_date=str(latest_date.date()),
            end_date=str(
                (latest_date + pd.Timedelta(days=15)).date()
            )
        )

        future_sessions = schedule.index[
            schedule.index.date > latest_date.date()
        ]

        if len(future_sessions) > 0:
            next_trading_day = future_sessions[0]
            prediction_date = next_trading_day.strftime("%d-%m-%Y")
        else:
            prediction_date = "Not available"

        st.write(
            "Estimated next NSE trading day:",
            prediction_date
        )

        st.metric(
            "Predicted Next Closing Price",
            "₹" + str(round(predicted_price, 2))
        )

        st.info(
            "This is an estimated price based on historical data "
            "and the trained Linear Regression model."
        )

        new_prediction = {
            "Prediction Date": prediction_date,
            "Predicted Price": round(predicted_price, 2)
        }

        history = st.session_state["prediction_history"]

        existing = False

        for record in history:
            if record["Prediction Date"] == prediction_date:
                record["Predicted Price"] = round(predicted_price, 2)
                existing = True
                break

        if not existing:
            history.append(new_prediction)


# --------------------------------------------------
# 18. Prediction History
# --------------------------------------------------

st.subheader("TCS Prediction History")

if st.session_state["prediction_history"]:

    history_df = pd.DataFrame(
        st.session_state["prediction_history"]
    )

    st.dataframe(
        history_df,
        width="stretch"
    )

else:

    st.info(
        "No prediction history available. "
        "Click the Predict Next Closing Price button to begin."
    )


# --------------------------------------------------
# 19. Model Performance Metrics
# --------------------------------------------------

st.subheader("Linear Regression Model Performance")

model_data = prediction_df.copy()

model_data["Target"] = model_data["Close"].shift(-1)

model_data = model_data.dropna()

X = model_data[features]
y = model_data["Target"]


# Chronological Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)


# Generate Predictions

y_pred = model.predict(X_test)


# Calculate Metrics

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)


# Display Metrics

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", round(mae, 2))
col2.metric("MSE", round(mse, 2))
col3.metric("RMSE", round(rmse, 2))
col4.metric("R² Score", round(r2, 4))
# --------------------------------------------------
# 20. Model Comparison
# --------------------------------------------------

st.subheader("Model Comparison")

# Train Random Forest using the same training data

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Predictions from Random Forest

rf_pred = rf_model.predict(X_test)

# Baseline: today's closing price predicts tomorrow's close

baseline_pred = model_data.loc[y_test.index, "Close"]

# Calculate comparison metrics

comparison_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Baseline"
    ],
    "MAE": [
        mean_absolute_error(y_test, y_pred),
        mean_absolute_error(y_test, rf_pred),
        mean_absolute_error(y_test, baseline_pred)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, y_pred)),
        np.sqrt(mean_squared_error(y_test, rf_pred)),
        np.sqrt(mean_squared_error(y_test, baseline_pred))
    ],
    "R2 Score": [
        r2_score(y_test, y_pred),
        r2_score(y_test, rf_pred),
        r2_score(y_test, baseline_pred)
    ]
})

# Display comparison table

st.dataframe(
    comparison_results.round(4),
    hide_index=True,
    width="stretch"
)

# MAE comparison chart

comparison_chart = go.Figure()

comparison_chart.add_trace(
    go.Bar(
        x=comparison_results["Model"],
        y=comparison_results["MAE"],
        name="MAE"
    )
)

comparison_chart.update_layout(
    title="Model Comparison - Mean Absolute Error",
    xaxis_title="Model",
    yaxis_title="MAE (₹)",
    template="plotly_dark",
    height=400
)

st.plotly_chart(
    comparison_chart,
    width="stretch"
)

st.caption(
    "The baseline predicts the next closing price using the "
    "current day's closing price. Lower MAE and RMSE indicate "
    "smaller prediction errors."
)


# --------------------------------------------------
# 20. Actual vs Predicted Closing Price
# --------------------------------------------------

st.subheader("Actual vs Predicted Closing Price")

comparison_df = pd.DataFrame(
    {
        "Actual Price": y_test.to_numpy(),
        "Predicted Price": y_pred
    },
    index=pd.DatetimeIndex(y_test.index, name="Date")
)

st.write("Comparison Data Preview")
st.dataframe(comparison_df.head())

st.write("Last 5 Records:")
st.dataframe(comparison_df.tail())

comparison_fig = go.Figure()

comparison_fig.add_trace(
    go.Scatter(
        x=comparison_df.index,
        y=comparison_df["Actual Price"],
        mode="lines",
        name="Actual Price",
        line=dict(color="#00C853", width=2)
    )
)

comparison_fig.add_trace(
    go.Scatter(
        x=comparison_df.index,
        y=comparison_df["Predicted Price"],
        mode="lines",
        name="Predicted Price",
        line=dict(color="#38BDF8", width=2)
    )
)

comparison_fig.update_layout(
    title="TCS Actual vs Predicted Closing Price",
    xaxis_title="Date",
    yaxis_title="Closing Price (₹)",
    template="plotly_dark",
    height=500,
    hovermode="x unified"
)

comparison_fig.update_xaxes(
    type="date",
    tickformat="%b %Y"
)

st.plotly_chart(comparison_fig, width="stretch")


# --------------------------------------------------
# 21. News and Sentiment Analysis
# --------------------------------------------------

st.subheader("TCS News and Sentiment Analysis")


@st.cache_data(ttl=900)
def get_tcs_news():

    search_query = urllib.parse.quote(
        "Tata Consultancy Services TCS stock"
    )

    news_url = (
        "https://news.google.com/rss/search?q="
        + search_query
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    request = urllib.request.Request(
        news_url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    response = urllib.request.urlopen(request, timeout=15)
    root = ET.fromstring(response.read())

    news_list = []

    for item in root.findall("./channel/item")[:10]:

        news_list.append({
            "Title": item.findtext("title", default="No title"),
            "Link": item.findtext("link", default=""),
            "Published": item.findtext(
                "pubDate",
                default="Date unavailable"
            ),
            "Source": item.findtext(
                "source",
                default="Google News"
            )
        })

    return news_list


def analyze_sentiment(title):

    positive_words = [
        "profit", "growth", "gain", "strong", "success",
        "rise", "surge", "upgrade", "deal", "revenue",
        "bullish", "record", "wins"
    ]

    negative_words = [
        "loss", "decline", "fall", "drop", "weak",
        "crash", "risk", "downgrade", "layoff", "fraud",
        "lawsuit", "bearish", "warning", "cuts"
    ]

    title = title.lower()

    positive_count = 0
    negative_count = 0

    for word in positive_words:
        if word in title:
            positive_count = positive_count + 1

    for word in negative_words:
        if word in title:
            negative_count = negative_count + 1

    if positive_count > negative_count:
        return "Positive"

    elif negative_count > positive_count:
        return "Negative"

    else:
        return "Neutral"


if st.button("Refresh TCS News"):
    get_tcs_news.clear()


try:

    news_list = get_tcs_news()

    if news_list:

        news_df = pd.DataFrame(news_list)

        news_df["Sentiment"] = news_df["Title"].apply(
            analyze_sentiment
        )

        for index, row in news_df.iterrows():

            st.markdown("**" + row["Title"] + "**")

            st.caption(
                str(row["Source"]) + " | " + str(row["Published"])
            )

            if row["Link"]:
                st.markdown(
                    "[Read Full News](" + row["Link"] + ")"
                )

            st.write("Sentiment: " + row["Sentiment"])
            st.divider()

        sentiment_counts = (
            news_df["Sentiment"]
            .value_counts()
            .reindex(
                ["Positive", "Neutral", "Negative"],
                fill_value=0
            )
        )

        st.subheader("Market Sentiment Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Positive News",
            int(sentiment_counts["Positive"])
        )

        col2.metric(
            "Neutral News",
            int(sentiment_counts["Neutral"])
        )

        col3.metric(
            "Negative News",
            int(sentiment_counts["Negative"])
        )

        sentiment_fig = go.Figure(
            data=[
                go.Pie(
                    labels=sentiment_counts.index,
                    values=sentiment_counts.values,
                    hole=0.5
                )
            ]
        )

        sentiment_fig.update_layout(
            title="TCS News Sentiment Distribution",
            template="plotly_dark",
            height=400
        )

        st.plotly_chart(sentiment_fig, width="stretch")

        st.caption(
            "Sentiment is estimated using simple keyword matching. "
            "It is not a trained NLP model and may misclassify headlines."
        )

    else:

        st.warning("No TCS news articles were found.")

except Exception as error:

    st.error(
        "Unable to fetch news. Please check your internet connection."
    )

    st.caption(str(error))


# --------------------------------------------------
# 22. Risk Analysis
# --------------------------------------------------

st.subheader("TCS Stock Risk Analysis")

try:

    benchmark_data = yf.download(
        "^NSEI",
        period="1y",
        progress=False,
        auto_adjust=True
    )

    if benchmark_data.empty:

        st.warning(
            "Unable to download NIFTY 50 data for risk analysis."
        )

    else:

        nifty_close = benchmark_data["Close"]

        if isinstance(nifty_close, pd.DataFrame):
            nifty_close = nifty_close.iloc[:, 0]

        tcs_close = df["Close"]

        tcs_returns = tcs_close.pct_change().dropna()
        nifty_returns = nifty_close.pct_change().dropna()

        returns_df = pd.concat(
            [
                tcs_returns.rename("TCS"),
                nifty_returns.rename("NIFTY")
            ],
            axis=1
        ).dropna()

        if len(returns_df) < 30:

            st.warning(
                "Not enough matching data for risk analysis."
            )

        else:

            # Last 30 trading days

            recent_returns = returns_df.tail(30)

            # Annualized volatility based on last 30 trading days

            volatility = (
                recent_returns["TCS"].std()
                * np.sqrt(252)
                * 100
            )

            # Beta using available one-year matching data

            nifty_variance = returns_df["NIFTY"].var()

            if nifty_variance != 0:

                beta = (
                    returns_df["TCS"].cov(
                        returns_df["NIFTY"]
                    )
                    / nifty_variance
                )

            else:

                beta = 0

            # Historical 95% one-day Value at Risk

            daily_loss_limit = (
                -returns_df["TCS"].quantile(0.05)
                * latest_close
            )

            var_95 = max(0, daily_loss_limit)

            # Sharpe Ratio

            annual_return = (
                returns_df["TCS"].mean() * 252
            )

            annual_volatility = (
                returns_df["TCS"].std()
                * np.sqrt(252)
            )

            # Assumed annual risk-free rate: 6%

            risk_free_rate = 0.06

            if annual_volatility != 0:

                sharpe_ratio = (
                    annual_return - risk_free_rate
                ) / annual_volatility

            else:

                sharpe_ratio = 0

            # Display Risk Metrics

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Volatility (30 Days)",
                str(round(volatility, 2)) + "%"
            )

            col2.metric(
                "Beta",
                round(beta, 2)
            )

            col3.metric(
                "VaR (95%)",
                "₹" + str(round(var_95, 2))
            )

            col4.metric(
                "Sharpe Ratio",
                round(sharpe_ratio, 2)
            )

            # Volatility Chart

            st.subheader("TCS Daily Return Volatility")

            volatility_fig = go.Figure()

            volatility_fig.add_trace(
                go.Scatter(
                    x=recent_returns.index,
                    y=recent_returns["TCS"] * 100,
                    mode="lines",
                    name="Daily Returns",
                    line=dict(
                        color="#38BDF8",
                        width=2
                    )
                )
            )

            volatility_fig.update_layout(
                title="TCS Daily Returns - Last 30 Trading Days",
                xaxis_title="Date",
                yaxis_title="Daily Return (%)",
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(
                volatility_fig,
                width="stretch"
            )

            st.caption(
                "Risk metrics are historical estimates, not guarantees "
                "of future performance. Beta uses NIFTY 50 as the "
                "benchmark. VaR is a historical one-day 95% estimate. "
                "Sharpe Ratio assumes a 6% annual risk-free rate."
            )

except Exception as error:

    st.error(
        "Unable to calculate risk metrics. "
        "Please check your internet connection and stock data."
    )

    st.caption(str(error))


# --------------------------------------------------
# 23. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Note: This application is for educational purposes only. "
    "Stock price predictions are not guaranteed."
)
