
import yfinance as yf
from pathlib import Path

ticker = "TCS.NS"

data = yf.download(
    ticker,
    start="2015-01-01",
    progress=False
)

# Create the raw data folder path
project_dir = Path(__file__).resolve().parent.parent
raw_data_path = project_dir / "data" / "raw"

# Save stock data as CSV
file_path = raw_data_path / "tcs_stock_data.csv"

data.to_csv(file_path)

print("TCS stock data downloaded successfully!")
print("Total records:", len(data))
print("Saved location:", file_path)
