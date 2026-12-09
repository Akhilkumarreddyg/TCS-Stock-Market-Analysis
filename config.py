
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Stock configuration
TICKER = "TCS.NS"
STOCK_NAME = "Tata Consultancy Services"
EXCHANGE = "NSE"

# Historical data period
START_DATE = "2015-01-01"
