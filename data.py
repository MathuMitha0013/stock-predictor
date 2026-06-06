import yfinance as yf
import pandas as pd
import numpy as np

def get_stock_data(ticker='AAPL', period='2y'):
    """Fetch stock data from Yahoo Finance"""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df.reset_index(inplace=True)
    return df

def add_features(df):
    """Add technical indicators as ML features"""
    
    # Moving Averages
    df['MA_7']  = df['Close'].rolling(window=7).mean()
    df['MA_21'] = df['Close'].rolling(window=21).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    
    # Daily Return
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Volatility (7-day rolling std)
    df['Volatility'] = df['Close'].rolling(window=7).std()
    
    # Price momentum
    df['Momentum'] = df['Close'] - df['Close'].shift(5)
    
    # Volume change
    df['Volume_Change'] = df['Volume'].pct_change()
    
    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Target: next day price
    df['Target'] = df['Close'].shift(-1)
    
    df.dropna(inplace=True)
    return df