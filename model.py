import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ── Traditional ML Models ──────────────────────────────

def train_ml_models(df):
    features = ['Open','High','Low','Close','Volume',
                'MA_7','MA_21','MA_50','Daily_Return',
                'Volatility','Momentum','RSI']
    
    X = df[features]
    y = df['Target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    models = {
        'Linear Regression'    : LinearRegression(),
        'Random Forest'        : RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting'    : GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            'model'     : model,
            'predictions': preds,
            'actual'    : y_test,
            'mae'       : mean_absolute_error(y_test, preds),
            'r2'        : r2_score(y_test, preds)
        }
    
    return results, X_test, y_test

# ── LSTM Deep Learning Model ───────────────────────────

def train_lstm(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Close']])
    
    # Create sequences (60-day window)
    X, y = [], []
    for i in range(60, len(scaled) - 1):
        X.append(scaled[i-60:i, 0])
        y.append(scaled[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Build LSTM
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, 
              batch_size=32, epochs=10, 
              validation_data=(X_test, y_test), 
              verbose=0)
    
    # Inverse transform predictions
    preds  = scaler.inverse_transform(model.predict(X_test))
    actual = scaler.inverse_transform(y_test.reshape(-1,1))
    
    return preds, actual, model, scaler