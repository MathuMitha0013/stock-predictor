# 📈 Stock Price Predictor

A professional AI-powered stock analysis and price prediction web application built with Streamlit, Machine Learning, and Deep Learning.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red?style=flat&logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange?style=flat&logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Features

- **📊 Interactive Price Charts** - Beautiful candlestick charts with zoom and pan
- **🤖 Machine Learning Models** - Linear Regression, Random Forest, Gradient Boosting
- **🧠 LSTM Deep Learning** - Neural network for time series prediction
- **📈 Technical Indicators** - Moving Averages (MA 7/21/50), RSI
- **💱 Real-time Data** - Live stock data from Yahoo Finance
- **🎨 Professional UI** - Modern dark theme with smooth animations

## 🚀 Getting Started

### Prerequisites

- Python 3.11 or higher
- pip or conda package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/stock-predictor.git
   cd stock-predictor
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   # Using venv
   python -m venv venv
   
   # Activate on Windows
   .\venv\Scripts\activate
   
   # Activate on macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📖 How to Use

### 1. Select a Stock
- Enter any stock ticker symbol (e.g., AAPL, GOOGL, TSLA)
- Or click on popular stocks in the sidebar

### 2. Choose Time Period
- 1 Year (1y)
- 2 Years (2y) - Default
- 5 Years (5y)

### 3. Explore the Tabs

| Tab | Description |
|-----|-------------|
| 📊 Price Chart | Interactive candlestick chart with OHLC data |
| 🤖 ML Predictions | Compare ML models and their accuracy |
| 🧠 LSTM Model | Deep learning price predictions |
| 📈 Indicators | Moving averages and RSI analysis |

## 🏗️ Project Structure

```
stock-predictor/
├── app.py           # Main Streamlit application
├── data.py          # Data fetching & feature engineering
├── model.py         # ML & LSTM models
├── requirements.txt # Python dependencies
└── README.md       # This file
```

## 🔧 Tech Stack

| Technology | Purpose |
|------------|---------|
| **Streamlit** | Web UI Framework |
| **Plotly** | Interactive Charts |
| **Pandas** | Data Manipulation |
| **Scikit-learn** | Machine Learning |
| **TensorFlow/Keras** | Deep Learning (LSTM) |
| **Yahoo Finance** | Stock Data API |

## 📊 Model Performance

The app compares multiple models:

- **Linear Regression** - Baseline model
- **Random Forest** - Ensemble tree-based model
- **Gradient Boosting** - Advanced ensemble model
- **LSTM** - Deep learning for time series

Metrics displayed:
- MAE (Mean Absolute Error)
- R² Score
- Accuracy percentage

## 🎨 UI Features

- **Dark Theme** - Professional dark color scheme
- **Gradient Backgrounds** - Subtle modern gradients
- **Animated Cards** - Smooth hover effects
- **Responsive Layout** - Works on all screen sizes
- **Custom Fonts** - Inter font family

## ⚠️ Disclaimer

> This is for educational purposes only. Stock predictions are not financial advice. Past performance does not guarantee future results.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Yahoo Finance](https://finance.yahoo.com/) for stock data
- [Streamlit](https://streamlit.io/) for the amazing web framework
- [Plotly](https://plotly.com/) for beautiful charts

## 🔗 Useful Links

- [Streamlit Documentation](https://docs.streamlit.io/)
- [TensorFlow Keras API](https://www.tensorflow.org/api_docs/python/tf/keras)
- [Plotly Python](https://plotly.com/python/)
- [Yahoo Finance API](https://pypi.org/project/yfinance/)

---

<div align="center">

**Made with ❤️ using Streamlit**

[⬆ Back to top](#stock-price-predictor)

</div>