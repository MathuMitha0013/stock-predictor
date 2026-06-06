import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from data import get_stock_data, add_features
from model import train_ml_models, train_lstm

# ── Custom CSS for Professional & Humanized UI ───────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #0f1419 0%, #1a2332 100%);
    }
    
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #1e3a5f 0%, #2d5a87 100%);
        padding: 20px 30px;
        border-radius: 15px;
        margin-bottom: 25px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    .main-header p {
        color: #a0b4c8 !important;
        font-size: 1rem !important;
        margin: 8px 0 0 0 !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
        border-right: 1px solid #30363d;
    }
    .sidebar-title {
        color: #58a6ff !important;
        font-size: 1.3rem !important;
        font-weight: 600 !important;
        padding: 15px 0 20px 0 !important;
        border-bottom: 1px solid #30363d;
        margin-bottom: 20px !important;
    }
    
    /* KPI Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #1a2332 0%, #21262d 100%);
        border-radius: 12px;
        padding: 18px 15px;
        border: 1px solid #30363d;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(88, 166, 255, 0.15);
        border-color: #58a6ff;
    }
    div[data-testid="stMetric"] label {
        color: #8b949e !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.5rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        font-size: 0.9rem !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0d1117;
        border-radius: 12px;
        padding: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        padding: 12px 24px;
        color: #8b949e;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #238636 0%, #2ea043 100%) !important;
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #238636 0%, #2ea043 100%);
        border: none;
        border-radius: 8px;
        color: white;
        font-weight: 600;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(35, 134, 54, 0.4);
    }
    
    /* Popular stocks buttons */
    .stButton > button[kind="secondary"] {
        background: linear-gradient(145deg, #21262d 0%, #161b22 100%);
        border: 1px solid #30363d;
        color: #58a6ff;
    }
    .stButton > button[kind="secondary"]:hover {    
        border-color: #58a6ff;
        background: linear-gradient(145deg, #30363d 0%, #21262d 100%);
    }
    
    /* Input fields */
    .stTextInput > div > div input,
    .stSelectbox > div > div div[role="combobox"] {
        background: #0d1117 !important;
        border: 1px solid #30363d !important;
        color: #ffffff !important;
        border-radius: 8px;
    }
    .stTextInput > div > div input:focus,
    .stSelectbox > div > div div[role="combobox"]:focus {
        border-color: #58a6ff !important;
        box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.1) !important;
    }
    
    /* Dataframe styling */
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #30363d;
    }
    
    /* Spinner */
    .stSpinner {
        padding: 30px;
    }
    
    /* Section headers */
    h2 {
        color: #f0f6fc !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #238636;
        padding-bottom: 10px;
        margin-bottom: 20px !important;
    }
    
    /* Plotly charts */
    js-plotly-plot .plotly .main-svg {
        background: transparent !important;
        border-radius: 12px;
    }
</style>

<!-- Header Section -->
<div class="main-header">
    <h1>📈 Stock Price Predictor</h1>
    <p>AI-Powered Stock Analysis & Price Predictions</p>
</div>

<!-- Font Awesome Icons -->
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
""", unsafe_allow_html=True)

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for stock ticker
if 'ticker' not in st.session_state:
    st.session_state.ticker = "AAPL"

# ── Sidebar ───────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-title"><i class="fas fa-cog"></i> Settings</p>', unsafe_allow_html=True)
    
    # Stock ticker input
    ticker = st.text_input("Stock Ticker", value=st.session_state.ticker, 
                         help="Enter any stock symbol (e.g., AAPL, GOOGL)")
    st.session_state.ticker = ticker
    
    # Time period selector
    period = st.selectbox("Time Period", ["1y", "2y", "5y"], index=1,
                         help="Select historical data range")
    
    st.markdown("---")
    
    # Popular stocks section
    st.markdown('<p style="color:#58a6ff;font-weight:600;margin-bottom:15px;"><i class="fas fa-star"></i> Popular Stocks</p>', 
                unsafe_allow_html=True)
    
    popular = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NVDA", "JPM"]
    cols = st.columns(2)
    for i, t in enumerate(popular):
        if cols[i % 2].button(t, use_container_width=True):
            st.session_state.ticker = t
            st.rerun()
    
    st.markdown("---")
    
    # Quick stats in sidebar
    st.markdown('<p style="color:#58a6ff;font-weight:600;margin-bottom:15px;"><i class="fas fa-chart-line"></i> Quick Stats</p>', 
                unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────
with st.spinner("📊 Fetching stock data..."):
    df_raw = get_stock_data(st.session_state.ticker, period)
    df = add_features(df_raw.copy())

# ── KPI Cards ─────────────────────────────────────────
current_price = df_raw['Close'].iloc[-1]
price_change = df_raw['Close'].iloc[-1] - df_raw['Close'].iloc[-2]
pct_change = (price_change / df_raw['Close'].iloc[-2]) * 100

# Determine trend direction
trend_icon = "📈" if price_change >= 0 else "📉"
trend_color = "#2ea043" if price_change >= 0 else "#da3633"

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label=f"💵 {st.session_state.ticker} Price",
        value=f"${current_price:,.2f}",
        delta=None
    )

with col2:
    st.metric(
        label="📊 Daily Change",
        value=f"${price_change:,.2f}",
        delta=f"{pct_change:+.2f}%",
        delta_color="normal"
    )

with col3:
    st.metric(
        label="🔺 52W High",
        value=f"${df_raw['Close'].max():,.2f}",
        delta=None
    )

with col4:
    st.metric(
        label="🔻 52W Low",
        value=f"${df_raw['Close'].min():,.2f}",
        delta=None
    )

# ── Tabs ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Price Chart",
    "🤖 ML Predictions",
    "🧠 LSTM Model",
    "📈 Indicators"
])

# Tab 1 — Interactive Price Chart
with tab1:
    st.markdown("### Candlestick Price History")
    
    # Create candlestick chart
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df_raw['Date'],
        open=df_raw['Open'],
        high=df_raw['High'],
        low=df_raw['Low'],
        close=df_raw['Close'],
        name='Price',
        increasing_line_color='#2ea043',
        decreasing_line_color='#da3633'
    ))
    
    fig.update_layout(
        title={
            'text': f'{st.session_state.ticker} Stock Price',
            'font': {'size': 20, 'color': '#ffffff'}
        },
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            showgrid=True,
            gridcolor='rgba(48, 54, 61, 0.5)',
            tickformat='%b %Y'
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='rgba(48, 54, 61, 0.5)',
            tickprefix='$'
        ),
        height=500,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Additional price info
    st.markdown("### 📋 Price Summary")
    summary_cols = st.columns(4)
    with summary_cols[0]:
        st.info(f"**Open:** ${df_raw['Open'].iloc[-1]:,.2f}")
    with summary_cols[1]:
        st.info(f"**High:** ${df_raw['High'].iloc[-1]:,.2f}")
    with summary_cols[2]:
        st.info(f"**Low:** ${df_raw['Low'].iloc[-1]:,.2f}")
    with summary_cols[3]:
        st.info(f"**Volume:** {df_raw['Volume'].iloc[-1]:,.0f}")

# Tab 2 — ML Predictions
with tab2:
    st.markdown("### 🤖 Machine Learning Models")
    st.caption("Compare different ML algorithms to find the best predictor")
    
    with st.spinner("🔄 Training ML models..."):
        results, X_test, y_test = train_ml_models(df)

    # Model performance metrics
    st.markdown("#### Model Performance")
    
    # Create metrics dataframe with styled rendering
    metrics_data = []
    for name, r in results.items():
        mae_val = r['mae']
        r2_val = r['r2']
        metrics_data.append({
            'Model': name,
            'MAE ($)': f"${mae_val:,.2f}",
            'R² Score': f"{r2_val:.4f}",
            'Accuracy': f"{r2_val*100:.1f}%"
        })
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    # Best model predictions chart
    best = max(results, key=lambda x: results[x]['r2'])
    
    st.markdown(f"#### 📊 Best Model: {best}")
    st.caption(f"Showing predictions from the highest performing model (R² = {results[best]['r2']:.4f})")
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        y=results[best]['actual'].values,
        name='Actual',
        line=dict(color='#58a6ff', width=2)
    ))
    fig2.add_trace(go.Scatter(
        y=results[best]['predictions'],
        name=f'{best} Predicted',
        line=dict(color='#f0883e', width=2, dash='dot')
    ))
    
    fig2.update_layout(
        title="Actual vs Predicted Prices",
        xaxis_title="Test Sample",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig2, use_container_width=True)

# Tab 3 — LSTM Deep Learning
with tab3:
    st.markdown("### 🧠 LSTM Deep Learning")
    st.caption("Neural network predictions using Long Short-Term Memory")
    
    with st.spinner("🔄 Training LSTM model (this may take a minute)..."):
        preds, actual, lstm_model, scaler = train_lstm(df)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        y=actual.flatten(),
        name='Actual Price',
        line=dict(color='#58a6ff', width=2)
    ))
    fig3.add_trace(go.Scatter(
        y=preds.flatten(),
        name='LSTM Prediction',
        line=dict(color='#f85149', width=2, dash='dot')
    ))
    
    fig3.update_layout(
        title="LSTM Model: Predicted vs Actual",
        xaxis_title="Time Steps",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig3, use_container_width=True)
    
    # LSTM Info
    st.info("💡 LSTM (Long Short-Term Memory) networks are particularly good at capturing long-term dependencies in time series data.")

# Tab 4 — Technical Indicators
with tab4:
    st.markdown("### 📈 Technical Indicators")
    st.caption("Moving averages and momentum indicators")
    
    # Moving Averages Chart
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=df['Date'] if 'Date' in df.columns else df.index,
        y=df['Close'],
        name='Close Price',
        line=dict(color='#8b949e', width=2)
    ))
    fig4.add_trace(go.Scatter(
        x=df['Date'] if 'Date' in df.columns else df.index,
        y=df['MA_7'],
        name='MA 7 (Fast)',
        line=dict(color='#2ea043', width=1.5)
    ))
    fig4.add_trace(go.Scatter(
        x=df['Date'] if 'Date' in df.columns else df.index,
        y=df['MA_21'],
        name='MA 21 (Medium)',
        line=dict(color='#58a6ff', width=1.5)
    ))
    fig4.add_trace(go.Scatter(
        x=df['Date'] if 'Date' in df.columns else df.index,
        y=df['MA_50'],
        name='MA 50 (Slow)',
        line=dict(color='#f0883e', width=1.5)
    ))
    
    fig4.update_layout(
        title="Moving Averages",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig4, use_container_width=True)
    
    # RSI Chart
    st.markdown("### RSI Indicator")
    fig5 = px.line(df, y='RSI', title='Relative Strength Index')
    fig5.add_hline(y=70, line_color='#da3633', line_dash='dash', 
                  annotation_text='Overbought', annotation_position="top right")
    fig5.add_hline(y=30, line_color='#2ea043', line_dash='dash', 
                  annotation_text='Oversold', annotation_position="bottom right")
    
    fig5.update_layout(
        title="RSI (14-period)",
        yaxis_title="RSI Value",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        yaxis=dict(range=[0, 100])
    )
    
    st.plotly_chart(fig5, use_container_width=True)
    
    # RSI Interpretation
    latest_rsi = df['RSI'].iloc[-1]
    if latest_rsi > 70:
        rsi_signal = "🔴 Overbought - Possible pullback expected"
    elif latest_rsi < 30:
        rsi_signal = "🟢 Oversold - Possible bounce expected"
    else:
        rsi_signal = "⚪ Neutral - No extreme signals"
    
    st.success(f"**Current RSI: {latest_rsi:.1f}** — {rsi_signal}")

# ── Footer ──────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8b949e;padding:20px;">
    <p>📊 Stock Price Predictor | Powered by Machine Learning & Deep Learning</p>
    <p style="font-size:0.8rem;">Built with Streamlit, TensorFlow, and Plotly</p>
</div>
""", unsafe_allow_html=True)