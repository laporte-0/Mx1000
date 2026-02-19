# 🔮 Mx1000 — AI-Powered Crypto Trading Analyzer

An intelligent cryptocurrency market analysis tool that combines **technical analysis**, **machine learning predictions**, and **portfolio management** to help you make better trading decisions.

## What It Does

| Feature | Description |
|---|---|
| 📊 **Technical Analysis** | Computes RSI, MACD, Bollinger Bands, SMA/EMA, Stochastic, ATR, OBV, ADX, and more |
| 🤖 **AI Predictions** | XGBoost ML model trained on 50+ features to predict price direction |
| 🚦 **Trading Signals** | Generates BUY/SELL/HOLD signals with confidence scores and entry/exit levels |
| 💼 **Portfolio Tracker** | Track your holdings, view P&L, and get portfolio-specific recommendations |
| 📈 **Interactive Dashboard** | Streamlit web UI with candlestick charts and real-time analysis |
| 🌐 **REST API** | FastAPI backend for integration with other tools or bots |
| 💻 **CLI** | Command-line interface for quick analysis from the terminal |

## Architecture

```
Mx1000/
├── run.py                    # CLI entry point
├── config/
│   └── settings.py           # Configuration (loaded from .env)
├── src/
│   ├── main.py               # Core engine (orchestrates everything)
│   ├── data/
│   │   ├── fetcher.py        # Exchange data fetching (via ccxt)
│   │   └── models.py         # Data models (Pydantic)
│   ├── analysis/
│   │   ├── technical.py      # Technical indicator calculations
│   │   └── signals.py        # Signal generation (weighted scoring)
│   ├── ai/
│   │   ├── features.py       # ML feature engineering
│   │   └── predictor.py      # XGBoost price predictor
│   ├── portfolio/
│   │   └── manager.py        # Portfolio tracking
│   ├── api/
│   │   └── routes.py         # FastAPI REST endpoints
│   └── dashboard/
│       └── app.py            # Streamlit web dashboard
├── models/                   # Saved ML models (auto-created)
├── data/                     # Portfolio data (auto-created)
└── requirements.txt
```

## Quick Start

### 1. Install Dependencies

```bash
cd Mx1000
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure (Optional)

```bash
cp .env.example .env
# Edit .env to set your preferences (defaults work fine)
```

### 3. Run Analysis

```bash
# Analyze Bitcoin
python run.py analyze BTC/USDT --timeframe 4h

# Scan top pairs
python run.py scan

# Train the AI model
python run.py train BTC/USDT --timeframe 1h

# Start the web dashboard
python run.py dashboard

# Start the API server
python run.py api
```

## Usage Examples

### CLI — Analyze a Pair
```bash
python run.py analyze ETH/USDT --timeframe 1h
```
Output:
```
╭──── 🔮 ETH/USDT Signal ────╮
│ BUY  —  Confidence: 72%     │
╰──────────────────────────────╯
┌─────────────┬──────────────┐
│ Metric      │ Value        │
├─────────────┼──────────────┤
│ Price       │ $3,450.00    │
│ RSI (14)    │ 38.2         │
│ Entry       │ $3,450.00    │
│ Stop Loss   │ $3,380.00    │
│ Take Profit │ $3,590.00    │
│ AI Predict  │ UP (68%)     │
└─────────────┴──────────────┘
```

### CLI — Quick Scan
```bash
python run.py scan --pairs BTC/USDT,ETH/USDT,SOL/USDT
```

### Web Dashboard
```bash
python run.py dashboard
# Opens at http://localhost:8501
```

### REST API
```bash
python run.py api
# API docs at http://localhost:8000/docs

# Analyze a pair
curl http://localhost:8000/analyze/BTC_USDT?timeframe=4h

# Scan market
curl http://localhost:8000/scan

# Train model
curl -X POST http://localhost:8000/train/BTC_USDT?timeframe=1h
```

## How the Signal System Works

The signal generator uses a **weighted scoring system** across 5 categories:

| Category | Weight | What It Checks |
|---|---|---|
| **Trend** | 25% | SMA crossovers, price vs MAs, ADX strength |
| **Momentum** | 25% | RSI levels, MACD crossover, Stochastic |
| **Volatility** | 15% | Bollinger Band position, squeeze detection |
| **Volume** | 10% | Volume spikes, OBV trend, confirmation |
| **AI** | 25% | XGBoost model prediction confidence |

Each category produces a score from **-1** (strong sell) to **+1** (strong buy). The weighted average determines the final signal:

| Score Range | Signal |
|---|---|
| ≥ +0.5 | 🟢🟢 STRONG BUY |
| +0.2 to +0.5 | 🟢 BUY |
| -0.2 to +0.2 | 🟡 HOLD |
| -0.5 to -0.2 | 🔴 SELL |
| ≤ -0.5 | 🔴🔴 STRONG SELL |

## How the AI Model Works

1. **Feature Engineering** — Creates 50+ features from raw price data:
   - Price returns (1, 3, 5, 10 periods)
   - Candle patterns (body size, shadows)
   - All technical indicators + their lag values
   - Statistical features (z-scores, rolling volatility)

2. **Training** — Uses XGBoost with time-series cross-validation (no data leakage):
   - 5-fold TimeSeriesSplit
   - Predicts if price goes UP or DOWN in next 5 candles
   - Reports accuracy across all folds

3. **Prediction** — Outputs direction + confidence score

## Key Technologies

- **Python 3.10+**
- **ccxt** — Universal crypto exchange library (Binance, Coinbase, Kraken, etc.)
- **XGBoost + scikit-learn** — Machine learning
- **pandas + numpy** — Data processing
- **FastAPI** — REST API
- **Streamlit + Plotly** — Interactive web dashboard
- **Pydantic** — Data validation
- **loguru** — Logging
- **rich** — Beautiful CLI output

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It is NOT financial advice. Cryptocurrency trading involves significant risk. Always do your own research and never invest more than you can afford to lose.

---

Built with 🔮 by Mx1000
