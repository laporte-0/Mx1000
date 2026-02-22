# Mx1000 v2 — AI-Powered Crypto Trading Analyzer

Advanced cryptocurrency analysis tool that combines **ensemble AI models**, **market regime detection**, **sentiment analysis**, **multi-timeframe confluence**, **backtesting**, and **risk management** into a single system designed to help traders make better decisions.

> **Disclaimer**: This is a research and analysis tool, not financial advice. Never risk more than you can afford to lose.

---

## What's New in v2

| Feature | v1 | v2 |
|---------|----|----|
| AI Model | Single XGBoost | Ensemble (XGBoost + RandomForest + LightGBM) |
| Training Data | 500 candles | 2000+ candles (paginated fetch) |
| Features | 56 | 104 (candle patterns, divergences, Hurst exponent) |
| Market Regime | None | Detects uptrend/downtrend/ranging/high-volatility |
| Sentiment | None | Fear & Greed Index + CoinGecko global data |
| Multi-Timeframe | None | Analyzes 15m/1h/4h/1d confluence |
| Backtesting | None | Full event-driven backtester with Sharpe, drawdown |
| Risk Management | None | Kelly criterion, circuit breakers, position sizing |
| Alerts | None | Console + log + webhook (Discord/Telegram) |
| Signal System | 5-factor weighted | 8-factor regime-adaptive with contrarian sentiment |

---

## Architecture

```
Exchange (Binance)
     │
     ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│ Data Fetcher │────▶│  Technical   │────▶│ Feature Engineer│
│ (2000+ bars) │     │  Analysis    │     │  (104 features) │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
     ┌──────────────┐                              ▼
     │   Sentiment  │─────────┐         ┌─────────────────┐
     │ (Fear&Greed) │         │         │ Ensemble AI     │
     └──────────────┘         │         │ (XGB+RF+LGBM)   │
                              │         └────────┬────────┘
     ┌──────────────┐         │                  │
     │Regime Detect │─────────┤                  │
     │(trend/range) │         │                  │
     └──────────────┘         ▼                  │
                    ┌─────────────────┐          │
     ┌──────────┐   │ Signal Generator│◀─────────┘
     │Multi-TF  │──▶│ v2 (8-factor)  │
     │Confluence │   └───────┬────────┘
     └──────────┘            │
                             ▼
                    ┌─────────────────┐     ┌──────────┐
                    │ Risk Management │────▶│  Alerts  │
                    │ (Kelly/circuit) │     │ (notify) │
                    └─────────────────┘     └──────────┘
```

---

## Quick Start

```bash
# Clone and setup
git clone git@github.com:laporte-0/Mx1000.git
cd Mx1000
python -m venv venv
source venv/bin/activate    # Linux/Mac
pip install -r requirements.txt

# Analyze a coin
python run.py analyze BTC/USDT --timeframe 4h

# Train the ensemble AI model (uses 2000+ candles)
python run.py train BTC/USDT --extended

# Analyze with AI prediction
python run.py analyze BTC/USDT

# Multi-timeframe analysis (slower, more thorough)
python run.py analyze BTC/USDT --mtf

# Backtest the strategy
python run.py backtest BTC/USDT --candles 2000

# Scan top coins
python run.py scan

# Launch web dashboard
python run.py dashboard

# Launch API server
python run.py api
```

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `analyze PAIR` | Full analysis with regime + sentiment + AI |
| `analyze PAIR --no-ai` | Analysis without AI (faster) |
| `analyze PAIR --mtf` | With multi-timeframe confluence |
| `analyze PAIR --no-sentiment` | Skip sentiment fetch |
| `train PAIR --extended` | Train ensemble with 2000+ candles |
| `train PAIR --no-extended` | Train with standard 500 candles |
| `backtest PAIR --candles 2000` | Backtest strategy on historical data |
| `scan` | Quick scan top 8 coins |
| `scan --pairs BTC/USDT,ETH/USDT` | Scan specific pairs |
| `api` | Start FastAPI server |
| `dashboard` | Start Streamlit dashboard |

---

## How It Works

### 1. Data Pipeline
Fetches up to 2000+ OHLCV candles using paginated API calls through ccxt. Supports Binance, Coinbase, Kraken, and 100+ exchanges.

### 2. Technical Analysis
Computes 15+ indicators: SMA (20/50/200), EMA (12/26), RSI, MACD, Stochastic, Bollinger Bands, ATR, OBV, VWAP, ADX, Williams %R, Support/Resistance levels.

### 3. Market Regime Detection
Classifies the market into: STRONG_UPTREND, UPTREND, RANGING, DOWNTREND, STRONG_DOWNTREND, or HIGH_VOLATILITY. Uses ADX, SMA slopes, higher-highs/lower-lows structure, and volatility ratio. The signal generator adapts its thresholds based on regime.

### 4. Sentiment Analysis
Fetches the Fear & Greed Index (alternative.me) and global crypto data (CoinGecko). Uses **contrarian logic** at extremes: Extreme Fear = bullish, Extreme Greed = bearish. Neutral sentiment defers to technical signals.

### 5. Multi-Timeframe Confluence
Analyzes across 15m, 1h, 4h, and 1d timeframes. Higher timeframes set the trend bias, lower timeframes refine entry timing. Strong agreement across timeframes = high confidence. Disagreement = reduce position or stay out.

### 6. Ensemble AI Model
Three models vote together (soft voting):
- **XGBoost**: Gradient boosting — captures complex patterns
- **Random Forest**: Bagging — reduces overfitting
- **LightGBM**: Fast gradient boosting — handles many features

Trained on 104 features including Hurst exponent, candle patterns (doji, hammer, engulfing), RSI/MACD divergences, Bollinger squeeze, and more. Uses walk-forward time-series cross-validation (no data leakage).

### 7. Signal Generation (v2)
Eight-factor weighted scoring:

| Factor | Weight | Source |
|--------|--------|--------|
| Trend | 15% | SMA/EMA alignment, ADX |
| Momentum | 15% | RSI, MACD, Stochastic |
| Volatility | 10% | Bollinger Band position |
| Volume | 5% | Volume ratio, OBV |
| AI Ensemble | 20% | 3-model prediction |
| Market Regime | 15% | Regime detector |
| Sentiment | 10% | Fear & Greed (contrarian) |
| Multi-TF | 10% | Cross-timeframe confluence |

**Regime-adaptive thresholds**: In dangerous markets (downtrend, high volatility), the system requires stronger signals to act, making it harder to enter risky trades.

### 8. Risk Management
- **Kelly Criterion**: Mathematically optimal position sizing
- **ATR-based stops**: Dynamic stop-loss/take-profit adjusted per regime
- **Circuit breakers**: Auto-stops trading at max drawdown or daily loss limit
- **Regime multipliers**: Positions reduced in downtrends (50%) and crashes (25%)
- **Confidence scaling**: Low confidence = smaller positions

### 9. Backtesting
Event-driven backtester that processes candle-by-candle with realistic conditions:
- Commission (0.1%) and slippage (0.05%) included
- No lookahead bias — only uses data available at each point
- Reports: Win rate, Sharpe ratio, max drawdown, profit factor, expectancy

### 10. Alerts
Configurable notification system:
- Price level alerts (e.g., "alert me when BTC hits $70k")
- Signal alerts (e.g., "notify on any STRONG_BUY")
- Risk warnings (circuit breaker triggers)
- Regime change alerts
- Supports: Console, log files, webhooks (Discord/Telegram/Slack)

---

## Project Structure

```
Mx1000/
├── config/
│   └── settings.py              # App configuration (Pydantic)
├── src/
│   ├── data/
│   │   ├── fetcher.py           # Exchange data fetcher (v2: paginated)
│   │   └── models.py            # Data models (Pydantic)
│   ├── analysis/
│   │   ├── technical.py         # Technical indicators (15+)
│   │   ├── signals.py           # Signal generator v1
│   │   ├── signals_v2.py        # Signal generator v2 (8-factor)
│   │   ├── regime.py            # Market regime detector
│   │   ├── sentiment.py         # Sentiment analyzer (F&G)
│   │   └── multi_timeframe.py   # Multi-TF confluence
│   ├── ai/
│   │   ├── features.py          # Feature engineering v1
│   │   ├── features_v2.py       # Feature engineering v2 (104 features)
│   │   ├── predictor.py         # XGBoost predictor v1
│   │   └── ensemble_predictor.py # Ensemble predictor v2
│   ├── backtesting/
│   │   └── engine.py            # Event-driven backtester
│   ├── risk/
│   │   └── manager.py           # Risk management (Kelly, circuit breakers)
│   ├── alerts/
│   │   └── manager.py           # Alert system (console/log/webhook)
│   ├── portfolio/
│   │   └── manager.py           # Portfolio tracker
│   ├── api/
│   │   └── routes.py            # FastAPI REST endpoints
│   ├── dashboard/
│   │   └── app.py               # Streamlit web dashboard
│   ├── main.py                  # Engine v1
│   └── main_v2.py               # Engine v2 (full pipeline)
├── models/                      # Saved ML models (.joblib)
├── logs/                        # Alert logs
├── tests/
├── run.py                       # CLI entry point
├── requirements.txt
└── README.md
```

---

## Requirements

- Python 3.10+
- No API keys needed (uses public exchange data)
- Optional: Binance API keys in `.env` for authenticated endpoints

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| Exchange API | ccxt |
| ML Models | XGBoost, scikit-learn, LightGBM |
| Data | pandas, numpy |
| Web API | FastAPI, uvicorn |
| Dashboard | Streamlit, Plotly |
| CLI | Rich (colored output) |
| Config | Pydantic Settings |
| Logging | Loguru |

---

## License

MIT
