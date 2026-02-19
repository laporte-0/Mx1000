"""
Mx1000 - Streamlit Dashboard
Visual interface for market analysis, signals, and portfolio tracking.
Run with: streamlit run src/dashboard/app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime

from src.main import Mx1000Engine
from src.portfolio.manager import PortfolioManager
from config.settings import get_settings


# =============================================
#  PAGE CONFIG
# =============================================

st.set_page_config(
    page_title="Mx1000 - AI Crypto Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .signal-strong-buy { color: #00ff88; font-size: 2em; font-weight: bold; }
    .signal-buy { color: #66ff99; font-size: 2em; font-weight: bold; }
    .signal-hold { color: #ffcc00; font-size: 2em; font-weight: bold; }
    .signal-sell { color: #ff6666; font-size: 2em; font-weight: bold; }
    .signal-strong-sell { color: #ff0000; font-size: 2em; font-weight: bold; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)


# =============================================
#  CACHED ENGINE
# =============================================

@st.cache_resource
def get_engine():
    return Mx1000Engine()


@st.cache_resource
def get_portfolio_manager():
    engine = get_engine()
    return PortfolioManager(engine.fetcher)


# =============================================
#  SIDEBAR
# =============================================

st.sidebar.title("🔮 Mx1000")
st.sidebar.markdown("**AI Crypto Trading Analyzer**")
st.sidebar.divider()

settings = get_settings()

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["📊 Market Analysis", "🔍 Multi-Pair Scan", "💼 Portfolio", "🤖 AI Training"],
    index=0,
)

st.sidebar.divider()

# Pair selector
pair = st.sidebar.selectbox(
    "Trading Pair",
    settings.popular_pairs,
    index=settings.popular_pairs.index(settings.default_pair)
    if settings.default_pair in settings.popular_pairs
    else 0,
)

timeframe = st.sidebar.selectbox(
    "Timeframe",
    settings.valid_timeframes,
    index=settings.valid_timeframes.index(settings.default_timeframe)
    if settings.default_timeframe in settings.valid_timeframes
    else 4,
)

use_ai = st.sidebar.checkbox("Use AI Prediction", value=True)


# =============================================
#  CHART BUILDER
# =============================================

def build_chart(df: pd.DataFrame, pair: str, indicators):
    """Build an interactive candlestick chart with indicators."""
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=[pair, "RSI (14)", "MACD", "Volume"],
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#00ff88",
            decreasing_line_color="#ff4444",
        ),
        row=1, col=1,
    )

    # Bollinger Bands
    if "bb_upper" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["bb_upper"], name="BB Upper",
                       line=dict(color="rgba(173,216,230,0.3)", width=1)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["bb_lower"], name="BB Lower",
                       line=dict(color="rgba(173,216,230,0.3)", width=1),
                       fill="tonexty", fillcolor="rgba(173,216,230,0.05)"),
            row=1, col=1,
        )

    # Moving averages
    for ma, color in [("sma_20", "#ffcc00"), ("sma_50", "#ff6600"), ("sma_200", "#cc00ff")]:
        if ma in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[ma], name=ma.upper(),
                           line=dict(color=color, width=1)),
                row=1, col=1,
            )

    # RSI
    if "rsi_14" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["rsi_14"], name="RSI",
                       line=dict(color="#ffcc00", width=1.5)),
            row=2, col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # MACD
    if "macd" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["macd"], name="MACD",
                       line=dict(color="#00ccff", width=1.5)),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["macd_signal"], name="Signal",
                       line=dict(color="#ff6600", width=1)),
            row=3, col=1,
        )
        colors = ["#00ff88" if v >= 0 else "#ff4444" for v in df["macd_histogram"]]
        fig.add_trace(
            go.Bar(x=df.index, y=df["macd_histogram"], name="Histogram",
                   marker_color=colors),
            row=3, col=1,
        )

    # Volume
    colors = ["#00ff88" if c >= o else "#ff4444"
              for c, o in zip(df["close"], df["open"])]
    fig.add_trace(
        go.Bar(x=df.index, y=df["volume"], name="Volume", marker_color=colors),
        row=4, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=900,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=50, t=80, b=50),
    )

    return fig


# =============================================
#  PAGE: MARKET ANALYSIS
# =============================================

if page == "📊 Market Analysis":
    st.title(f"📊 {pair} Analysis")

    if st.sidebar.button("🔄 Analyze Now", use_container_width=True, type="primary"):
        with st.spinner(f"Analyzing {pair} on {timeframe}..."):
            try:
                engine = get_engine()
                overview = engine.analyze(pair, timeframe, use_ai)

                # Store in session
                st.session_state["overview"] = overview
                st.session_state["df"] = engine.fetcher.fetch_ohlcv(pair, timeframe)
                # Re-compute indicators on stored df
                df, _ = engine.analyzer.compute_all(
                    st.session_state["df"].copy(), pair, timeframe
                )
                st.session_state["df"] = df

            except Exception as e:
                st.error(f"Error: {e}")

    if "overview" in st.session_state:
        overview = st.session_state["overview"]
        df = st.session_state["df"]

        # Metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Price", f"${overview.ticker.price:,.2f}",
                       f"{overview.ticker.change_24h:+.2f}%")
        with col2:
            rsi_val = overview.indicators.rsi_14
            st.metric("RSI (14)", f"{rsi_val:.1f}" if rsi_val else "N/A")
        with col3:
            st.metric("24h Volume", f"${overview.ticker.volume_24h:,.0f}")
        with col4:
            st.metric("ATR (14)",
                       f"${overview.indicators.atr_14:,.2f}" if overview.indicators.atr_14 else "N/A")
        with col5:
            st.metric("24h Range",
                       f"${overview.ticker.low_24h:,.0f} - ${overview.ticker.high_24h:,.0f}")

        # Signal box
        st.divider()
        sig = overview.signal
        signal_colors = {
            "STRONG_BUY": "🟢🟢",
            "BUY": "🟢",
            "HOLD": "🟡",
            "SELL": "🔴",
            "STRONG_SELL": "🔴🔴",
        }
        signal_emoji = signal_colors.get(sig.signal.value, "⚪")

        col_sig, col_pred = st.columns(2)
        with col_sig:
            st.subheader(f"{signal_emoji} Signal: {sig.signal.value}")
            st.progress(sig.confidence, text=f"Confidence: {sig.confidence:.1%}")
            if sig.entry_price:
                st.write(f"**Entry:** ${sig.entry_price:,.2f}")
            if sig.stop_loss:
                st.write(f"**Stop Loss:** ${sig.stop_loss:,.2f}")
            if sig.take_profit:
                st.write(f"**Take Profit:** ${sig.take_profit:,.2f}")

        with col_pred:
            if overview.prediction:
                p = overview.prediction
                pred_emoji = "📈" if p.predicted_direction == "UP" else "📉"
                st.subheader(f"{pred_emoji} AI Prediction: {p.predicted_direction}")
                st.progress(p.confidence, text=f"Confidence: {p.confidence:.1%}")
                st.write(f"**Predicted Change:** {p.predicted_change_pct:+.2f}%")
            else:
                st.info("AI prediction not available. Click 'Analyze Now' with AI enabled.")

        # Chart
        st.divider()
        fig = build_chart(df, pair, overview.indicators)
        st.plotly_chart(fig, use_container_width=True)

        # Reasons
        st.subheader("📋 Analysis Breakdown")
        for reason in sig.reasons:
            st.write(f"• {reason}")

    else:
        st.info("👈 Select a pair and click **Analyze Now** to get started.")


# =============================================
#  PAGE: MULTI-PAIR SCAN
# =============================================

elif page == "🔍 Multi-Pair Scan":
    st.title("🔍 Multi-Pair Market Scan")

    scan_pairs = st.multiselect(
        "Select pairs to scan",
        settings.popular_pairs,
        default=settings.popular_pairs[:6],
    )

    if st.button("🚀 Scan Now", type="primary"):
        with st.spinner("Scanning markets..."):
            engine = get_engine()
            signals = engine.quick_scan(scan_pairs)

            for p, sig in signals.items():
                signal_colors = {
                    "STRONG_BUY": "🟢🟢",
                    "BUY": "🟢",
                    "HOLD": "🟡",
                    "SELL": "🔴",
                    "STRONG_SELL": "🔴🔴",
                }
                emoji = signal_colors.get(sig.signal.value, "⚪")

                col1, col2, col3, col4 = st.columns([2, 1, 1, 3])
                with col1:
                    st.write(f"**{p}**")
                with col2:
                    st.write(f"{emoji} {sig.signal.value}")
                with col3:
                    st.write(f"{sig.confidence:.0%}")
                with col4:
                    if sig.reasons:
                        st.write(sig.reasons[0][:80])
                st.divider()


# =============================================
#  PAGE: PORTFOLIO
# =============================================

elif page == "💼 Portfolio":
    st.title("💼 Portfolio Manager")

    pm = get_portfolio_manager()

    # Add holding form
    with st.expander("➕ Add Holding"):
        col1, col2, col3 = st.columns(3)
        with col1:
            new_asset = st.text_input("Asset Symbol", placeholder="BTC")
        with col2:
            new_amount = st.number_input("Amount", min_value=0.0, step=0.01)
        with col3:
            new_price = st.number_input("Avg Buy Price ($)", min_value=0.0, step=1.0)

        if st.button("Add to Portfolio"):
            if new_asset and new_amount > 0 and new_price > 0:
                pm.add_holding(new_asset, new_amount, new_price)
                st.success(f"Added {new_amount} {new_asset} @ ${new_price}")
                st.rerun()

    # Show holdings
    if pm.holdings:
        try:
            summary = pm.get_summary()

            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Value", f"${summary.total_value_usd:,.2f}")
            with col2:
                st.metric("Total P&L", f"{summary.total_pnl_pct:+.2f}%")
            with col3:
                st.metric("Holdings", len(summary.holdings))

            st.divider()

            # Holdings table
            holdings_data = pm.list_holdings()
            for h in holdings_data:
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.write(f"**{h['asset']}**")
                with col2:
                    st.write(f"Amount: {h['amount']:.4f}")
                with col3:
                    st.write(f"Avg: ${h['avg_buy_price']:,.2f}")
                with col4:
                    if h["current_price"]:
                        st.write(f"Now: ${h['current_price']:,.2f}")
                with col5:
                    if h["pnl_pct"] is not None:
                        color = "green" if h["pnl_pct"] >= 0 else "red"
                        st.write(f":{color}[{h['pnl_pct']:+.2f}%]")
                st.divider()

        except Exception as e:
            st.error(f"Error loading portfolio: {e}")
    else:
        st.info("No holdings yet. Add your first holding above!")


# =============================================
#  PAGE: AI TRAINING
# =============================================

elif page == "🤖 AI Training":
    st.title("🤖 AI Model Training")

    st.markdown("""
    Train the AI prediction model on historical data. The model learns patterns
    from technical indicators and price action to predict future price direction.
    """)

    train_pair = st.selectbox("Pair to train on", settings.popular_pairs)
    train_tf = st.selectbox("Timeframe", settings.valid_timeframes, index=4)

    if st.button("🧠 Train Model", type="primary"):
        with st.spinner(f"Training model on {train_pair} ({train_tf})... This may take a minute."):
            try:
                engine = get_engine()
                metrics = engine.train_model(train_pair, train_tf)

                st.success("Model trained successfully!")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("CV Accuracy", f"{metrics['cv_accuracy_mean']:.2%}")
                with col2:
                    st.metric("Std Dev", f"±{metrics['cv_accuracy_std']:.2%}")
                with col3:
                    st.metric("Samples", metrics["total_samples"])

                st.subheader("Top Features")
                if "top_features" in metrics:
                    for feat, imp in metrics["top_features"].items():
                        st.write(f"• **{feat}**: {imp:.4f}")

            except Exception as e:
                st.error(f"Training failed: {e}")


# =============================================
#  FOOTER
# =============================================

st.sidebar.divider()
st.sidebar.caption(f"Mx1000 v1.0 | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
st.sidebar.caption("⚠️ Not financial advice. Use at your own risk.")
