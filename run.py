#!/usr/bin/env python3
"""
Mx1000 v2 - CLI Entry Point
AI-powered crypto trading analyzer with ensemble models, backtesting, and risk management.

Usage:
    python run.py analyze BTC/USDT --timeframe 4h
    python run.py analyze BTC/USDT --mtf           # with multi-timeframe
    python run.py scan
    python run.py train BTC/USDT --extended
    python run.py backtest BTC/USDT --candles 2000
    python run.py api
    python run.py dashboard
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

SIGNAL_COLORS = {
    "STRONG_BUY": "bold green",
    "BUY": "green",
    "HOLD": "yellow",
    "SELL": "red",
    "STRONG_SELL": "bold red",
}


def cmd_analyze(args):
    """Run full v2 analysis on a pair."""
    from src.main_v2 import Mx1000Engine

    engine = Mx1000Engine()
    overview = engine.analyze(
        args.pair,
        args.timeframe,
        use_ai=not args.no_ai,
        use_sentiment=not args.no_sentiment,
        use_mtf=args.mtf,
    )

    sig = overview.signal
    style = SIGNAL_COLORS.get(sig.signal.value, "white")

    console.print(Panel(
        f"[{style}]{sig.signal.value}[/{style}]  —  Confidence: {sig.confidence:.1%}",
        title=f"Mx1000 v2 — {overview.pair} Signal",
        border_style=style,
    ))

    table = Table(title="Analysis Details")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Price", f"${overview.ticker.price:,.2f}")
    table.add_row("24h Change", f"{overview.ticker.change_24h:+.2f}%")
    table.add_row("RSI (14)", f"{overview.indicators.rsi_14:.1f}" if overview.indicators.rsi_14 else "N/A")
    table.add_row("MACD", f"{overview.indicators.macd:.4f}" if overview.indicators.macd else "N/A")
    if sig.entry_price:
        table.add_row("Entry", f"${sig.entry_price:,.2f}")
    if sig.stop_loss:
        table.add_row("Stop Loss", f"${sig.stop_loss:,.2f}")
    if sig.take_profit:
        table.add_row("Take Profit", f"${sig.take_profit:,.2f}")
    if overview.prediction:
        table.add_row(
            "AI Ensemble",
            f"{overview.prediction.predicted_direction} ({overview.prediction.confidence:.1%})"
        )

    console.print(table)

    console.print("\n[bold]Reasons:[/bold]")
    for reason in sig.reasons[:10]:
        console.print(f"  * {reason}")


def cmd_scan(args):
    """Scan multiple pairs."""
    from src.main_v2 import Mx1000Engine

    engine = Mx1000Engine()
    pairs = args.pairs.split(",") if args.pairs else None
    signals = engine.quick_scan(pairs)

    table = Table(title="Market Scan (v2)")
    table.add_column("Pair", style="cyan", width=12)
    table.add_column("Signal", width=14)
    table.add_column("Confidence", width=12)
    table.add_column("Entry", width=12)
    table.add_column("Stop Loss", width=12)
    table.add_column("Take Profit", width=12)

    for pair, sig in signals.items():
        style = SIGNAL_COLORS.get(sig.signal.value, "white")
        table.add_row(
            pair,
            f"[{style}]{sig.signal.value}[/{style}]",
            f"{sig.confidence:.0%}",
            f"${sig.entry_price:,.2f}" if sig.entry_price else "-",
            f"${sig.stop_loss:,.2f}" if sig.stop_loss else "-",
            f"${sig.take_profit:,.2f}" if sig.take_profit else "-",
        )

    console.print(table)


def cmd_train(args):
    """Train ensemble AI model."""
    from src.main_v2 import Mx1000Engine

    engine = Mx1000Engine()
    extended = args.extended
    console.print(
        f"[bold]Training ensemble model for {args.pair} ({args.timeframe}) "
        f"{'[extended 2000+ candles]' if extended else '[standard]'}...[/bold]"
    )
    metrics = engine.train_model(args.pair, args.timeframe, extended=extended)

    console.print(Panel(
        f"Ensemble Accuracy: {metrics['ensemble_accuracy']:.2%} "
        f"(+/-{metrics['ensemble_accuracy_std']:.2%})\n"
        f"F1 Score: {metrics['ensemble_f1']:.4f}\n"
        f"Samples: {metrics['total_samples']} | Features: {metrics['num_features']}\n"
        f"Models: {', '.join(metrics.get('models', []))}",
        title="Ensemble Training Complete",
        border_style="green",
    ))

    # Per-model breakdown
    per_model = metrics.get("per_model_accuracy", {})
    if per_model:
        table = Table(title="Per-Model Accuracy")
        table.add_column("Model", style="cyan")
        table.add_column("Accuracy", style="white")
        for name, acc in per_model.items():
            table.add_row(name, f"{acc:.2%}")
        console.print(table)


def cmd_backtest(args):
    """Run backtest on historical data."""
    from src.main_v2 import Mx1000Engine

    engine = Mx1000Engine()
    console.print(
        f"[bold]Backtesting {args.pair} ({args.timeframe}) — "
        f"{args.candles} candles...[/bold]"
    )

    result = engine.backtest(args.pair, args.timeframe, args.candles)

    # Results panel
    color = "green" if float(result["total_return"].rstrip("%")) > 0 else "red"
    console.print(Panel(
        f"Win Rate: {result['win_rate']}\n"
        f"Total Return: {result['total_return']}\n"
        f"Max Drawdown: {result['max_drawdown']}\n"
        f"Sharpe Ratio: {result['sharpe_ratio']}\n"
        f"Profit Factor: {result['profit_factor']}\n"
        f"Expectancy: {result['expectancy']}\n"
        f"Trades: {result['total_trades']}\n"
        f"Avg Win: {result['avg_win']} | Avg Loss: {result['avg_loss']}\n"
        f"Capital: {result['initial_capital']} -> {result['final_capital']}",
        title=f"Backtest Results — {args.pair}",
        border_style=color,
    ))


def cmd_api(args):
    """Start the API server."""
    import uvicorn
    from config.settings import get_settings

    settings = get_settings()
    console.print(f"[bold green]Starting Mx1000 v2 API on {settings.api_host}:{settings.api_port}[/bold green]")
    uvicorn.run(
        "src.api.routes:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )


def cmd_dashboard(args):
    """Start the Streamlit dashboard."""
    from config.settings import get_settings

    settings = get_settings()
    console.print(f"[bold green]Starting Mx1000 v2 Dashboard on port {settings.dashboard_port}[/bold green]")
    os.system(f"streamlit run src/dashboard/app.py --server.port {settings.dashboard_port}")


def main():
    parser = argparse.ArgumentParser(
        description="Mx1000 v2 — AI Crypto Trading Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python run.py analyze BTC/USDT -t 4h        Full analysis\n"
            "  python run.py analyze ETH/USDT --mtf         With multi-timeframe\n"
            "  python run.py train BTC/USDT --extended       Train with 2000+ candles\n"
            "  python run.py backtest BTC/USDT -c 2000       Backtest strategy\n"
            "  python run.py scan                            Scan top coins\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze a trading pair")
    p_analyze.add_argument("pair", nargs="?", default="BTC/USDT", help="Trading pair")
    p_analyze.add_argument("--timeframe", "-t", default="1h", help="Timeframe")
    p_analyze.add_argument("--no-ai", action="store_true", help="Skip AI prediction")
    p_analyze.add_argument("--no-sentiment", action="store_true", help="Skip sentiment analysis")
    p_analyze.add_argument("--mtf", action="store_true", help="Enable multi-timeframe analysis")

    # scan
    p_scan = subparsers.add_parser("scan", help="Scan multiple pairs")
    p_scan.add_argument("--pairs", "-p", default=None, help="Comma-separated pairs")

    # train
    p_train = subparsers.add_parser("train", help="Train ensemble AI model")
    p_train.add_argument("pair", nargs="?", default="BTC/USDT")
    p_train.add_argument("--timeframe", "-t", default="1h")
    p_train.add_argument("--extended", "-e", action="store_true", default=True,
                         help="Use 2000+ candles (default: True)")
    p_train.add_argument("--no-extended", action="store_false", dest="extended",
                         help="Use standard 500 candles")

    # backtest
    p_bt = subparsers.add_parser("backtest", help="Backtest strategy on historical data")
    p_bt.add_argument("pair", nargs="?", default="BTC/USDT")
    p_bt.add_argument("--timeframe", "-t", default="1h")
    p_bt.add_argument("--candles", "-c", type=int, default=2000, help="Candles to backtest")

    # api
    subparsers.add_parser("api", help="Start the API server")

    # dashboard
    subparsers.add_parser("dashboard", help="Start the web dashboard")

    args = parser.parse_args()

    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "scan":
        cmd_scan(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "api":
        cmd_api(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    else:
        parser.print_help()
        console.print("\n[bold]Quick start:[/bold]")
        console.print("  python run.py analyze BTC/USDT --timeframe 4h")
        console.print("  python run.py train BTC/USDT --extended")
        console.print("  python run.py backtest BTC/USDT --candles 2000")
        console.print("  python run.py scan")
        console.print("  python run.py dashboard")


if __name__ == "__main__":
    main()
