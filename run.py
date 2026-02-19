#!/usr/bin/env python3
"""
Mx1000 - CLI Entry Point
Quick command-line access to the analysis engine.

Usage:
    python run.py analyze BTC/USDT --timeframe 4h
    python run.py scan
    python run.py train BTC/USDT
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


def cmd_analyze(args):
    """Run full analysis on a pair."""
    from src.main import Mx1000Engine

    engine = Mx1000Engine()
    overview = engine.analyze(args.pair, args.timeframe, not args.no_ai)

    # Rich output
    sig = overview.signal
    colors = {
        "STRONG_BUY": "bold green",
        "BUY": "green",
        "HOLD": "yellow",
        "SELL": "red",
        "STRONG_SELL": "bold red",
    }
    style = colors.get(sig.signal.value, "white")

    console.print(Panel(
        f"[{style}]{sig.signal.value}[/{style}]  —  Confidence: {sig.confidence:.1%}",
        title=f"🔮 {overview.pair} Signal",
        border_style=style,
    ))

    table = Table(title="Details")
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
        table.add_row("AI Prediction", f"{overview.prediction.predicted_direction} ({overview.prediction.confidence:.1%})")

    console.print(table)

    console.print("\n[bold]Reasons:[/bold]")
    for reason in sig.reasons[:8]:
        console.print(f"  • {reason}")


def cmd_scan(args):
    """Scan multiple pairs."""
    from src.main import Mx1000Engine

    engine = Mx1000Engine()
    pairs = args.pairs.split(",") if args.pairs else None
    signals = engine.quick_scan(pairs)

    table = Table(title="🔍 Market Scan")
    table.add_column("Pair", style="cyan", width=12)
    table.add_column("Signal", width=14)
    table.add_column("Confidence", width=12)
    table.add_column("Entry", width=12)
    table.add_column("Stop Loss", width=12)
    table.add_column("Take Profit", width=12)

    colors = {
        "STRONG_BUY": "bold green",
        "BUY": "green",
        "HOLD": "yellow",
        "SELL": "red",
        "STRONG_SELL": "bold red",
    }

    for pair, sig in signals.items():
        style = colors.get(sig.signal.value, "white")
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
    """Train AI model."""
    from src.main import Mx1000Engine

    engine = Mx1000Engine()
    console.print(f"[bold]Training model for {args.pair} ({args.timeframe})...[/bold]")
    metrics = engine.train_model(args.pair, args.timeframe)

    console.print(Panel(
        f"Accuracy: {metrics['cv_accuracy_mean']:.2%} (±{metrics['cv_accuracy_std']:.2%})\n"
        f"Samples: {metrics['total_samples']}",
        title="Training Complete",
        border_style="green",
    ))


def cmd_api(args):
    """Start the API server."""
    import uvicorn
    from config.settings import get_settings

    settings = get_settings()
    console.print(f"[bold green]Starting Mx1000 API on {settings.api_host}:{settings.api_port}[/bold green]")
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
    console.print(f"[bold green]Starting Mx1000 Dashboard on port {settings.dashboard_port}[/bold green]")
    os.system(f"streamlit run src/dashboard/app.py --server.port {settings.dashboard_port}")


def main():
    parser = argparse.ArgumentParser(
        description="🔮 Mx1000 - AI Crypto Trading Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze a trading pair")
    p_analyze.add_argument("pair", nargs="?", default="BTC/USDT", help="Trading pair")
    p_analyze.add_argument("--timeframe", "-t", default="1h", help="Timeframe")
    p_analyze.add_argument("--no-ai", action="store_true", help="Skip AI prediction")

    # scan
    p_scan = subparsers.add_parser("scan", help="Scan multiple pairs")
    p_scan.add_argument("--pairs", "-p", default=None, help="Comma-separated pairs")

    # train
    p_train = subparsers.add_parser("train", help="Train AI model")
    p_train.add_argument("pair", nargs="?", default="BTC/USDT")
    p_train.add_argument("--timeframe", "-t", default="1h")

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
    elif args.command == "api":
        cmd_api(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    else:
        parser.print_help()
        console.print("\n[bold]Quick start:[/bold]")
        console.print("  python run.py analyze BTC/USDT --timeframe 4h")
        console.print("  python run.py scan")
        console.print("  python run.py dashboard")


if __name__ == "__main__":
    main()
