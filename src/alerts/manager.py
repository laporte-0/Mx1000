"""
Mx1000 - Alert System
Monitors markets and sends notifications when signals trigger.

Supports:
- Console alerts with sound (terminal bell)
- Log file alerts (persistent record)
- Webhook alerts (Discord, Telegram, Slack via URL)
- Price level alerts (alert me when BTC hits $X)
- Signal alerts (alert me when a BUY/SELL triggers)
"""

import json
import os
import time
import requests
from datetime import datetime
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from loguru import logger
from pathlib import Path

from src.data.models import SignalType, TradingSignal


@dataclass
class Alert:
    """A triggered alert."""
    alert_type: str        # "signal", "price_level", "regime_change", "risk_warning"
    pair: str
    message: str
    severity: str          # "info", "warning", "critical"
    timestamp: datetime = field(default_factory=datetime.now)
    details: Dict = field(default_factory=dict)
    notified: bool = False


@dataclass
class PriceAlert:
    """A price level alert configuration."""
    pair: str
    target_price: float
    direction: str          # "above" or "below"
    message: str = ""
    triggered: bool = False


@dataclass
class SignalAlert:
    """A signal-based alert configuration."""
    pair: str
    signal_types: List[SignalType]  # Which signals to alert on
    min_confidence: float = 0.3
    triggered_count: int = 0


class AlertManager:
    """
    Manages alert configurations and dispatches notifications.

    Usage:
        manager = AlertManager()
        manager.add_price_alert("BTC/USDT", 70000, "above")
        manager.add_signal_alert("BTC/USDT", [SignalType.STRONG_BUY])
        manager.check_and_notify(signal, current_price)
    """

    ALERT_LOG_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "logs", "alerts"
    )

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        enable_console: bool = True,
        enable_log: bool = True,
        enable_webhook: bool = False,
    ):
        self.webhook_url = webhook_url
        self.enable_console = enable_console
        self.enable_log = enable_log
        self.enable_webhook = enable_webhook and webhook_url is not None

        self.price_alerts: List[PriceAlert] = []
        self.signal_alerts: List[SignalAlert] = []
        self.alert_history: List[Alert] = []

        os.makedirs(self.ALERT_LOG_DIR, exist_ok=True)

    def add_price_alert(
        self, pair: str, target_price: float, direction: str = "above", message: str = ""
    ):
        """Add a price level alert."""
        if not message:
            message = f"{pair} {'above' if direction == 'above' else 'below'} ${target_price:,.2f}"
        self.price_alerts.append(
            PriceAlert(pair=pair, target_price=target_price, direction=direction, message=message)
        )
        logger.info(f"Price alert added: {message}")

    def add_signal_alert(
        self,
        pair: str,
        signal_types: Optional[List[SignalType]] = None,
        min_confidence: float = 0.3,
    ):
        """Add a signal-based alert."""
        if signal_types is None:
            signal_types = [SignalType.BUY, SignalType.STRONG_BUY, SignalType.SELL, SignalType.STRONG_SELL]
        self.signal_alerts.append(
            SignalAlert(pair=pair, signal_types=signal_types, min_confidence=min_confidence)
        )
        logger.info(f"Signal alert added for {pair}: {[s.value for s in signal_types]}")

    def check_price_alerts(self, pair: str, current_price: float) -> List[Alert]:
        """Check all price alerts for a given pair."""
        triggered = []
        for pa in self.price_alerts:
            if pa.pair != pair or pa.triggered:
                continue

            if pa.direction == "above" and current_price >= pa.target_price:
                alert = Alert(
                    alert_type="price_level",
                    pair=pair,
                    message=f"PRICE ALERT: {pair} hit ${current_price:,.2f} (target: ${pa.target_price:,.2f} above)",
                    severity="warning",
                    details={"current_price": current_price, "target": pa.target_price},
                )
                pa.triggered = True
                triggered.append(alert)

            elif pa.direction == "below" and current_price <= pa.target_price:
                alert = Alert(
                    alert_type="price_level",
                    pair=pair,
                    message=f"PRICE ALERT: {pair} dropped to ${current_price:,.2f} (target: ${pa.target_price:,.2f} below)",
                    severity="warning",
                    details={"current_price": current_price, "target": pa.target_price},
                )
                pa.triggered = True
                triggered.append(alert)

        for alert in triggered:
            self._dispatch(alert)

        return triggered

    def check_signal_alerts(self, signal: TradingSignal) -> List[Alert]:
        """Check if a trading signal matches any alert configuration."""
        triggered = []
        for sa in self.signal_alerts:
            if sa.pair != signal.pair:
                continue
            if signal.signal not in sa.signal_types:
                continue
            if signal.confidence < sa.min_confidence:
                continue

            severity = "critical" if signal.signal in (SignalType.STRONG_BUY, SignalType.STRONG_SELL) else "warning"

            alert = Alert(
                alert_type="signal",
                pair=signal.pair,
                message=(
                    f"SIGNAL ALERT: {signal.pair} — {signal.signal.value} "
                    f"(confidence: {signal.confidence:.1%})"
                ),
                severity=severity,
                details={
                    "signal": signal.signal.value,
                    "confidence": signal.confidence,
                    "entry": signal.entry_price,
                    "stop_loss": signal.stop_loss,
                    "take_profit": signal.take_profit,
                    "reasons": signal.reasons[:3],
                },
            )
            sa.triggered_count += 1
            triggered.append(alert)

        for alert in triggered:
            self._dispatch(alert)

        return triggered

    def send_risk_alert(self, message: str, details: Dict = None):
        """Send a risk management alert (circuit breaker, drawdown warning, etc.)."""
        alert = Alert(
            alert_type="risk_warning",
            pair="PORTFOLIO",
            message=f"RISK ALERT: {message}",
            severity="critical",
            details=details or {},
        )
        self._dispatch(alert)

    def send_regime_alert(self, pair: str, regime: str, details: Dict = None):
        """Send a regime change alert."""
        alert = Alert(
            alert_type="regime_change",
            pair=pair,
            message=f"REGIME CHANGE: {pair} entered {regime} regime",
            severity="info",
            details=details or {},
        )
        self._dispatch(alert)

    def _dispatch(self, alert: Alert):
        """Send alert through all enabled channels."""
        self.alert_history.append(alert)

        if self.enable_console:
            self._console_alert(alert)

        if self.enable_log:
            self._log_alert(alert)

        if self.enable_webhook:
            self._webhook_alert(alert)

        alert.notified = True

    def _console_alert(self, alert: Alert):
        """Print alert to console with colored formatting."""
        severity_icons = {
            "info": "ℹ️ ",
            "warning": "⚠️ ",
            "critical": "🚨",
        }
        icon = severity_icons.get(alert.severity, "📢")

        print(f"\n{'='*60}")
        print(f"  {icon} {alert.message}")
        print(f"  Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        if alert.details:
            for key, val in alert.details.items():
                if key != "reasons":
                    print(f"  {key}: {val}")
        print(f"{'='*60}\n")

        # Terminal bell for critical alerts
        if alert.severity == "critical":
            print("\a")  # Bell sound

    def _log_alert(self, alert: Alert):
        """Write alert to log file."""
        log_file = os.path.join(
            self.ALERT_LOG_DIR,
            f"alerts_{datetime.now().strftime('%Y-%m-%d')}.jsonl"
        )
        entry = {
            "timestamp": alert.timestamp.isoformat(),
            "type": alert.alert_type,
            "pair": alert.pair,
            "message": alert.message,
            "severity": alert.severity,
            "details": alert.details,
        }
        with open(log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _webhook_alert(self, alert: Alert):
        """Send alert via webhook (Discord/Telegram/Slack compatible)."""
        if not self.webhook_url:
            return

        try:
            # Generic webhook payload (works with Discord)
            payload = {
                "content": alert.message,
                "embeds": [
                    {
                        "title": f"{alert.alert_type.upper()} — {alert.pair}",
                        "description": alert.message,
                        "color": {
                            "info": 3447003,       # Blue
                            "warning": 15844367,   # Yellow
                            "critical": 15158332,  # Red
                        }.get(alert.severity, 3447003),
                        "fields": [
                            {"name": k, "value": str(v), "inline": True}
                            for k, v in (alert.details or {}).items()
                            if k != "reasons"
                        ],
                        "timestamp": alert.timestamp.isoformat(),
                    }
                ],
            }
            requests.post(self.webhook_url, json=payload, timeout=5)
        except Exception as e:
            logger.warning(f"Webhook alert failed: {e}")

    def get_alert_history(self, limit: int = 50) -> List[Dict]:
        """Get recent alert history."""
        return [
            {
                "type": a.alert_type,
                "pair": a.pair,
                "message": a.message,
                "severity": a.severity,
                "timestamp": a.timestamp.isoformat(),
            }
            for a in self.alert_history[-limit:]
        ]

    def clear_triggered_price_alerts(self):
        """Remove triggered price alerts."""
        self.price_alerts = [pa for pa in self.price_alerts if not pa.triggered]

    def get_active_alerts(self) -> Dict:
        """Get count of active alert configurations."""
        return {
            "price_alerts": len([pa for pa in self.price_alerts if not pa.triggered]),
            "signal_alerts": len(self.signal_alerts),
            "total_triggered": len(self.alert_history),
        }
