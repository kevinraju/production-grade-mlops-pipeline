
"""Generate a JSON report from model monitoring logs."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring.config import MONITORING_DIR
from src.monitoring.monitor import get_monitoring_summary


REPORT_PATH = MONITORING_DIR / "monitoring_summary.json"


def main():
    """Generate and save the monitoring summary report."""

    summary = get_monitoring_summary()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "monitoring_summary": summary,
    }

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nMonitoring report generated successfully!")
    print(f"Report location: {REPORT_PATH}")
    print("\nMonitoring summary:")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
