from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
RAW = ROOT / PARAMS["data"]["raw"]
PROCESSED = ROOT / PARAMS["data"]["processed"]
MODEL = ROOT / "models" / "model.pkl"
METRICS = ROOT / "metrics.json"
DRIFT_JSON = ROOT / "reports" / "drift.json"
DRIFT_HTML = ROOT / "reports" / "drift_report.html"
