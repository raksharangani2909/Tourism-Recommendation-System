"""Shared paths and helpers for the Tourism Experience Analytics project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
CLEAN = ROOT / "data_clean"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
for p in (CLEAN, MODELS, FIG, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]
