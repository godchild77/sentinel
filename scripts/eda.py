"""Print a data profile of the raw dataset (class balance, inf/NaN, duplicates, ...).

    python scripts/eda.py [--max-rows-per-file N]
Paste the JSON it writes to reports/eda_profile.json into EXPERIMENTS.md - real numbers only.
"""
import argparse
import json
from pathlib import Path

from sentinel.config import load_settings
from sentinel.data.loader import load_cic_ids2017
from sentinel.data.profile import profile_flows
from sentinel.logging_setup import setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--max-rows-per-file", type=int, default=None)
args = ap.parse_args()
setup_logging()
st = load_settings()
prof = profile_flows(load_cic_ids2017(st.resolve(st.data.raw_dir), args.max_rows_per_file))
out = Path(st.resolve(Path("reports"))) / "eda_profile.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(prof, indent=2))
print(json.dumps(prof, indent=2))
