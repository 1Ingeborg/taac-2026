"""Collect validation AUCs from DIN grid experiment logs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


METRIC_RE = re.compile(r"Validation \| AUC: ([0-9.eE+-]+|nan|inf|-inf), LogLoss: ([0-9.eE+-]+|nan|inf|-inf)")


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


def read_metrics(log_path: Path) -> tuple[float, float]:
    best_auc = math.nan
    best_logloss = math.nan
    if not log_path.exists():
        return best_auc, best_logloss

    for line in log_path.read_text(errors="replace").splitlines():
        match = METRIC_RE.search(line)
        if not match:
            continue
        auc = _parse_float(match.group(1))
        logloss = _parse_float(match.group(2))
        if math.isnan(best_auc) or auc > best_auc:
            best_auc = auc
            best_logloss = logloss
    return best_auc, best_logloss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/din_pairwise_grid"))
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    manifest_path = args.manifest or args.root / "manifest.jsonl"
    rows = []
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        rows = [
            {"name": p.name, "description": p.name, "args": ""}
            for p in sorted(args.root.iterdir())
            if p.is_dir()
        ]

    print("| experiment | best_auc | best_logloss | args |")
    print("|---|---:|---:|---|")
    for row in rows:
        name = row["name"]
        auc, logloss = read_metrics(args.root / name / "logs" / "train.log")
        auc_text = "NA" if math.isnan(auc) else f"{auc:.6f}"
        logloss_text = "NA" if math.isnan(logloss) else f"{logloss:.6f}"
        arg_text = str(row.get("args", "")).replace("|", "\\|")
        print(f"| {name} | {auc_text} | {logloss_text} | `{arg_text}` |")


if __name__ == "__main__":
    main()
