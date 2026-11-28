"""Recreate the five manuscript tables and eight figures from the released records."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOBS = (
    ("evidence/regenerate.py", "history", "--out"),
    ("experiments/summarize.py", "reset", "--output"),
    ("holdout_audit/summarize.py", "holdout.json", "--output"),
    ("transfer/summarize.py", "external", "--out"),
    ("transfer/plot_transfer.py", "external", "--out"),
    ("illustrations/draw.py", "policy", "--out"),
    ("illustrations/rival/draw.py", "rival", "--output"),
    ("calibration_figure/make_figure.py", "calibration", "--out"),
    ("deployment_figure/plot_deployment.py", "device", "--out"),
    ("predictor_study/summarize.py", "predictors", "--out"),
    ("predictor_study/plot_predictors.py", "predictors", "--out"),
    ("response_analysis/washington.py", "response", "--out"),
    ("response_analysis/boundaries.py", "response", "--out"),
    ("response_analysis/matched_horizons.py", "response", "--out"),
    ("evidence/windows.py", "history", "--out"),
    ("geometry_audit/verify.py", "geometry.json", "--output"),
    ("predictor_study/budgets.py", "predictors", "--out"),
    ("softmax_control/analyze.py", "softmax", "--out"),
)
TABLES = {
    "external/main_rows.tex": "transfer/generated/main_rows.tex",
    "predictors/rows.tex": "predictor_study/generated/rows.tex",
    "history/history_rows.tex": "evidence/generated/history_rows.tex",
    "reset/reset_rows.tex": "experiments/summary/reset_rows.tex",
    "history/segment_rows.tex": "evidence/generated/segment_rows.tex",
}
FIGURES = (
    "policy/stream_motivation.pdf", "policy/framework.pdf", "rival/first_rival.pdf",
    "external/object_differences.pdf", "predictors/predictor_comparison.pdf",
    "calibration/bank_exposure.pdf", "history/segment_exposure.pdf", "device/device_replay.pdf",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("rebuilt"))
    out = parser.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for script, result, option in JOBS:
        args = [sys.executable, str(ROOT / script), option, str(out / result)]
        if script == "experiments/summarize.py":
            args += ["--raw", str(ROOT / "experiments/results")]
        if script == "transfer/summarize.py":
            args += ["--audit-summary", str(out / "holdout.json")]
        subprocess.run(args, check=True)
    for result, reference in TABLES.items():
        if (out / result).read_text().splitlines() != (ROOT / reference).read_text().splitlines():
            raise ValueError(f"Rebuilt table differs from the released values: {result}")
    for record in ("per_recording.csv", "summary.json", "softmax_rows.tex"):
        got = (out / "softmax" / record).read_text(encoding="utf-8")
        expected = (ROOT / "softmax_control/generated" / record).read_text(encoding="utf-8")
        if got.splitlines() != expected.splitlines():
            raise ValueError(f"Rebuilt maximum-softmax analysis differs: {record}")
    for figure in FIGURES:
        if not (out / figure).is_file():
            raise FileNotFoundError(out / figure)
    print("The five tables and the paired maximum-softmax analysis matched the released records. Eight figures written to:")
    for figure in FIGURES:
        print(out / figure)


if __name__ == "__main__":
    main()
