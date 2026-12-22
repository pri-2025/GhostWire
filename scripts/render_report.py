#!/usr/bin/env python
"""Render docs/REPORT.md from results/*.json with 'not yet run' placeholders."""

from __future__ import annotations

import argparse
from pathlib import Path

from ghostwire.eval.report import build_report
from ghostwire.paths import project_path


def main(argv: list[str] | None = None) -> int:
    """Write docs/REPORT.md from the result JSON files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    results_dir = (
        Path(args.results_dir) if args.results_dir else project_path("results")
    )
    out_path = Path(args.out) if args.out else project_path("docs", "REPORT.md")
    out_path.write_text(build_report(results_dir), encoding="utf-8")
    print(f"updated {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
