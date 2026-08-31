"""Run the uniform swap across the whole dataset.

Resumable: photos already present in the output tree are skipped, so an
interrupted run can simply be started again. Every photo is scored, and the ones
worth a human look are listed in the report rather than silently shipped.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from composite_swap import swap_with_report
from uniform_ref import rank_references

SAMPLE_DIR = Path("Sample")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def photos(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Datasets"))
    parser.add_argument("--dest", type=Path, default=Path("Uniformed"))
    parser.add_argument("--limit", type=int, help="process only the first N photos")
    parser.add_argument("--report", type=Path, default=Path("outputs/batch_report.csv"))
    args = parser.parse_args()

    targets = photos(args.source)[: args.limit]
    args.report.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    flagged = failed = done = 0

    with args.report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo", "reference", "coverage", "needs_review", "error"])

        for index, target in enumerate(targets, 1):
            destination = args.dest / target.relative_to(args.source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                continue

            try:
                reference = rank_references(target, SAMPLE_DIR)[0].path
                result, report = swap_with_report(target, reference)
                result.save(destination, quality=95)
                writer.writerow([
                    target.name, reference.name, f"{report.coverage:.3f}",
                    report.needs_review, "",
                ])
                flagged += report.needs_review
            except Exception as error:  # keep going; one bad photo must not stop 1778
                writer.writerow([target.name, "", "", "", f"{type(error).__name__}: {error}"])
                failed += 1

            done += 1
            if index % 25 == 0:
                rate = done / (time.time() - started)
                remaining = (len(targets) - index) / rate if rate else 0
                print(f"{index}/{len(targets)}  {rate:.1f}/s  ~{remaining/60:.0f} min left", flush=True)

    print(f"\nprocessed {done}, flagged for review {flagged}, failed {failed}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
