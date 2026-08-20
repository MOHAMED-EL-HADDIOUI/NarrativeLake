"""Command-line interface.

    python -m nlake run all            # full pipeline
    python -m nlake run ingest model   # specific stages
    python -m nlake status             # last run summary + table stats
"""
from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nlake",
        description="NarrativeLake — big data in, documentary out.",
    )
    sub = parser.add_subparsers(dest="cmd")

    run_p = sub.add_parser("run", help="run pipeline stages")
    run_p.add_argument("stages", nargs="*", default=["all"],
                       help="stages: ingest transform model trend report episode | all")

    sub.add_parser("status", help="show last pipeline run + lakehouse stats")

    parser.add_argument("-v", "--verbose", action="store_true",
                        help="debug logging")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.cmd == "run":
        from nlake.pipeline import Pipeline
        pipe = Pipeline()
        result = pipe.run(args.stages)
        print("\nPipeline results:")
        print(result.summary())
        return 0 if result.ok else 1

    if args.cmd == "status":
        from nlake.config import load_config
        from nlake.pipeline import Pipeline
        cfg = load_config()
        pipe = Pipeline(cfg)
        runs = pipe._state.get("runs", [])
        if runs:
            last = runs[-1]
            print(f"last run: {last['at']}")
            for s in last["stages"]:
                print(f"  {'OK ' if s['ok'] else 'ERR'} {s['stage']:10s}"
                      f" {s['duration_s']:6.2f}s" + (f" err={s['error']}" if s.get("error") else ""))
        else:
            print("no runs recorded yet — try: python -m nlake run all")
        from nlake.lakehouse.storage import Lakehouse
        for zone in ("bronze", "silver"):
            try:
                lh = Lakehouse(cfg.path(f"storage.{zone}"))
                for name in lh.tables():
                    print(f"  {zone}/{name}: {lh.table(name).row_count()} rows")
                lh.close()
            except Exception as exc:
                print(f"  {zone}: {exc}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
