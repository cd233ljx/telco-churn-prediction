"""Separate research stages. No default action accesses the holdout."""
import argparse
import sys
import traceback
from datetime import datetime, timezone
from .provenance import DEV, LOG, provenance, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("audit")
    sub.add_parser("develop").add_argument("--jobs", type=int, default=4)
    sub.add_parser("lock")
    sub.add_parser("explain")
    test = sub.add_parser("test")
    test.add_argument("--approved-selection-sha256", required=True, help="Digest of the independently reviewed selection file")
    args = parser.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    stage = args.stage
    record = LOG / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + stage + ".json")
    meta = {"stage": stage, "arguments": vars(args), "state": "started"}
    try:
        meta.update(provenance())
        write_json(record, meta)
        if stage == "audit":
            (DEV.parent / "test").mkdir(parents=True, exist_ok=True)
            from .audit import run
            run()
        elif stage == "develop":
            if (DEV / "selection.json").exists():
                raise FileExistsError("Development evidence has been locked. Reproduce in a separate output tree or clean checkout.")
            from .develop import run
            run(args.jobs)
        elif stage == "lock":
            from .selection import lock
            lock()
        elif stage == "explain":
            from .explain import run
            run()
        elif stage == "test":
            from .holdout import evaluate_once
            evaluate_once(args.approved_selection_sha256)
        meta["state"] = "completed"
    except BaseException:
        meta.update(state="failed", traceback=traceback.format_exc())
        raise
    finally:
        meta["ended_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(record, meta)
        if stage == "develop" and meta["state"] == "completed":
            write_json(DEV/"run_metadata.json", meta)

if __name__ == "__main__":
    main()
