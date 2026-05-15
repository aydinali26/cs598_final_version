import argparse
import sys
from pathlib import Path
from mrp import build_from_traces

sys.path.insert(0, str(Path(__file__).parent))

def main():
    parser = argparse.ArgumentParser(description="build a SystemMRP from trace logs.")
    parser.add_argument("--logs", type=Path, default=Path(__file__).parent / "logs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "mrps" / "mrp_checkpoint.json")
    args = parser.parse_args()

    logs_dir = args.logs
    if not logs_dir.is_dir():
        print(f"error: logs directory not found: {logs_dir}", file=sys.stderr)
        sys.exit(1)

    trace_paths = sorted(logs_dir.glob("*.jsonl"))
    if not trace_paths:
        print(f"error: no .jsonl files found in {logs_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"found {len(trace_paths)} trace file(s) in {logs_dir}")

    mrp = build_from_traces(trace_paths)
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mrp.save(out_path)
    print(f"MRP saved to {out_path}  ({mrp._n_traces} traces, {len(mrp.states())} states)")

if __name__ == "__main__":
    main()
