import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from monitors import (LoopRepetitionMonitor, MonitorReport, MonitorSuite, OutputConsistencyMonitor, TaskSequenceMonitor, Verdict)

def load_trace(path):
    events = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[warn] skipping malformed line {lineno}: {exc}", file=sys.stderr)
    return events

def build_suite():
    suite = MonitorSuite()
    suite.add(TaskSequenceMonitor())
    suite.add(OutputConsistencyMonitor())
    suite.add(LoopRepetitionMonitor())
    return suite

# helper so we can see physical time of events easily in output rather than just seq num
def print_report_with_timestamps(report, events, failures_only):
    ts_by_seq = {e["seq"]: e["timestamp"] for e in events if "seq" in e}

    total = len(report.results)
    fails = report.fail_count
    print(f"\n{'='*70}")
    print(f"  MONITOR REPLAY  —  {total} checks, {fails} failure(s)")
    print(f"{'='*70}")

    icon = {"PASS": "_", "FAIL": "X", "WARN": "!", "INCONCLUSIVE": "?"}

    from collections import defaultdict
    by_agent = defaultdict(list)
    for r in report.results:
        by_agent[r.agent_id].append(r)

    for aid, results in sorted(by_agent.items()):
        agent_fails = sum(1 for r in results if r.verdict == Verdict.FAIL)
        status = "FAIL" if agent_fails else "PASS"
        if failures_only and agent_fails == 0:
            continue
        print(f"\n  ┌─ {aid} [{status}]")
        for r in results:
            if failures_only and r.verdict == Verdict.PASS:
                continue
            print(f"  │  {icon[r.verdict.value]} [{r.monitor_name}] {r.message}")
            if r.evidence and r.verdict != Verdict.PASS:
                for k, v in r.evidence.items():
                    if k == "seq" and isinstance(v, int) and v in ts_by_seq:
                        print(f"  │      seq {v}  ({ts_by_seq[v]})")
                    elif k in ("nonzero_exit_seqs", "passing_verdict_seqs") and isinstance(v, list):
                        resolved = [f"{s} ({ts_by_seq[s]})" if s in ts_by_seq else str(s) for s in v]
                        print(f"  │      {k}: [{', '.join(resolved)}]")
                    else:
                        print(f"  │      {k}: {v}")
        print(f"  └{'─'*52}")

    overall = "ALL PASSED" if report.passed else "FAILURES DETECTED"
    print(f"\n  Overall: {overall}\n")

def main():
    parser = argparse.ArgumentParser(description="Replay the monitor suite over a completed trace JSONL.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--failures-only", action="store_true")
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args()

    if not args.trace.exists():
        print(f"error: file not found: {args.trace}", file=sys.stderr)
        sys.exit(1)

    events = load_trace(args.trace)
    if not events:
        print("error: trace file is empty or unreadable.", file=sys.stderr)
        sys.exit(1)

    suite = build_suite()
    report = suite.run_all(events)

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print_report_with_timestamps(report, events, failures_only=args.failures_only)

    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
