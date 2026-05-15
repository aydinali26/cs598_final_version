import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mrp import LayeredState, TraceProcessor, StateClassification, _MAX_DIFF_MONITORS, _MAX_MONITOR_FIRES
from eval_mrp_loo import get_latest_run_per_project

sys.path.insert(0, str(Path(__file__).parent.parent))

_LOG_DIR = Path(__file__).parent.parent / "logs"

_PHASE_PARAM = {
    "DEMAND_ANALYSIS": "da_steps",
    "CODING": "coding_steps",
    "CODE_REVIEW": "cr_steps",
    "CODE_REVIEW_CHANGES_REQUESTED": "cr_steps",
    "TESTING": "testing_steps",
    "TEST_FAILED": "tf_steps",
    "DOCUMENTING": "doc_steps",
}

def calibrate_params_from_logs(log_dir=None):
    if log_dir is None:
        log_dir = _LOG_DIR
    log_dir = Path(log_dir)

    phase_steps = defaultdict(list)
    task_seq_fired = []
    loop_rep_fired = []
    out_cons_fired = []
    cr_approved = 0
    cr_changed = 0
    test_passed = 0
    test_failed = 0
    max_cr_loops = 0

    for path in get_latest_run_per_project(log_dir):
        with open(path) as f:
            events = [json.loads(line) for line in f if line.strip()]
        if not events:
            continue

        # replay monitors to get accurate cumulative fire counts per trace
        processor = TraceProcessor()
        processor.process(events)
        final = processor.current_state
        task_seq_fired.append(final.task_seq_fires > 0)
        loop_rep_fired.append(final.loop_rep_fires > 0)
        out_cons_fired.append(final.output_cons_fires > 0)

        events_sorted = sorted(events, key=lambda e: e.get("seq", 0)) # should already be coming back sorted but in case there was an error in emission or smth
        current_phase = None
        step_count = 0
        cr_loops_this_trace = 0

        for e in events_sorted:
            etype = e.get("event_type", "")
            agent = e.get("agent_id", "")

            if etype == "state_transition" and agent == "pipeline":
                to_state = e["payload"].get("to_state", "")
                if current_phase in _PHASE_PARAM and step_count > 0:
                    phase_steps[_PHASE_PARAM[current_phase]].append(step_count)
                if to_state == "CODE_REVIEW_APPROVED":
                    cr_approved += 1
                    max_cr_loops = max(max_cr_loops, cr_loops_this_trace)
                elif to_state == "CODE_REVIEW_CHANGES_REQUESTED":
                    cr_changed  += 1
                    cr_loops_this_trace += 1
                elif to_state == "CODE_REVIEW_MAX_ITERATIONS":
                    max_cr_loops = max(max_cr_loops, cr_loops_this_trace)
                elif to_state == "TEST_PASSED":
                    test_passed += 1
                elif to_state == "TEST_FAILED":
                    test_failed += 1

                current_phase = to_state
                step_count = 0

            elif etype in ("message_pass", "tool_invocation"):
                if current_phase in _PHASE_PARAM:
                    step_count += 1

        if current_phase in _PHASE_PARAM and step_count > 0:
            phase_steps[_PHASE_PARAM[current_phase]].append(step_count)

    n_traces = len(task_seq_fired)

    def _step_range(key):
        vals = phase_steps[key]
        lo = max(1, min(vals))
        hi = max(lo + 1, max(vals) + 1)
        return (lo, hi)

    cr_total = cr_approved + cr_changed
    test_total = test_passed + test_failed

    return {
        "da_steps": _step_range("da_steps"),
        "coding_steps": _step_range("coding_steps"),
        "cr_steps": _step_range("cr_steps"),
        "testing_steps": _step_range("testing_steps"),
        "doc_steps": _step_range("doc_steps"),
        "tf_steps": _step_range("tf_steps"),
        "p_task_seq": round(sum(task_seq_fired) / n_traces, 4),
        "p_loop_rep": round(sum(loop_rep_fired)  / n_traces, 4),
        "p_out_cons": round(sum(out_cons_fired)  / n_traces, 4),
        "p_cr_approved": round(cr_approved / cr_total, 4) if cr_total > 0 else 0.5,
        "max_cr_loops": max_cr_loops,
        "p_test_passed": round(test_passed / test_total, 4) if test_total > 0 else 0.5,
        "max_fires": _MAX_MONITOR_FIRES,
        "max_retries": 16, # same 8 and 8 thing from pipeline
    }

PARAMS = calibrate_params_from_logs()

_OUT_DIR = Path(__file__).parent.parent.parent / "eval" / "results"

_FAILURE_PHASES = {"CODE_REVIEW_MAX_ITERATIONS", "TEST_MAX_ITERATIONS", "FAILED"}
_SUCCESS_PHASE  = "COMPLETE"

def _fires_absorbing(fires, max_fires):
    return sum(1 for f in fires if f > 0) >= _MAX_DIFF_MONITORS or max(fires) >= max_fires
def _classify(s):
    if s.phase in _FAILURE_PHASES:
        return StateClassification.ASSUMED_FAILURE
    fires = [s.task_seq_fires, s.loop_rep_fires, s.output_cons_fires]
    if sum(1 for f in fires if f > 0) >= _MAX_DIFF_MONITORS or max(fires) >= _MAX_MONITOR_FIRES:
        return StateClassification.ASSUMED_FAILURE
    if s.phase == _SUCCESS_PHASE:
        return StateClassification.ASSUMED_SUCCESS
    return StateClassification.UNKNOWN

def _ls(phase, orch, asst, fires, retries):
    return LayeredState(phase, orch, asst, fires[0], fires[1], fires[2], retries)

# builder for synthetic trace
class _Trace:
    def __init__(self):
        self._states = []
        self.fires   = [0, 0, 0]   # [task_seq, loop_rep, out_cons]
        self.retries = 0
    def push(self, phase, orch=0, asst=0):
        self._states.append(_ls(phase, orch, asst, self.fires, self.retries))
    def fire_monitor(self, idx, max_val):
        self.fires = list(self.fires)
        self.fires[idx] = min(self.fires[idx] + 1, max_val)
    def inc_retries(self, max_val):
        self.retries = min(self.retries + 1, max_val)
    def transitions(self):
        return list(zip(self._states[:-1], self._states[1:]))


def _sim_conversational(tb, phase, max_orch, max_asst, lo, hi, rng):
    n = int(rng.integers(lo, hi))
    orch = asst = 0

    if max_orch > 0 and n > 1:
        k_orch = int(rng.integers(1, max_orch + 1))
        lo_asst = max(0, k_orch - 1)
        hi_asst = min(k_orch, max_asst)
        k_asst  = int(rng.integers(lo_asst, hi_asst + 1)) if lo_asst <= hi_asst else hi_asst

        n_events = k_orch + k_asst
        available = list(range(1, n))
        n_events  = min(n_events, len(available))
        positions = sorted(rng.choice(available, size=n_events, replace=False)) if n_events > 0 else []

        event_map = {pos: ("O" if idx % 2 == 0 else "A") for idx, pos in enumerate(positions)} # for alternating O then A turn pattern
    else:
        event_map = {}

    for i in range(n):
        ev = event_map.get(i)
        if ev == "O":
            orch += 1
        elif ev == "A":
            asst += 1
        tb.push(phase, orch, asst)

def generate_trace(rng, params=PARAMS):
    tb = _Trace()
    p  = params

    tb.push("INIT")

    # simulating the chatchain phases
    _sim_conversational(tb, "DEMAND_ANALYSIS", 1, 1, *p["da_steps"], rng)
    if rng.random() < p["p_task_seq"]:
        tb.fire_monitor(0, p["max_fires"])
        tb.push("DEMAND_ANALYSIS", 1, 1)    # monitor-fire self-transition
        if _fires_absorbing(tb.fires, p["max_fires"]):
            return tb.transitions()
    tb.push("DEMAND_ANALYSIS_VALID")
    _sim_conversational(tb, "CODING", 1, 1, *p["coding_steps"], rng)
    if rng.random() < p["p_out_cons"]:
        tb.fire_monitor(2, p["max_fires"])
        tb.push("CODING", 1, 1)
        if _fires_absorbing(tb.fires, p["max_fires"]):
            return tb.transitions()
        
    terminal = False
    for loop_i in range(p["max_cr_loops"] + 1):
        _sim_conversational(tb, "CODE_REVIEW", 8, 8, *p["cr_steps"], rng) # 8 8 for max orch and asst bc looping stage
        if rng.random() < p["p_task_seq"]:
            tb.fire_monitor(0, p["max_fires"])
            tb.push("CODE_REVIEW", 1, 0)
            if _fires_absorbing(tb.fires, p["max_fires"]):
                return tb.transitions()
        if rng.random() < p["p_loop_rep"]:
            tb.fire_monitor(1, p["max_fires"])
            tb.push("CODE_REVIEW", 1, 0)
            if _fires_absorbing(tb.fires, p["max_fires"]):
                return tb.transitions()

        if loop_i >= p["max_cr_loops"]:
            tb.push("CODE_REVIEW_MAX_ITERATIONS")
            tb.push("FAILED")
            terminal = True
            break

        if rng.random() < p["p_cr_approved"]:
            tb.push("CODE_REVIEW_APPROVED")
            break

        # sim retry
        tb.push("CODE_REVIEW_CHANGES_REQUESTED")
        tb.inc_retries(p["max_retries"])
        _sim_conversational(tb, "CODE_REVIEW_CHANGES_REQUESTED", 8, 8, *p["cr_steps"], rng)

    if terminal:
        return tb.transitions()

    _sim_conversational(tb, "TESTING", 8, 8, *p["testing_steps"], rng) # same 8 8 as review bc looping
    if rng.random() < p["p_test_passed"]:
        tb.push("TEST_PASSED")
    else:
        tb.push("TEST_FAILED")
        _sim_conversational(tb, "TEST_FAILED", 8, 8, *p["tf_steps"], rng)
        tb.push("FAILED")
        return tb.transitions()

    _sim_conversational(tb, "DOCUMENTING", 1, 1, *p["doc_steps"], rng)
    tb.push("COMPLETE")

    return tb.transitions()




_COV_TRACE_COUNTS = [5, 10, 20, 50, 100, 200, 500, 1000]
_COV_N_SEEDS = 10
_COV_REF_TRACES = 10000

def run_coverage_experiment():
    print("Experiment: State Coverage vs Trace Count")
    print(f"Computing reachable set from {_COV_REF_TRACES} reference traces...", flush=True)
    rng_ref = np.random.default_rng(0)
    ref_traces = [generate_trace(rng_ref) for _ in range(_COV_REF_TRACES)]
    reachable = set()
    for tr in ref_traces:
        for s, _ in tr:
            if _classify(s) == StateClassification.UNKNOWN:
                reachable.add(s)
    N = len(reachable)
    print(f"Reachable UNKNOWN states: {N} distinct states.\n", flush=True)

    results = []
    for n_traces in _COV_TRACE_COUNTS:
        seed_rows = []
        for seed in range(_COV_N_SEEDS):
            rng = np.random.default_rng(seed)
            traces = [generate_trace(rng) for _ in range(n_traces)]

            visited = set()
            for tr in traces:
                for s, _ in tr:
                    if _classify(s) == StateClassification.UNKNOWN:
                        visited.add(s)

            covered = visited & reachable
            n_vis = len(covered)
            seed_rows.append({"seed": seed, "n_visited": n_vis, "fraction_covered": n_vis / N})

        fracs = [r["fraction_covered"] for r in seed_rows]
        n_vis_list = [r["n_visited"] for r in seed_rows]

        row = {
            "n_traces": n_traces,
            "n_reachable": N,
            "n_seeds": _COV_N_SEEDS,
            "mean_fraction_covered": float(np.mean(fracs)),
            "std_fraction_covered": float(np.std(fracs)),
            "mean_n_visited": float(np.mean(n_vis_list)),
            "std_n_visited": float(np.std(n_vis_list)),
            "seeds": seed_rows,
        }
        results.append(row)
        print(
            f"M={n_traces}  coverage={row['mean_fraction_covered']}"
            f"+/-{row['std_fraction_covered']}"
            f"visited={row['mean_n_visited']}+/-{row['std_n_visited']}"
        )

    return results


def plot_coverage(results, outdir):
    ms = [r["n_traces"] for r in results]
    fm = [r["mean_fraction_covered"] for r in results]
    N = results[0]["n_reachable"]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(ms, fm, "o-", color="steelblue", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("Number of traces", fontsize=14)
    ax.set_ylabel("Unknown coverage fraction", fontsize=14)
    ax.set_title(f"ChatDev Unkonwn Coverage Fraction vs Number of Traces", fontsize=15)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, which="both")

    #fig.suptitle("ChatDev UNKNOWN State Coverage as a Function of Synthetic Trace Count", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = outdir / "synthetic_mrp_coverage.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    cov = run_coverage_experiment()
    cov_path = _OUT_DIR / "synthetic_mrp_coverage.json"
    cov_path.write_text(json.dumps(cov, indent=2))
    print(f"-> {cov_path}")
    plot_coverage(cov, _OUT_DIR)

    print("\nDone.")

if __name__ == "__main__":
    main()
