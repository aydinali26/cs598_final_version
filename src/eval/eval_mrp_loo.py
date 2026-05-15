import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mrp import SystemMRP, TraceProcessor, StateClassification

sys.path.insert(0, str(Path(__file__).parent.parent))

_LOG_DIR = Path(__file__).parent.parent / "logs"
_OUT_DIR = Path(__file__).parent.parent.parent / "eval" / "results"
_N_BINS  = 20 # 5 percentage-point bins: [0,5), [5,10), ..., [95,100]


def get_latest_run_per_project(log_dir): # these are the 30 runs for all the projs i triggered that night
    best = {}
    for path in log_dir.glob("run_*.jsonl"):
        stem = path.stem
        parts = stem.rsplit("_run-", 1)
        if len(parts) != 2:
            continue
        project = parts[0].removeprefix("run_")
        try:
            run_num = int(parts[1])
        except ValueError:
            continue
        if project not in best or run_num > best[project][0]:
            best[project] = (run_num, path)
    return {proj: info[1] for proj, info in best.items()}

def load_events(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def compute_actual_tokens(events):
    total = 0
    for e in events:
        if e.get("event_type") == "llm_call_end":
            usage = (e.get("payload") or {}).get("token_usage") or {}
            total += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return total


def build_mrp(paths):
    mrp = SystemMRP()
    for path in paths:
        events = load_events(path)
        if events:
            mrp.observe_trace(events)
    return mrp



def bin_and_aggregate(points, n_bins=_N_BINS):
    bin_edges = np.linspace(0, 100, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    buckets = [[] for _ in range(n_bins)]

    for pct, val in points:
        idx = min(int(pct / 100.0 * n_bins), n_bins - 1)
        buckets[idx].append(val)

    means = [float(np.mean(b)) if b else float("nan") for b in buckets]
    stds = [float(np.std(b))  if b else float("nan") for b in buckets]
    counts = [len(b) for b in buckets]
    return list(bin_centers), means, stds, counts

def run_loo_experiment():
    latest = get_latest_run_per_project(_LOG_DIR)
    projects = sorted(latest.keys())
    n = len(projects)

    print(f"Found {n} projects. Running {n}-fold LOO experiment.")

    token_points = []
    pfail_fail_points = []
    pfail_success_points = []

    n_fail = n_success = n_unknown = 0

    for fold, test_project in enumerate(projects):
        test_path = latest[test_project] # isolate one of the traces
        train_paths = [latest[p] for p in projects if p != test_project] # make MRP from the rest of the traces

        print(f"[{fold+1}/{n}] Test: {test_project}", flush=True)

        mrp = build_mrp(train_paths)

        test_events = load_events(test_path)
        actual_total = compute_actual_tokens(test_events)

        processor = TraceProcessor()
        transitions = processor.process(test_events)
        N = len(transitions)

        final_cls = mrp.classify_state(processor.current_state)

        all_states = mrp.states()
        state_set = set(all_states)
        if all_states:
            _, v_fail, v_tok, _ = mrp._value_iteration(all_states, 500, 1e-8)
        else:
            v_fail = v_tok = {}

        cumulative = 0
        trace_pfail = []
        trace_token = []

        # walk transitions (cant rly use runtime MRP bc the left out trace still already happened)
        for k, t in enumerate(transitions):
            cumulative += t.tokens
            pct_trans = (k + 1) / N * 100.0 # pfail X axis of trace completion
            pct_tok = cumulative / actual_total * 100.0 if actual_total > 0 else pct_trans # etok X axis of token consumption

            state = t.to_state
            cls   = mrp.classify_state(state)

            # P(failure)
            if cls == StateClassification.ASSUMED_SUCCESS:
                pf_val = 0.0
            elif cls == StateClassification.ASSUMED_FAILURE:
                pf_val = 1.0
            elif state in state_set:
                pf_val = v_fail.get(state)
            else:
                pf_val = None

            if pf_val is not None:
                trace_pfail.append((pct_trans, pf_val))

            # E[tokens remaining]
            if cls == StateClassification.ASSUMED_SUCCESS:
                et_val = 0.0
            elif cls == StateClassification.ASSUMED_FAILURE:
                et_val = 0.0
            elif state in state_set:
                et_val = v_tok.get(state)
            else:
                et_val = None

            actual_remaining = actual_total - cumulative
            if et_val is not None and actual_remaining > 0:
                rel_err = abs(et_val - actual_remaining) / actual_remaining
                trace_token.append((pct_tok, rel_err))

        token_points.extend(trace_token)

        if final_cls == StateClassification.ASSUMED_FAILURE:
            pfail_fail_points.extend(trace_pfail)
            n_fail += 1
            outcome = "FAIL"
        elif final_cls == StateClassification.ASSUMED_SUCCESS:
            pfail_success_points.extend(trace_pfail)
            n_success += 1
            outcome = "SUCCESS"
        else:
            n_unknown += 1
            outcome = "UNKNOWN" # shouldnt happen but just in case

        print(f"transitions={N}, tokens={actual_total}, outcome={outcome}, pfail_pts={len(trace_pfail)}, tok_pts={len(trace_token)}")

    print(f"Outcome summary: {n_fail} FAIL, {n_success} SUCCESS, {n_unknown} UNKNOWN")
    print(f"Total data points — token: {len(token_points)}, pfail(fail): {len(pfail_fail_points)},pfail(success): {len(pfail_success_points)}")

    return token_points, pfail_fail_points, pfail_success_points



def _plot_binned_series(ax, centers, means, stds, counts, color, label):
    valid = [(c, m, s) for c, m, s, cnt in zip(centers, means, stds, counts) if not np.isnan(m) and cnt > 0]
    if not valid:
        return
    cx, my, sy = zip(*valid)
    ax.errorbar(cx, my, yerr=sy, fmt="o-", color=color, linewidth=2, elinewidth=1.2, capsize=4, capthick=1.2, label=label)

def plot_token_error(points, outdir):
    centers, means, stds, counts = bin_and_aggregate(points)

    fig, ax = plt.subplots(figsize=(9, 5))
    _plot_binned_series(ax, centers, means, stds, counts, "steelblue", "Mean relative error ± 1 std")
    ax.set_xlabel("Token consumption (%)", fontsize=14)
    ax.set_ylabel("E[remaining token] relative error", fontsize=14)
    ax.set_title("Remaining Token Relative Error vs Token Consumption", fontsize=15)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12)
    fig.tight_layout()
    out = outdir / "mrp_loo_token_error.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


def plot_pfail(fail_points, success_points, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    numerical = {}

    for ax, points, outcome, color, fixed_ylim in [(axes[0], fail_points, "Fail", "crimson", True), (axes[1], success_points, "Success", "steelblue",  False)]:
        centers, means, stds, counts = bin_and_aggregate(points)
        _plot_binned_series(ax, centers, means, stds, counts, color, f"Mean P(failure) ± 1 std")
        ax.set_xlabel("Trace completion (%)", fontsize=14)
        ax.set_ylabel("P(failure)", fontsize=14)
        ax.set_title(f"{outcome} traces", fontsize=14)
        ax.set_xlim(0, 100)
        if fixed_ylim:
            ax.set_ylim(-0.05, 1.05)
        else:
            ax.autoscale(axis="y")
            ylo, yhi = ax.get_ylim()
            margin = (yhi - ylo) * 0.1
            ax.set_ylim(max(ylo - margin, -0.05), min(yhi + margin, 1.05))
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12)

        numerical[outcome.lower()] = [{"pct_completion": c, "mean_pfail": m, "std_pfail": s, "n_points": cnt} for c, m, s, cnt in zip(centers, means, stds, counts) if not np.isnan(m)]

    # print out table so we cna report on actual values in graph
    for outcome_key in ("fail", "success"):
        rows = numerical.get(outcome_key, [])
        print(f"\nP(failure) by completion bin — {outcome_key.upper()} traces:")
        print(f"{'Bin center (%)'}, {'mean P(fail)'}, {'std'}, {'n'}")
        for row in rows:
            print(f"{row['pct_completion']},  {row['mean_pfail']}, {row['std_pfail']}, {row['n_points']}")

    json_out = outdir / "mrp_loo_pfail_values.json"
    with open(json_out, "w") as f:
        json.dump(numerical, f, indent=2)
    print(f"-> {json_out}")

    fig.suptitle("Mean P(failure) vs Trace Completion", fontsize=16, fontweight="bold")
    fig.tight_layout()
    out = outdir / "mrp_loo_pfail.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")

def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    token_pts, pfail_fail_pts, pfail_success_pts = run_loo_experiment()

    print("Plotting...")
    plot_token_error(token_pts, _OUT_DIR)
    plot_pfail(pfail_fail_pts, pfail_success_pts, _OUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
