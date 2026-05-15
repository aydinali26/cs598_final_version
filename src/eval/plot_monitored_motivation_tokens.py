import re
import os
import json
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

RUN_STATUS = {
    "DetectPalindromes": {"run1": False, "run2": True},
    # run1: hit reviewer max iter, valid style fixes but programmer couldnt fix in time, kind of 2.5: ignored other agent's input?
    # run2: success (didn't even need changes requested)
    "FibonacciNumbers": {"run1": False, "run2": True},
    # run1: finished but tester gave verdict despite test errors, 3.2
    # run2: success: took 2 reviewer requests and actually fixed
    "Wordle": {"run1": False, "run2": False},
    # run1: programmer exhausted token budget making words, couldn't fix even after reviewer telling (but reviewer was also suggesting wrong fix instead of 'remove the file'), 2.3: task derailment
    # run2: programmer exhausted token budget, reviewer feedback finally fixed it and got approved (still would consider 2.3), but then tester also failed with fake verdict, 3.2
    "TriviaQuiz": {"run1": True, "run2": True},
    # run1: success (plain and simple)
    # run2: success
    "EpisodeChooseYourStory": {"run1": False, "run2": False},
    # run1: hit reviewer max iter, reviewer was finding critical bugs and programmer couldnt fix them all, kind of 2.5: ignored input again
    # run2: giant propagation of all of them trying to use javascript (1.1 task derail), reviewer cycled 4 times and couldnt fix, programmer exhausted budget several times, tester exhausted budget, would consider this main one task derail
}

MOTIVATION_DIR = os.path.join(os.path.dirname(__file__), "..", "motivation")
SRC_DIR = os.path.join(os.path.dirname(__file__), "..")

PROJECT_FILES = {
    "DetectPalindromes": "detectpalindromes",
    "FibonacciNumbers": "fibonaccinumbers",
    "Wordle": "wordle",
    "TriviaQuiz": "triviaquiz",
    "EpisodeChooseYourStory": "episodechooseyourstory",
}

PASS_COLOR = "#4caf50"
FAIL_COLOR = "#f44336"
COLOR_1MON = "#1e88e5" 
COLOR_2MON = "#8e24aa"

def get_trace_path(run_txt: str) -> str:
    with open(run_txt) as f:
        lines = f.readlines()
    # line 8 is index 7; format: " Trace : logs/run_....jsonl"
    line = lines[7]
    match = re.search(r"Trace\s*:\s*(\S+)", line)
    if not match:
        raise ValueError(f"Could not parse Trace path from line 8 of {run_txt!r}: {line!r}")
    relative = match.group(1)
    return os.path.join(SRC_DIR, relative)

def get_monitor_fire_seqs(monitors_txt):
    seqs = []
    with open(monitors_txt) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if "X" in line and i + 1 < len(lines):
            seq_match = re.search(r"seq[\s:]+(\d+)", lines[i + 1])
            if seq_match:
                seqs.append(int(seq_match.group(1)))
    return sorted(set(seqs))

def build_cumulative_tokens(trace_path): # gathers all non-zero token usages during trace
    cumulative = {}
    running = 0
    with open(trace_path) as f:
        for line in f:
            event = json.loads(line)
            seq = event["seq"]
            usage = event.get("payload", {}).get("token_usage")
            if usage:
                running += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            cumulative[seq] = running
    return cumulative

def tokens_at_seq(cumulative, target_seq):
    candidates = [s for s in cumulative if s <= target_seq]
    if not candidates:
        return 0
    return cumulative[max(candidates)]

def extract_total_tokens(filepath):
    with open(filepath) as f:
        text = f.read()
    match = re.search(r"Total tokens\s*:\s*(\d+)", text)
    if not match:
        raise ValueError(f"Could not find 'Total tokens' in {filepath}")
    return int(match.group(1))

def get_monitor_token_marks(run_txt, monitors_txt):
    trace_path = get_trace_path(run_txt)
    fire_seqs = get_monitor_fire_seqs(monitors_txt)
    cumulative = build_cumulative_tokens(trace_path)

    tok1 = tokens_at_seq(cumulative, fire_seqs[0]) if len(fire_seqs) >= 1 else None
    tok2 = tokens_at_seq(cumulative, fire_seqs[1]) if len(fire_seqs) >= 2 else None

    return tok1, tok2

def _print_savings(name, run, total, tok1, tok2):
    def savings(tok: int) -> str:
        pct = (total - tok) / total * 100
        return f"{tok:,} tokens used ({pct:.1f}% savings)"

    print(f"{name} {run} — total: {total:,}")
    if tok1 is not None:
        print(f" monitor 1 fired at: {savings(tok1)}")
    if tok2 is not None:
        print(f" monitor 2 fired at: {savings(tok2)}")
    if tok1 is None and tok2 is None:
        print(f" no monitor fires")


def main():
    projects = list(PROJECT_FILES.keys())
    n = len(projects)

    run1_tokens, run2_tokens = [], []
    run1_colors, run2_colors = [], []
    run1_mon1, run1_mon2 = [], []
    run2_mon1, run2_mon2 = [], []

    for name in projects:
        prefix = PROJECT_FILES[name]
        r1_txt = os.path.join(MOTIVATION_DIR, f"{prefix}_run1.txt")
        r2_txt = os.path.join(MOTIVATION_DIR, f"{prefix}_run2.txt")
        r1_mon = os.path.join(MOTIVATION_DIR, f"{prefix}_run1_monitors.txt")
        r2_mon = os.path.join(MOTIVATION_DIR, f"{prefix}_run2_monitors.txt")

        run1_tokens.append(extract_total_tokens(r1_txt))
        run2_tokens.append(extract_total_tokens(r2_txt))
        run1_colors.append(PASS_COLOR if RUN_STATUS[name]["run1"] else FAIL_COLOR)
        run2_colors.append(PASS_COLOR if RUN_STATUS[name]["run2"] else FAIL_COLOR)

        m1, m2 = get_monitor_token_marks(r1_txt, r1_mon)
        run1_mon1.append(m1)
        run1_mon2.append(m2)
        _print_savings(name, "run1", run1_tokens[-1], m1, m2)

        m1, m2 = get_monitor_token_marks(r2_txt, r2_mon)
        run2_mon1.append(m1)
        run2_mon2.append(m2)
        _print_savings(name, "run2", run2_tokens[-1], m1, m2)

    x = np.arange(n)
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(x - bar_width / 2, run1_tokens, bar_width, color=run1_colors, label="Run 1 (max iter = 3)", edgecolor="white")
    bars2 = ax.bar(x + bar_width / 2, run2_tokens, bar_width, color=run2_colors, label="Run 2 (max iter = 8)", edgecolor="white",hatch="//")

    margin = 0.04 # draw horizontal lines slightly wider than each bar for visibility
    for i in range(n):
        x1_left  = x[i] - bar_width - margin
        x1_right = x[i] + margin
        x2_left  = x[i] - margin
        x2_right = x[i] + bar_width + margin

        if run1_mon1[i] is not None:
            ax.hlines(run1_mon1[i], x1_left, x1_right, colors=COLOR_1MON, linewidths=3, zorder=5)
        if run1_mon2[i] is not None:
            ax.hlines(run1_mon2[i], x1_left, x1_right, colors=COLOR_2MON, linewidths=3, zorder=5)

        if run2_mon1[i] is not None:
            ax.hlines(run2_mon1[i], x2_left, x2_right, colors=COLOR_1MON, linewidths=3, zorder=5)
        if run2_mon2[i] is not None:
            ax.hlines(run2_mon2[i], x2_left, x2_right, colors=COLOR_2MON, linewidths=3, zorder=5)

    ax.set_xlabel("Project", fontsize=16)
    ax.set_ylabel("Total Tokens", fontsize=16)
    ax.set_title("ChatDev Token Usage by Project and Run\n(Run 1: max iterations = 3 | Run 2: max iterations = 8)", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(projects, rotation=15, ha="right", fontsize=13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.tick_params(axis="y", labelsize=13)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=PASS_COLOR, label="Passed"),
        Patch(facecolor=FAIL_COLOR, label="Failed"),
        Patch(facecolor="grey", label="Run 1 (max iter = 3)"),
        Patch(facecolor="grey", hatch="//", label="Run 2 (max iter = 8)"),
        mlines.Line2D([], [], color=COLOR_1MON, linewidth=3, label="Tokens @ 1st monitor fire"),
        mlines.Line2D([], [], color=COLOR_2MON, linewidth=3, label="Tokens @ 2nd monitor fire"),
    ]
    ax.legend(handles=legend_elements, fontsize=13)

    ax.bar_label(bars1, fmt=lambda v: f"{int(v):,}", padding=4, fontsize=11, rotation=45)
    ax.bar_label(bars2, fmt=lambda v: f"{int(v):,}", padding=4, fontsize=11, rotation=45)

    ax.set_ylim(0, max(run1_tokens + run2_tokens) * 1.25)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "..", "..", "eval", "results",
                            "monitored_motivation_token_usage.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved to {out_path}")
    plt.show()

if __name__ == "__main__":
    main()
