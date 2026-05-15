import re
import os
import matplotlib.pyplot as plt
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

PROJECT_FILES = {
    "DetectPalindromes": "detectpalindromes",
    "FibonacciNumbers": "fibonaccinumbers",
    "Wordle": "wordle",
    "TriviaQuiz": "triviaquiz",
    "EpisodeChooseYourStory": "episodechooseyourstory",
}

PASS_COLOR = "#4caf50"
FAIL_COLOR = "#f44336"

def extract_total_tokens(filepath):
    with open(filepath) as f:
        text = f.read()
    match = re.search(r"Total tokens\s*:\s*(\d+)", text)
    if not match:
        raise ValueError(f"Could not find 'Total tokens' in {filepath}")
    return int(match.group(1))

def main():
    projects = list(PROJECT_FILES.keys())
    n = len(projects)

    run1_tokens, run2_tokens, run1_colors, run2_colors = [], [], [], []

    for name in projects:
        prefix = PROJECT_FILES[name]
        r1 = extract_total_tokens(os.path.join(MOTIVATION_DIR, f"{prefix}_run1.txt"))
        r2 = extract_total_tokens(os.path.join(MOTIVATION_DIR, f"{prefix}_run2.txt"))
        run1_tokens.append(r1)
        run2_tokens.append(r2)
        run1_colors.append(PASS_COLOR if RUN_STATUS[name]["run1"] else FAIL_COLOR)
        run2_colors.append(PASS_COLOR if RUN_STATUS[name]["run2"] else FAIL_COLOR)

    x = np.arange(n)
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(x - bar_width / 2, run1_tokens, bar_width, color=run1_colors, label="Run 1 (max iter = 3)", edgecolor="white")
    bars2 = ax.bar(x + bar_width / 2, run2_tokens, bar_width, color=run2_colors, label="Run 2 (max iter = 8)", edgecolor="white", hatch="//")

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
    ]
    ax.legend(handles=legend_elements, fontsize=13)

    ax.bar_label(bars1, fmt=lambda v: f"{int(v):,}", padding=4, fontsize=11, rotation=45)
    ax.bar_label(bars2, fmt=lambda v: f"{int(v):,}", padding=4, fontsize=11, rotation=45)

    ax.set_ylim(0, max(run1_tokens + run2_tokens) * 1.25)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "..", "..", "eval", "results", "motivation_token_usage.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved to {out_path}")
    plt.show()

if __name__ == "__main__":
    main()
