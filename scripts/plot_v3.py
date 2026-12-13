"""Plot replayed model contrasts and the direction of insufficient-evidence errors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(reports, output):
    paired_key = "sol62-joint-full_minus_luna-joint-full_strict"
    paired = [(name, report["paired"][paired_key]) for name, report in reports if paired_key in report["paired"]]
    error = [(name, report["conditions"]["sol62-joint-full"]["insufficient_diagnostic"])
             for name, report in reports if "sol62-joint-full" in report["conditions"]]
    if not paired or not error:
        raise ValueError("Provide replayed joint comparisons with complete model conditions.")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    for y, (name, row) in enumerate(paired):
        d = 100 * row["right_minus_left"]
        bounds = row["product_cluster_95_interval"]
        if bounds is not None:
            a.hlines(y, *(100 * value for value in bounds), color="#2e6397", linewidth=2.0)
        a.plot(d, y, marker="o", color="#173c62")
        a.annotate(f"{d:+.1f} pp · n={row['paired']}", (d, y), xytext=(6, 8), textcoords="offset points",
                   fontsize=8.5, color="#173c62")
    a.axvline(0, color="#7f8490", linewidth=1, linestyle="--")
    a.set_aspect("auto")
    a.set_yticks(range(len(paired)), [name for name, _ in paired])
    a.set_ylim(len(paired) - 0.5, -0.6)
    a.set_xlabel("Paired difference, percentage points")
    a.set_title("Strict pass rate · 6.2 Sol vs Luna", loc="left", fontweight="semibold")

    segments = (("invalid", "Predicted invalid", "#bc5755"), ("insufficient", "Predicted insufficient", "#357b8c"),
                ("valid", "Predicted valid", "#e3b05d"))
    for y, (_, row) in enumerate(error):
        left = 0.0
        n = row["planned"]
        for key, label, colour in segments:
            count = row[key]
            if count:
                b.barh(y, 100 * count / n, left=left, height=0.48, label=label if y == 0 else None,
                       color=colour)
                if 100 * count / n >= 9:
                    b.text(left + 50 * count / n, y, str(count), ha="center", va="center", color="white")
            left += 100 * count / n
        if left < 100:
            b.barh(y, 100 - left, left=left, height=0.48, color="#f1f0ee")
    b.set_yticks(range(len(error)), [f"{name} · n={row['planned']}" for name, row in error])
    b.invert_yaxis()
    b.set_xlim(0, 100)
    b.set_xlabel("Share of planned insufficient-evidence items, %")
    b.set_title("Reference label insufficient · 6.2 Sol", loc="left", fontweight="semibold")
    b.legend(handles=[matplotlib.patches.Patch(color=c, label=l) for _, l, c in segments]
             + [matplotlib.patches.Patch(color="#f1f0ee", label="Unavailable")],
             loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=8)
    for axis in (a, b):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color="#e9e9e9", linewidth=0.7, zorder=0)
        axis.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", metavar="LABEL=JSON", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        entries = [item.split("=", 1) for item in args.report]
        draw([(name, json.loads(Path(path).read_text(encoding="utf-8"))) for name, path in entries], args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
