"""Plot a paired flow-change trace using optional Matplotlib."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("--trace", type=Path, default=folder / "feedback_trace.csv")
    parser.add_argument("--output", type=Path, default=folder / "feedback_trace.png")
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np

    cases = {}
    with args.trace.open() as stream:
        for row in csv.DictReader(stream):
            cases.setdefault(row["case"], []).append(row)
    fig, axes = plt.subplots(3, len(cases), figsize=(12, 7), sharex="col", sharey="row", squeeze=False)
    fig.suptitle("Shadow Hand pouring under a mid-pour flow change", x=.10, ha="left", fontsize=17, weight="bold")
    for column, (label, rows) in enumerate(cases.items()):
        time = np.array([float(row["time_s"]) for row in rows])
        flow = np.array([float(row["flow_multiplier"]) for row in rows])
        capacity = int(rows[0].get("mug_capacity", 48))
        target = int(rows[0].get("target", 24)) * 100 / capacity
        actual = np.array([float(row["cup_parcels"]) for row in rows]) * 100 / capacity
        sensed = np.array([float(row["scale_parcels"]) for row in rows]) * 100 / capacity
        wrist = np.rad2deg([float(row["wrist_rad"]) for row in rows])
        cutoffs = [float(row["time_s"]) for i, row in enumerate(rows)
                   if i and row["phase"] == "weigh" and rows[i - 1]["phase"] != "weigh"]
        axes[0, column].set_title(label.capitalize(), loc="left", fontsize=13, weight="bold")
        axes[0, column].plot(time, flow, color="#88542d", lw=2.2)
        axes[1, column].axhline(target, color="#8798a1", lw=1, ls="--", label=f"{target:.0f}% target")
        axes[1, column].step(time, actual, where="post", color="#126d77", lw=2.2, label="Water in mug")
        axes[1, column].plot(time, sensed, color="#6d78a4", lw=1.3, ls=":", label="Delayed scale reading")
        axes[1, column].annotate(f"{actual[-1]:.1f}% final", (time[-1], actual[-1]), xytext=(-3, -18),
                                 textcoords="offset points", ha="right", color="#126d77", fontsize=10)
        axes[2, column].plot(time, wrist, color="#234e76", lw=2)
        for i, when in enumerate(cutoffs):
            axes[2, column].axvline(when, color="#aa633a", lw=1.3, ls="--",
                                    label="Begins returning upright" if i == 0 else None)
        axes[2, column].set_xlabel("Time (s)")
        axes[2, column].set_xlim(3.1, max(float(records[-1]["time_s"]) for records in cases.values()) + .15)

    for row, label in enumerate(("Flow multiplier", "Mug fill (%)", "Wrist pitch (°)")):
        axes[row, 0].set_ylabel(label)
    axes[1, -1].legend(loc="lower right", frameon=False, fontsize=9)
    axes[2, -1].legend(loc="upper right", frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.19)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(args.output, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
