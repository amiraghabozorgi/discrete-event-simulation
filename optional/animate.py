"""Animate a bounded prefix of the observed event trace."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]


def animate(output, events):
    trace = pd.read_csv(ROOT / "results/trace.csv")
    if not 2 <= events <= len(trace):
        raise ValueError(f"Choose between 2 and {len(trace)} events.")
    trace = trace.iloc[:events]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set(
        xlim=(0, trace.time.max() * 1.04),
        ylim=(-0.15, max(trace.waiting) + 1),
        xlabel="Simulation time",
        ylabel="Jobs waiting",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    (line,) = ax.step([], [], where="post", color="#236399", lw=2)
    (point,) = ax.plot([], [], "o", color="#c15d20")
    title = ax.set_title("Pooled queue", loc="left")
    fig.tight_layout()

    def update(i):
        row = trace.iloc[i]
        section = trace.iloc[: i + 1]
        line.set_data([0, *section.time], [0, *section.waiting])
        point.set_data([row.time], [row.waiting])
        title.set_text(
            f"Event {i + 1} of {events}   /   Request {row.request}   /   {row.event}"
        )
        return line, point, title

    output.parent.mkdir(exist_ok=True, parents=True)
    clip = FuncAnimation(fig, update, frames=events, repeat=False)
    clip.save(output, writer=PillowWriter(fps=6))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=80)
    parser.add_argument("--output", type=Path, default=ROOT / "build/queue.gif")
    args = parser.parse_args()
    animate(args.output, args.events)
