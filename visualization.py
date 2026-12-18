"""Save learning curves, evaluation comparisons, and a PDF chart report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from train import TrainingHistory


def save_training_visualizations(
    history: TrainingHistory,
    results_directory: str | Path = "results",
    trained_evaluation: pd.DataFrame | None = None,
    untrained_evaluation: pd.DataFrame | None = None,
) -> list[Path]:
    output_directory = Path(results_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    frame = history.to_frame()
    rolling_window = max(1, min(50, len(frame) // 20))
    frame["rolling_reward"] = frame["reward"].rolling(
        rolling_window, min_periods=1
    ).mean()
    created: list[Path] = []
    pdf_path = output_directory / f"learning_report_{history.difficulty.lower()}.pdf"

    with PdfPages(pdf_path) as pdf:

        def save(figure: plt.Figure, name: str) -> None:
            destination = output_directory / name
            figure.savefig(destination, dpi=160, bbox_inches="tight")
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
            created.append(destination)

        figure, axis = plt.subplots(figsize=(11, 5))
        axis.plot(frame["episode"], frame["reward"], color="#9FBAD0", alpha=0.55)
        axis.plot(
            frame["episode"],
            frame["rolling_reward"],
            color="#115E59",
            linewidth=2.2,
            label=f"{rolling_window}-episode rolling mean",
        )
        axis.set_title(f"Q-Learning reward curve — {history.difficulty}")
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Episode reward")
        axis.legend()
        axis.grid(alpha=0.2)
        figure.tight_layout()
        save(figure, f"rewards_per_episode_{history.difficulty.lower()}.png")

        figure, axis = plt.subplots(figsize=(11, 5))
        window = min(100, max(5, len(frame) // 10))
        success_trend = frame["success"].astype(float).rolling(
            window, min_periods=1
        ).mean()
        treasure_trend = frame["treasures"].rolling(window, min_periods=1).mean()
        axis.plot(
            frame["episode"],
            success_trend,
            color="#15803D",
            linewidth=2,
            label=f"Success rate ({window}-episode mean)",
        )
        axis.plot(
            frame["episode"],
            treasure_trend / max(1, max(history.treasures)),
            color="#D97706",
            linewidth=2,
            label="Treasure collection (scaled)",
        )
        axis.set_ylim(0, 1.05)
        axis.set_title("Learning progress: success and treasure collection")
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Proportion / normalized count")
        axis.legend()
        axis.grid(alpha=0.2)
        figure.tight_layout()
        save(figure, f"learning_progress_{history.difficulty.lower()}.png")

        figure, axis = plt.subplots(figsize=(11, 5))
        axis.hist(
            frame["steps"],
            bins=min(30, max(5, int(np.sqrt(len(frame))))),
            color="#7C3AED",
            edgecolor="white",
            alpha=0.9,
        )
        axis.set_title("Episode length distribution")
        axis.set_xlabel("Steps per episode")
        axis.set_ylabel("Number of episodes")
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        save(figure, f"steps_per_episode_{history.difficulty.lower()}.png")

        figure, axis = plt.subplots(figsize=(11, 5))
        axis.plot(frame["episode"], frame["epsilon"], color="#EA580C", linewidth=2)
        axis.set_title("Exploration schedule (epsilon decay)")
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Exploration probability")
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.2)
        figure.tight_layout()
        save(figure, f"exploration_schedule_{history.difficulty.lower()}.png")

        if trained_evaluation is not None and untrained_evaluation is not None:
            figure, axes = plt.subplots(1, 2, figsize=(11, 5))
            datasets = [untrained_evaluation, trained_evaluation]
            labels = ["Untrained random", "Trained Q-learning"]
            colors = ["#94A3B8", "#0F766E"]
            for dataset, label, color in zip(datasets, labels, colors):
                for axis, column in zip(axes, ("reward", "steps")):
                    values = np.sort(dataset[column].to_numpy())
                    cumulative = np.arange(1, len(values) + 1) / len(values)
                    axis.step(
                        values,
                        cumulative,
                        where="post",
                        label=label,
                        color=color,
                        linewidth=2,
                    )
            axes[0].set_title("Evaluation reward distribution")
            axes[0].set_xlabel("Reward")
            axes[0].set_ylabel("Cumulative probability")
            axes[1].set_title("Evaluation steps distribution")
            axes[1].set_xlabel("Steps")
            axes[1].set_ylabel("Cumulative probability")
            for axis in axes:
                axis.legend()
                axis.grid(alpha=0.2)
            figure.tight_layout()
            save(figure, f"q_learning_performance_{history.difficulty.lower()}.png")

            created.append(
                save_evaluation_visualization(
                    trained_evaluation,
                    untrained_evaluation,
                    history.difficulty,
                    output_directory,
                )
            )

    return created + [pdf_path]


def save_evaluation_visualization(
    trained: pd.DataFrame,
    untrained: pd.DataFrame,
    difficulty: str,
    results_directory: str | Path = "results",
) -> Path:
    output_directory = Path(results_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    comparison = [
        ("Average reward", "reward", "higher is better"),
        ("Success rate", "success", "higher is better"),
        ("Average steps", "steps", "lower is better"),
        ("Treasures collected", "treasures", "higher is better"),
    ]
    figure, axes = plt.subplots(1, len(comparison), figsize=(16, 5))
    for axis, (label, column, direction) in zip(axes, comparison):
        baseline = float(untrained[column].mean())
        learned = float(trained[column].mean())
        axis.plot([0, 1], [baseline, learned], color="#94A3B8", linewidth=2, zorder=1)
        axis.scatter([0], [baseline], color="#94A3B8", s=85, zorder=2, label="Random")
        axis.scatter([1], [learned], color="#0F766E", s=85, zorder=2, label="Trained")
        axis.annotate(
            f"{baseline:.2f}",
            (0, baseline),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )
        axis.annotate(
            f"{learned:.2f}",
            (1, learned),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )
        axis.set_xticks([0, 1], ["Random", "Trained"])
        axis.set_title(f"{label}\n{direction}")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(f"Trained vs untrained agent — {difficulty} evaluation")
    figure.tight_layout()
    destination = output_directory / f"evaluation_comparison_{difficulty.lower()}.png"
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination
