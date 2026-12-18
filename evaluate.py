"""Evaluate greedy policies and compare trained and untrained agents."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from environment import TreasureEnvironment
from q_learning import QLearningAgent


def evaluate_agent(
    agent: QLearningAgent,
    episodes: int = 100,
    trained: bool = True,
    seed: int = 2025,
) -> pd.DataFrame:
    if episodes < 1:
        raise ValueError("episodes must be a positive integer.")
    environment = agent.environment
    rng = np.random.default_rng(seed)
    rows = []
    for episode in range(1, episodes + 1):
        state = environment.reset()
        done = False
        while not done:
            if trained:
                action = agent.choose_action(state, explore=False)
            else:
                action = int(rng.integers(environment.action_count))
            state, _, done, _ = environment.step(action)
        observation = environment.observation()
        rows.append(
            {
                "episode": episode,
                "reward": environment.total_reward,
                "steps": environment.steps,
                "success": bool(observation["success"]),
                "treasures": environment.treasures_collected,
                "coins": environment.coins_collected,
            }
        )
    return pd.DataFrame(rows)


def summarize_evaluation(results: pd.DataFrame, label: str) -> dict[str, float | str]:
    if results.empty:
        raise ValueError("Evaluation results cannot be empty.")
    return {
        "agent": label,
        "episodes": len(results),
        "average_reward": float(results["reward"].mean()),
        "success_rate": float(results["success"].mean()),
        "average_steps": float(results["steps"].mean()),
        "average_treasures": float(results["treasures"].mean()),
        "average_coins": float(results["coins"].mean()),
    }


def compare_agents(
    trained_agent: QLearningAgent,
    episodes: int = 100,
    seed: int = 2025,
    results_directory: str | Path = "results",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trained = evaluate_agent(trained_agent, episodes, trained=True, seed=seed)
    untrained = evaluate_agent(trained_agent, episodes, trained=False, seed=seed)
    trained.insert(0, "policy", "Trained")
    untrained.insert(0, "policy", "Untrained random")
    comparison = pd.DataFrame(
        [
            summarize_evaluation(untrained, "Untrained random"),
            summarize_evaluation(trained, "Trained Q-learning"),
        ]
    )
    destination = Path(results_directory)
    destination.mkdir(parents=True, exist_ok=True)
    trained.to_csv(destination / "evaluation_trained.csv", index=False)
    untrained.to_csv(destination / "evaluation_untrained.csv", index=False)
    comparison.to_csv(destination / "evaluation_comparison.csv", index=False)
    return trained, untrained


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved treasure-hunting Q-table.")
    parser.add_argument("--difficulty", choices=("Easy", "Medium", "Hard"), default="Easy")
    parser.add_argument("--episodes", type=int, default=100)
    arguments = parser.parse_args()

    root = Path(__file__).resolve().parent
    environment = TreasureEnvironment(arguments.difficulty)
    agent = QLearningAgent(environment)
    model_path = root / "models" / f"q_table_{arguments.difficulty.lower()}.npz"
    agent.load(model_path)
    trained, untrained = compare_agents(
        agent,
        episodes=arguments.episodes,
        results_directory=root / "results",
    )
    from visualization import save_evaluation_visualization

    save_evaluation_visualization(
        trained, untrained, arguments.difficulty, root / "results"
    )
    summary = pd.read_csv(root / "results" / "evaluation_comparison.csv")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
