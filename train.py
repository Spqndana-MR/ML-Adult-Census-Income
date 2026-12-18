"""Train Q-learning agents and record per-episode learning metrics."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from pathlib import Path
from typing import Callable

import pandas as pd

from environment import TreasureEnvironment
from q_learning import QLearningAgent


@dataclass
class TrainingHistory:
    difficulty: str
    episodes: int
    rewards: list[float]
    steps: list[int]
    successes: list[bool]
    treasures: list[int]
    coins: list[int]
    epsilon: list[float]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "episode": range(1, self.episodes + 1),
                "reward": self.rewards,
                "steps": self.steps,
                "success": self.successes,
                "treasures": self.treasures,
                "coins": self.coins,
                "epsilon": self.epsilon,
            }
        )


def train_agent(
    agent: QLearningAgent,
    episodes: int = 1200,
    max_steps: int | None = None,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
) -> TrainingHistory:
    if episodes < 1:
        raise ValueError("episodes must be a positive integer.")
    environment = agent.environment
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        environment.max_steps = max_steps

    history = TrainingHistory(
        difficulty=environment.difficulty,
        episodes=episodes,
        rewards=[],
        steps=[],
        successes=[],
        treasures=[],
        coins=[],
        epsilon=[],
    )
    for episode in range(1, episodes + 1):
        state = environment.reset()
        done = False
        while not done:
            action = agent.choose_action(state, explore=True)
            next_state, reward, done, info = environment.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state

        agent.finish_episode()
        observation = environment.observation()
        history.rewards.append(environment.total_reward)
        history.steps.append(environment.steps)
        history.successes.append(bool(observation["success"]))
        history.treasures.append(environment.treasures_collected)
        history.coins.append(environment.coins_collected)
        history.epsilon.append(agent.epsilon)

        if progress_callback is not None:
            progress_callback(
                episode,
                episodes,
                environment.total_reward,
                agent.epsilon,
            )
    return history


def train_and_save(
    difficulty: str,
    episodes: int = 1200,
    models_directory: str | Path = "models",
    results_directory: str | Path = "results",
    seed: int | None = 42,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
) -> tuple[QLearningAgent, TrainingHistory]:
    environment = TreasureEnvironment(difficulty)
    agent = QLearningAgent(environment, seed=seed)
    history = train_agent(agent, episodes, progress_callback=progress_callback)
    model_path = Path(models_directory) / f"q_table_{difficulty.lower()}.npz"
    agent.save(model_path)
    results_path = Path(results_directory)
    results_path.mkdir(parents=True, exist_ok=True)
    history.to_frame().to_csv(
        results_path / f"training_history_{difficulty.lower()}.csv", index=False
    )
    return agent, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the treasure-hunting Q-learning agent.")
    parser.add_argument("--difficulty", choices=("Easy", "Medium", "Hard"), default="Easy")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    root = Path(__file__).resolve().parent
    agent, history = train_and_save(
        arguments.difficulty,
        episodes=arguments.episodes,
        models_directory=root / "models",
        results_directory=root / "results",
        seed=arguments.seed,
    )
    from evaluate import compare_agents
    from visualization import save_training_visualizations

    trained, untrained = compare_agents(
        agent,
        episodes=100,
        results_directory=root / "results",
    )
    charts = save_training_visualizations(
        history,
        root / "results",
        trained_evaluation=trained,
        untrained_evaluation=untrained,
    )
    print(f"Difficulty: {arguments.difficulty}")
    print(f"Episodes: {arguments.episodes}")
    print(f"Trained greedy success rate: {trained['success'].mean():.1%}")
    print(f"Average trained reward: {trained['reward'].mean():.2f}")
    print(f"Saved Q-table: {root / 'models' / f'q_table_{arguments.difficulty.lower()}.npz'}")
    print(f"Saved {len(charts)} charts/report files under: {root / 'results'}")


if __name__ == "__main__":
    main()
