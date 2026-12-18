"""Tabular Q-Learning agent implemented with NumPy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from environment import TreasureEnvironment


class QLearningAgent:
    def __init__(
        self,
        environment: TreasureEnvironment,
        learning_rate: float = 0.18,
        discount_factor: float = 0.96,
        epsilon: float = 1.0,
        epsilon_min: float = 0.04,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in the interval (0, 1].")
        if not 0 <= discount_factor <= 1:
            raise ValueError("discount_factor must be in the interval [0, 1].")
        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon values must be in the interval [0, 1].")
        if epsilon_decay <= 0 or epsilon_decay > 1:
            raise ValueError("epsilon_decay must be in the interval (0, 1].")
        self.environment = environment
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_values = np.zeros(
            (environment.state_count, environment.action_count), dtype=np.float32
        )
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state: int, explore: bool = True) -> int:
        if not 0 <= state < self.q_values.shape[0]:
            raise ValueError(f"State index {state} is outside the Q-table.")
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.environment.action_count))
        state_values = self.q_values[state]
        best_actions = np.flatnonzero(state_values == state_values.max())
        return int(self.rng.choice(best_actions))

    def learn(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        if not 0 <= state < self.q_values.shape[0]:
            raise ValueError("state index is outside the Q-table.")
        if not 0 <= action < self.q_values.shape[1]:
            raise ValueError("action index is outside the Q-table.")
        if not 0 <= next_state < self.q_values.shape[0]:
            raise ValueError("next_state index is outside the Q-table.")
        future_value = 0.0 if done else float(self.q_values[next_state].max())
        old_value = float(self.q_values[state, action])
        target = reward + self.discount_factor * future_value
        updated_value = old_value + self.learning_rate * (target - old_value)
        self.q_values[state, action] = updated_value
        return updated_value

    def finish_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "difficulty": self.environment.difficulty,
            "rows": self.environment.layout.rows,
            "columns": self.environment.layout.columns,
            "collectible_count": self.environment.collectible_count,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
        }
        np.savez_compressed(
            destination,
            q_values=self.q_values,
            metadata=np.asarray(json.dumps(metadata)),
        )
        return destination

    def load(self, path: str | Path) -> None:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Q-table file does not exist: {source}")
        with np.load(source, allow_pickle=False) as archive:
            q_values = archive["q_values"]
            metadata = json.loads(str(archive["metadata"].item()))
        expected_shape = self.q_values.shape
        if q_values.shape != expected_shape:
            raise ValueError(
                f"Q-table shape {q_values.shape} does not match expected {expected_shape}."
            )
        if metadata.get("difficulty") != self.environment.difficulty:
            raise ValueError(
                f"Saved model is for {metadata.get('difficulty')!r}, not "
                f"{self.environment.difficulty!r}."
            )
        self.q_values = q_values.astype(np.float32, copy=True)
        self.epsilon = float(metadata.get("epsilon", self.epsilon_min))
