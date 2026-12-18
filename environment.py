"""Grid-world environment for the AI Treasure Hunter game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class Position(NamedTuple):
    row: int
    column: int


@dataclass(frozen=True)
class MapLayout:
    name: str
    rows: int
    columns: int
    start: Position
    exit: Position
    treasures: tuple[Position, ...]
    coins: tuple[Position, ...]
    traps: tuple[Position, ...]
    walls: frozenset[Position]

    @property
    def collectibles(self) -> tuple[Position, ...]:
        return self.treasures + self.coins


MAPS: dict[str, MapLayout] = {
    "Easy": MapLayout(
        name="Sunlit Ruins",
        rows=8,
        columns=8,
        start=Position(0, 0),
        exit=Position(7, 7),
        treasures=(Position(1, 6), Position(5, 5)),
        coins=(Position(2, 2), Position(6, 3)),
        traps=(Position(3, 5),),
        walls=frozenset(
            {
                Position(1, 1),
                Position(1, 3),
                Position(2, 3),
                Position(3, 3),
                Position(4, 1),
                Position(4, 2),
                Position(6, 5),
            }
        ),
    ),
    "Medium": MapLayout(
        name="Mossy Labyrinth",
        rows=8,
        columns=8,
        start=Position(0, 0),
        exit=Position(7, 7),
        treasures=(Position(0, 6), Position(5, 6), Position(6, 1)),
        coins=(Position(2, 2), Position(4, 4)),
        traps=(Position(1, 5), Position(5, 2)),
        walls=frozenset(
            {
                Position(0, 3),
                Position(1, 1),
                Position(1, 3),
                Position(2, 3),
                Position(2, 5),
                Position(3, 1),
                Position(3, 5),
                Position(4, 1),
                Position(4, 5),
                Position(5, 4),
                Position(6, 4),
                Position(6, 6),
            }
        ),
    ),
    "Hard": MapLayout(
        name="Obsidian Cavern",
        rows=8,
        columns=8,
        start=Position(0, 0),
        exit=Position(7, 7),
        treasures=(Position(0, 7), Position(4, 6), Position(7, 1)),
        coins=(Position(2, 1), Position(3, 5), Position(6, 3)),
        traps=(Position(1, 4), Position(3, 2), Position(5, 6)),
        walls=frozenset(
            {
                Position(0, 2),
                Position(1, 2),
                Position(1, 6),
                Position(2, 4),
                Position(2, 6),
                Position(3, 4),
                Position(4, 1),
                Position(4, 3),
                Position(5, 1),
                Position(5, 4),
                Position(6, 1),
                Position(6, 5),
                Position(7, 5),
            }
        ),
    ),
}

ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_DELTAS = (
    Position(-1, 0),
    Position(1, 0),
    Position(0, -1),
    Position(0, 1),
)


class TreasureEnvironment:
    """Finite grid world with collectible-aware Markov states."""

    STEP_PENALTY = -0.15
    WALL_PENALTY = -2.0
    TRAP_PENALTY = -8.0
    TREASURE_REWARD = 25.0
    COIN_REWARD = 8.0
    EXIT_REWARD = 60.0
    EARLY_EXIT_PENALTY = -3.0
    PROGRESS_REWARD = 0.12

    def __init__(self, difficulty: str = "Easy", max_steps: int = 250) -> None:
        if difficulty not in MAPS:
            raise ValueError(f"Unknown difficulty {difficulty!r}; choose from {tuple(MAPS)}.")
        if max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        self.difficulty = difficulty
        self.layout = MAPS[difficulty]
        self.max_steps = max_steps
        self._item_at = {position: index for index, position in enumerate(self.layout.collectibles)}
        self.state_count = self.layout.rows * self.layout.columns * (1 << len(self._item_at))
        self.action_count = len(ACTION_NAMES)
        self.position = self.layout.start
        self.collected_mask = 0
        self.steps = 0
        self.total_reward = 0.0
        self.done = False
        self.reset()

    @property
    def all_collected(self) -> bool:
        return self.collected_mask == (1 << len(self._item_at)) - 1

    @property
    def treasures_collected(self) -> int:
        return sum(
            bool(self.collected_mask & (1 << index))
            for index in range(len(self.layout.treasures))
        )

    @property
    def coins_collected(self) -> int:
        return sum(
            bool(self.collected_mask & (1 << index))
            for index in range(
                len(self.layout.treasures), len(self.layout.collectibles)
            )
        )

    @property
    def collected_count(self) -> int:
        return self.collected_mask.bit_count()

    @property
    def collectible_count(self) -> int:
        return len(self.layout.collectibles)

    def encode_state(self) -> int:
        position_index = self.position.row * self.layout.columns + self.position.column
        return position_index * (1 << self.collectible_count) + self.collected_mask

    def reset(self) -> int:
        self.position = self.layout.start
        self.collected_mask = 0
        self.steps = 0
        self.total_reward = 0.0
        self.done = False
        return self.encode_state()

    def _distance_to_next_objective(self, position: Position) -> int:
        if not self.all_collected:
            remaining = [
                target
                for index, target in enumerate(self.layout.collectibles)
                if not self.collected_mask & (1 << index)
            ]
            return min(
                abs(position.row - target.row) + abs(position.column - target.column)
                for target in remaining
            )
        return abs(position.row - self.layout.exit.row) + abs(
            position.column - self.layout.exit.column
        )

    def step(self, action: int) -> tuple[int, float, bool, dict[str, object]]:
        if not isinstance(action, (int, np.integer)) or not 0 <= int(action) < self.action_count:
            raise ValueError(f"Action must be an integer from 0 to {self.action_count - 1}.")
        if self.done:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")

        action = int(action)
        previous_distance = self._distance_to_next_objective(self.position)
        delta = ACTION_DELTAS[action]
        target = Position(self.position.row + delta.row, self.position.column + delta.column)
        reward = self.STEP_PENALTY
        event = "move"

        if (
            target.row < 0
            or target.row >= self.layout.rows
            or target.column < 0
            or target.column >= self.layout.columns
            or target in self.layout.walls
        ):
            reward += self.WALL_PENALTY
            event = "blocked"
        else:
            self.position = target
            if target in self._item_at:
                item_index = self._item_at[target]
                item_bit = 1 << item_index
                if not self.collected_mask & item_bit:
                    self.collected_mask |= item_bit
                    if item_index < len(self.layout.treasures):
                        reward += self.TREASURE_REWARD
                        event = "treasure"
                    else:
                        reward += self.COIN_REWARD
                        event = "coin"

            if target in self.layout.traps:
                reward += self.TRAP_PENALTY
                event = "trap"

            if target == self.layout.exit:
                if self.all_collected:
                    reward += self.EXIT_REWARD
                    event = "victory"
                    self.done = True
                else:
                    reward += self.EARLY_EXIT_PENALTY
                    event = "exit_locked"

            if not self.done and event not in ("coin", "treasure"):
                next_distance = self._distance_to_next_objective(self.position)
                reward += self.PROGRESS_REWARD * (previous_distance - next_distance)

        self.steps += 1
        if self.steps >= self.max_steps and not self.done:
            self.done = True
            event = "time_limit"
        self.total_reward += reward
        info: dict[str, object] = {
            "event": event,
            "position": self.position,
            "collected": self.collected_count,
            "collectible_count": self.collectible_count,
            "treasures": self.treasures_collected,
            "coins": self.coins_collected,
            "steps": self.steps,
            "success": event == "victory",
        }
        return self.encode_state(), reward, self.done, info

    def observation(self) -> dict[str, object]:
        return {
            "position": self.position,
            "collected_mask": self.collected_mask,
            "collected": self.collected_count,
            "collectible_count": self.collectible_count,
            "treasures": self.treasures_collected,
            "coins": self.coins_collected,
            "steps": self.steps,
            "reward": self.total_reward,
            "done": self.done,
            "success": self.done and self.position == self.layout.exit and self.all_collected,
        }
