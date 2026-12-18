"""Pygame interface for the AI Treasure Hunter environment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pygame

from environment import ACTION_NAMES, MAPS, Position, TreasureEnvironment
from evaluate import compare_agents
from q_learning import QLearningAgent
from train import TrainingHistory, train_agent
from visualization import save_training_visualizations


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
WIDTH = 1100
HEIGHT = 760
CELL_SIZE = 70
BOARD_ORIGIN = (32, 132)

COLORS = {
    "background": (13, 24, 42),
    "panel": (22, 38, 61),
    "panel_light": (31, 51, 77),
    "text": (232, 241, 250),
    "muted": (157, 177, 198),
    "teal": (45, 212, 191),
    "gold": (250, 204, 21),
    "purple": (167, 139, 250),
    "red": (248, 113, 113),
    "green": (74, 222, 128),
    "wall": (71, 85, 105),
    "floor": (31, 48, 69),
    "grid": (44, 63, 85),
}


class TreasureGame:
    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("AI Treasure Hunter | Q-Learning Adventure")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui", 20)
        self.small_font = pygame.font.SysFont("segoeui", 15)
        self.title_font = pygame.font.SysFont("segoeui", 31, bold=True)
        self.tiny_font = pygame.font.SysFont("segoeui", 12)
        self.sound_enabled = False
        self.collect_sound = None
        self.win_sound = None
        try:
            pygame.mixer.init()
            self.collect_sound = self._make_tone(660, 0.12)
            self.win_sound = self._make_tone(880, 0.26)
            self.sound_enabled = True
        except pygame.error as error:
            print(f"Audio is unavailable; continuing without sound effects: {error}")

        self.difficulty = "Easy"
        self.environment = TreasureEnvironment(self.difficulty)
        self.agent = QLearningAgent(self.environment, seed=42)
        self.mode = "menu"
        self.message = "Choose a mode, then explore the treasure map."
        self.history: TrainingHistory | None = None
        self.current_episode = 0
        self.total_episodes = 0
        self.last_ai_step = 0
        self.animation_tick = 0
        self.running = True
        self.buttons: list[tuple[pygame.Rect, str, str]] = []

    @staticmethod
    def _make_tone(frequency: float, duration: float) -> pygame.mixer.Sound:
        sample_rate = 22050
        sample_count = int(sample_rate * duration)
        timeline = np.arange(sample_count) / sample_rate
        envelope = np.linspace(1.0, 0.0, sample_count)
        waveform = (np.sin(2 * np.pi * frequency * timeline) * envelope * 5000).astype(
            np.int16
        )
        return pygame.mixer.Sound(buffer=waveform.tobytes())

    def _play_sound(self, sound: pygame.mixer.Sound | None) -> None:
        if self.sound_enabled and sound is not None:
            sound.play()

    def _model_path(self, difficulty: str | None = None) -> Path:
        selected = difficulty or self.difficulty
        return MODELS_DIR / f"q_table_{selected.lower()}.npz"

    def _set_difficulty(self, difficulty: str) -> None:
        if difficulty not in MAPS:
            raise ValueError(f"Unknown difficulty: {difficulty}")
        self.difficulty = difficulty
        self.environment = TreasureEnvironment(difficulty)
        self.agent = QLearningAgent(self.environment, seed=42)
        model_path = self._model_path()
        if model_path.is_file():
            self.agent.load(model_path)
            self.message = f"Loaded the saved {difficulty} Q-table."
        else:
            self.message = f"{difficulty} map selected. Train the AI to create its Q-table."
        self.history = None
        self.mode = "menu"

    def _reset_game(self) -> None:
        self.environment.reset()
        self.mode = "menu"
        self.message = "Episode reset. Select Human Mode, Train AI, or AI Play."

    def _train(self, episodes: int = 1200) -> None:
        self.mode = "training"
        self.total_episodes = episodes
        self.current_episode = 0
        self.message = "Q-Learning is exploring the map..."
        self._draw()
        pygame.display.flip()

        def update_progress(
            episode: int, total: int, reward: float, epsilon: float
        ) -> None:
            self.current_episode = episode
            if episode == 1 or episode == total or episode % max(1, total // 80) == 0:
                self.message = (
                    f"Training episode {episode}/{total}  |  latest reward "
                    f"{reward:.1f}  |  exploration {epsilon:.2f}"
                )
                self._draw()
                pygame.display.flip()
                pygame.event.pump()

        self.history = train_agent(
            self.agent, episodes, progress_callback=update_progress
        )
        self.agent.save(self._model_path())
        trained, untrained = compare_agents(
            self.agent, episodes=40, results_directory=RESULTS_DIR
        )
        save_training_visualizations(
            self.history,
            RESULTS_DIR,
            trained_evaluation=trained,
            untrained_evaluation=untrained,
        )
        self.environment.reset()
        self.mode = "ai"
        success_rate = float(trained["success"].mean())
        self.message = (
            f"Training complete. Greedy test success: {success_rate:.0%}. "
            "The Q-table and learning graphs are saved."
        )

    def _draw_text(
        self,
        text: str,
        position: tuple[int, int],
        color: tuple[int, int, int] | None = None,
        font: pygame.font.Font | None = None,
    ) -> pygame.Rect:
        rendered = (font or self.font).render(
            text, True, color or COLORS["text"]
        )
        rect = rendered.get_rect(topleft=position)
        self.screen.blit(rendered, rect)
        return rect

    def _draw_button(
        self,
        rect: pygame.Rect,
        label: str,
        action: str,
        active: bool = False,
    ) -> None:
        self.buttons.append((rect, action, label))
        color = COLORS["teal"] if active else COLORS["panel_light"]
        foreground = COLORS["background"] if active else COLORS["text"]
        pygame.draw.rect(self.screen, color, rect, border_radius=10)
        pygame.draw.rect(
            self.screen,
            COLORS["teal"] if active else (58, 78, 105),
            rect,
            width=2,
            border_radius=10,
        )
        text = self.font.render(label, True, foreground)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def _draw_board(self) -> None:
        layout = self.environment.layout
        origin_x, origin_y = BOARD_ORIGIN
        for row in range(layout.rows):
            for column in range(layout.columns):
                position = Position(row, column)
                rect = pygame.Rect(
                    origin_x + column * CELL_SIZE,
                    origin_y + row * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE,
                )
                fill = COLORS["wall"] if position in layout.walls else COLORS["floor"]
                pygame.draw.rect(self.screen, fill, rect, border_radius=8)
                pygame.draw.rect(
                    self.screen, COLORS["grid"], rect, width=2, border_radius=8
                )

                if position == layout.start:
                    pygame.draw.circle(
                        self.screen, COLORS["teal"], rect.center, 13, width=3
                    )
                    self._draw_text(
                        "S",
                        (rect.x + 7, rect.y + 3),
                        COLORS["teal"],
                        self.small_font,
                    )
                if position == layout.exit:
                    pygame.draw.rect(
                        self.screen,
                        COLORS["green"],
                        rect.inflate(-20, -20),
                        border_radius=8,
                    )
                    self._draw_text(
                        "EXIT",
                        (rect.x + 13, rect.y + 25),
                        COLORS["background"],
                        self.tiny_font,
                    )
                if position in layout.traps:
                    points = [
                        (rect.centerx, rect.y + 16),
                        (rect.x + 14, rect.bottom - 15),
                        (rect.right - 14, rect.bottom - 15),
                    ]
                    pygame.draw.polygon(self.screen, COLORS["red"], points)
                    pygame.draw.circle(
                        self.screen, COLORS["background"], rect.center, 3
                    )

                if position in layout.treasures:
                    item_index = layout.treasures.index(position)
                    collected = bool(self.environment.collected_mask & (1 << item_index))
                    if not collected:
                        chest = pygame.Rect(0, 0, 28, 22)
                        chest.center = rect.center
                        pygame.draw.rect(
                            self.screen, COLORS["gold"], chest, border_radius=4
                        )
                        pygame.draw.line(
                            self.screen,
                            (255, 244, 180),
                            (chest.left, chest.centery),
                            (chest.right, chest.centery),
                            3,
                        )
                    else:
                        pygame.draw.circle(
                            self.screen, COLORS["green"], rect.center, 7, width=2
                        )

                if position in layout.coins:
                    item_index = len(layout.treasures) + layout.coins.index(position)
                    collected = bool(self.environment.collected_mask & (1 << item_index))
                    if not collected:
                        pygame.draw.circle(
                            self.screen, COLORS["gold"], rect.center, 9
                        )
                        pygame.draw.circle(
                            self.screen, (255, 244, 180), rect.center, 5, width=2
                        )

        player = self.environment.position
        robot_center = (
            origin_x + player.column * CELL_SIZE + CELL_SIZE // 2,
            origin_y + player.row * CELL_SIZE + CELL_SIZE // 2,
        )
        bob = int(math.sin(self.animation_tick / 6) * 2)
        robot_center = (robot_center[0], robot_center[1] + bob)
        pygame.draw.circle(self.screen, (20, 184, 166), robot_center, 22)
        pygame.draw.circle(self.screen, (153, 246, 228), robot_center, 22, width=3)
        pygame.draw.circle(
            self.screen, COLORS["background"], (robot_center[0] - 7, robot_center[1] - 3), 3
        )
        pygame.draw.circle(
            self.screen, COLORS["background"], (robot_center[0] + 7, robot_center[1] - 3), 3
        )
        pygame.draw.arc(
            self.screen,
            COLORS["background"],
            pygame.Rect(robot_center[0] - 7, robot_center[1], 14, 8),
            math.pi,
            2 * math.pi,
            2,
        )

    def _draw_panel(self) -> None:
        panel = pygame.Rect(620, 108, 445, 610)
        pygame.draw.rect(self.screen, COLORS["panel"], panel, border_radius=18)
        self._draw_text("ADVENTURE CONTROL", (645, 130), COLORS["teal"], self.small_font)
        self._draw_text(
            f"{self.difficulty.upper()}  •  {self.environment.layout.name}",
            (645, 157),
            COLORS["text"],
            self.font,
        )
        self._draw_text(
            f"Mode: {self.mode.replace('_', ' ').title()}",
            (645, 188),
            COLORS["muted"],
            self.small_font,
        )
        self._draw_text(
            f"Chests  {self.environment.treasures_collected}/"
            f"{len(self.environment.layout.treasures)}",
            (645, 218),
            COLORS["gold"],
        )
        self._draw_text(
            f"Coins  {self.environment.coins_collected}/"
            f"{len(self.environment.layout.coins)}",
            (825, 218),
            COLORS["gold"],
        )
        self._draw_text(
            f"Steps  {self.environment.steps}/{self.environment.max_steps}",
            (645, 251),
            COLORS["muted"],
        )
        self._draw_text(
            f"Total reward  {self.environment.total_reward:.1f}",
            (645, 280),
            COLORS["muted"],
        )
        if self.mode == "training":
            progress = self.current_episode / max(1, self.total_episodes)
            pygame.draw.rect(
                self.screen, COLORS["floor"], pygame.Rect(645, 317, 385, 14), border_radius=7
            )
            pygame.draw.rect(
                self.screen,
                COLORS["teal"],
                pygame.Rect(645, 317, int(385 * progress), 14),
                border_radius=7,
            )
            self._draw_text(
                f"Training progress  {self.current_episode}/{self.total_episodes}",
                (645, 338),
                COLORS["text"],
                self.small_font,
            )

        self._draw_text("DIFFICULTY", (645, 375), COLORS["teal"], self.small_font)
        self.buttons = []
        difficulty_y = 399
        for index, difficulty in enumerate(MAPS):
            self._draw_button(
                pygame.Rect(645 + index * 127, difficulty_y, 117, 40),
                difficulty,
                f"difficulty:{difficulty}",
                active=self.difficulty == difficulty,
            )

        mode_y = 459
        self._draw_button(
            pygame.Rect(645, mode_y, 185, 46),
            "Human Mode",
            "human",
            active=self.mode == "human",
        )
        self._draw_button(
            pygame.Rect(843, mode_y, 187, 46),
            "Train AI",
            "train",
            active=self.mode == "training",
        )
        self._draw_button(
            pygame.Rect(645, mode_y + 58, 185, 46),
            "AI Play",
            "ai",
            active=self.mode == "ai",
        )
        self._draw_button(
            pygame.Rect(843, mode_y + 58, 187, 46),
            "Reset",
            "reset",
        )
        self._draw_text("HOW TO PLAY", (645, 581), COLORS["teal"], self.small_font)
        self._draw_text("Arrow keys / WASD move • Collect every item", (645, 606), COLORS["muted"], self.small_font)
        self._draw_text("then reach the green exit • R resets the episode", (645, 628), COLORS["muted"], self.small_font)
        self._draw_text("Chests +25  |  Coins +8  |  Trap -8  |  Step -0.15", (645, 658), COLORS["gold"], self.small_font)
        message = self.message
        if len(message) > 61:
            message = message[:58] + "..."
        self._draw_text(message, (645, 691), COLORS["text"], self.tiny_font)

    def _draw(self) -> None:
        self.animation_tick += 1
        self.screen.fill(COLORS["background"])
        self._draw_text("AI TREASURE HUNTER", (32, 31), COLORS["text"], self.title_font)
        self._draw_text(
            "Q-LEARNING ADVENTURE",
            (34, 72),
            COLORS["teal"],
            self.small_font,
        )
        self._draw_board()
        self._draw_panel()

    def _on_action(self, action: str) -> None:
        if action.startswith("difficulty:"):
            self._set_difficulty(action.split(":", 1)[1])
        elif action == "human":
            self.mode = "human"
            self.message = "Human mode: use arrow keys or WASD to move."
        elif action == "train":
            self._train()
        elif action == "ai":
            model_path = self._model_path()
            if not model_path.is_file():
                self.message = "Train this difficulty first to create its Q-table."
                return
            self.agent.load(model_path)
            self.environment.reset()
            self.mode = "ai"
            self.message = "AI is navigating using its learned Q-table."
        elif action == "reset":
            self._reset_game()

    def _human_move(self, action: int) -> None:
        _, _, done, info = self.environment.step(action)
        event = str(info["event"])
        if event in ("coin", "treasure"):
            self._play_sound(self.collect_sound)
            self.message = "Treasure collected!" if event == "treasure" else "Coin collected!"
        elif event == "trap":
            self.message = "Trap! The agent lost reward."
        elif event == "blocked":
            self.message = "A wall blocks the way."
        elif event == "exit_locked":
            self.message = "Collect every treasure and coin before exiting."
        elif event == "victory":
            self._play_sound(self.win_sound)
            self.message = "Victory! Every treasure collected and the exit reached."
        elif done:
            self.message = "Episode ended. Press R to reset and try again."

    def _ai_move(self) -> None:
        state = self.environment.encode_state()
        action = self.agent.choose_action(state, explore=False)
        _, _, done, info = self.environment.step(action)
        event = str(info["event"])
        if event in ("coin", "treasure"):
            self._play_sound(self.collect_sound)
        if event == "victory":
            self._play_sound(self.win_sound)
            self.message = "AI victory! It collected every item and reached the exit."
        elif done:
            self.message = (
                "AI episode ended. It did not find the full route this time; "
                "train longer or reset."
            )

    def run(self) -> None:
        key_actions = {
            pygame.K_UP: 0,
            pygame.K_w: 0,
            pygame.K_DOWN: 1,
            pygame.K_s: 1,
            pygame.K_LEFT: 2,
            pygame.K_a: 2,
            pygame.K_RIGHT: 3,
            pygame.K_d: 3,
        }
        while self.running:
            current_time = pygame.time.get_ticks()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for rect, action, _ in self.buttons:
                        if rect.collidepoint(event.pos):
                            self._on_action(action)
                            break
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self._reset_game()
                    elif self.mode == "human" and not self.environment.done:
                        action = key_actions.get(event.key)
                        if action is not None:
                            self._human_move(action)

            if (
                self.mode == "ai"
                and not self.environment.done
                and current_time - self.last_ai_step >= 260
            ):
                self._ai_move()
                self.last_ai_step = current_time
            self._draw()
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()


def run_game() -> None:
    TreasureGame().run()
