# AI Treasure Hunter Using Reinforcement Learning

An interactive 2D treasure-hunting game and college-level machine-learning
demonstration. A robot learns to collect every chest and coin, avoid traps and
walls, and reach the exit using a tabular Q-Learning algorithm implemented from
scratch.

## Features

- Three hand-built maps: Easy, Medium, and Hard.
- Human play with arrow keys or WASD.
- AI training with live episode progress and epsilon-greedy exploration.
- AI play using a saved, greedy Q-table policy.
- Collectible-aware state representation: the same grid square has a different
  state depending on which items have already been collected.
- Treasure chests, coins, walls/rocks, traps, a start tile, and a locked exit.
- Keyboard-friendly reset, score/reward display, animated robot, and synthesized
  sound effects when audio is available.
- Training and evaluation CSV files, multiple learning charts, and a PDF chart
  report.
- Separate Python modules, reproducible random seeds, and unit tests.

## Project structure

```text
AI_Treasure_Hunter/
├── main.py                 # Launches the Pygame application
├── game.py                 # Rendering, controls, modes, and game loop
├── environment.py          # Grid maps, state, transitions, and rewards
├── q_learning.py           # Q-table, epsilon-greedy policy, save/load
├── train.py                # Training loop and training CLI
├── evaluate.py             # Greedy evaluation and baseline comparison
├── visualization.py        # Training charts and PDF chart report
├── requirements.txt
├── README.md               # Project report, setup, and viva guide
├── assets/                 # Runtime-drawn assets; no downloads required
├── models/                 # Saved Q-tables (.npz)
├── results/                # CSV, PNG, and PDF output
└── tests/                  # Unit tests for environment and Q-learning
```

## Installation and launch (Windows / VS Code)

Open the `AI_Treasure_Hunter` folder in VS Code. In its integrated PowerShell
terminal run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell prevents environment activation, either allow it for the current
terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and
activate again, or call the environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The game creates the window when launched with `python main.py`. Use the GUI to
choose difficulty, start Human Mode, train the AI, or start AI Play. Train each
difficulty separately; each gets its own Q-table.

## Train and evaluate from the terminal

Train without opening the game window (default is 1,200 episodes):

```powershell
python train.py --difficulty Easy --episodes 1200
```

Other accepted difficulties are `Medium` and `Hard`. Then run a fresh evaluation:

```powershell
python evaluate.py --difficulty Easy --episodes 100
```

Training saves the model to `models/q_table_easy.npz`, the episode history and
evaluation tables to `results/`, and chart PNGs plus a PDF learning report. The
game's Train AI button uses the same training implementation and saves the same
model/output files. If you have no audio device, the game prints an audio notice
and continues without sound.

## Game rules and reward design

| Event | Reward |
|---|---:|
| Every valid step | -0.15 |
| Move toward the nearest remaining objective | +0.12 per Manhattan-distance step |
| Hit a wall or leave the map | -2.0 in addition to the step cost |
| Collect a coin | +8 |
| Collect a treasure chest | +25 |
| Enter a trap | -8 |
| Attempt the exit before collecting all items | -3 |
| Collect all items and reach the exit | +60 |

The environment uses a maximum-step limit to ensure every episode terminates.
Moving into a wall leaves the player in place. The exit only ends an episode
successfully after **all** collectibles have been collected.

## Reinforcement-learning methodology

### State and actions

An observation is encoded from the robot's grid position and a bit mask of the
collected treasures/coins. Thus, collecting an item changes the state even when
the robot later returns to its old position. The four discrete actions are
**Up**, **Down**, **Left**, and **Right**. The map and difficulty are fixed for a
training run, making this a finite Markov Decision Process.

### Q-Learning

For state `s`, action `a`, reward `r`, next state `s'`, learning rate `α`, and
discount factor `γ`, the tabular update is:

```text
Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') − Q(s, a)]
```

For terminal transitions, the future-value term is zero. At each step the agent
uses an epsilon-greedy policy: with probability `ε` it chooses a random action
(exploration), otherwise it selects an action with the largest current Q-value
(exploitation). Epsilon decays after each episode but is bounded below by a
small minimum. Training updates the table using only rewards from the game; no
pre-trained model or hardcoded route is used.

Default parameters are `α=0.18`, `γ=0.96`, initial `ε=1.0`, minimum `ε=0.04`,
and decay `0.995` per episode. The random seed defaults to 42 for repeatability.

### System architecture

```text
Pygame UI (game.py)
     │ observes state / sends action
     ▼
TreasureEnvironment (environment.py) ── reward, next state, terminal flag
     ▲                                      │
     └──────────── QLearningAgent (q_learning.py) ── Q-table
                             │
                 train.py / evaluate.py
                             │
             NumPy + Pandas + Matplotlib
               CSVs, PNG graphs, PDF
```

## Evaluation and result files

Evaluation runs greedy episodes using the saved policy and compares them with a
uniform-random, untrained baseline on the same map. It records average reward,
success rate, average steps, and average treasure/coin counts. Since random
episodes can have high variance, the comparison includes per-episode CSVs and
should be interpreted over many evaluation episodes.

The visualization module intentionally uses different graph types for different
questions:

- Reward-per-episode line and rolling-average curve.
- Smoothed success / treasure collection progress.
- Episode step-count histogram.
- Epsilon exploration schedule.
- Trained-vs-random empirical cumulative distributions for reward and steps.

Results generated under `results/` include:

- `training_history_<difficulty>.csv` — reward, steps, success, items, epsilon.
- `evaluation_comparison.csv` and per-policy evaluation CSVs.
- `rewards_per_episode_<difficulty>.png`
- `learning_progress_<difficulty>.png`
- `steps_per_episode_<difficulty>.png`
- `exploration_schedule_<difficulty>.png`
- `q_learning_performance_<difficulty>.png`
- `evaluation_comparison_<difficulty>.png` — trained-vs-random dumbbell comparison
- `learning_report_<difficulty>.pdf`

Q-tables use NumPy's compressed `.npz` format with JSON metadata. Loading checks
difficulty and table shape; no Python object deserialization is used.

## Tests

Run the unit tests from this folder:

```powershell
python -m unittest discover -s tests -v
```

The tests cover reward/transition behavior, state encoding, terminal Q updates,
epsilon decay, greedy action selection, and safe Q-table persistence.

## College project documentation

### Abstract

This project develops a 2D treasure-hunting game in which an autonomous robot
learns to collect rewards and reach a destination while navigating obstacles
and traps. The grid world is modeled as a Markov Decision Process. A tabular
Q-Learning agent learns action values from trial-and-error interactions, using
epsilon-greedy exploration. The system includes human, training, and AI-play
modes, three difficulty maps, saved models, evaluation against a random policy,
and visual learning diagnostics. The implementation uses Python, Pygame, NumPy,
Pandas, and Matplotlib.

### Introduction

Reinforcement Learning (RL) studies how an agent can learn behavior by
interacting with an environment and receiving rewards. Unlike supervised
learning, it does not require a labeled correct action for every state. Treasure
Hunter makes these ideas tangible: actions move the robot, the map returns
rewards or penalties, and repeated episodes improve the policy.

### Problem statement

Design an agent that, from an initially unknown action-value table, learns to
collect all map items, avoid costly hazards, and reach the exit within a finite
number of steps. The project must also provide an interactive game and
measurable evaluation of learning progress.

### Objectives

1. Implement a Markov grid environment with multiple difficulty layouts.
2. Implement Q-Learning and epsilon-greedy exploration manually.
3. Offer human, AI-training, and AI-play modes.
4. Persist and reload a learned Q-table for each difficulty.
5. Evaluate trained and random policies across reward, success, steps, and
   collected items.
6. Visualize training and explain design choices in a reproducible project.

### Existing system

In a basic manual maze game, a person chooses every movement. A fixed-path
automation script can follow a prepared route but does not learn from rewards
or adapt its route as map conditions change. Neither approach quantifies policy
improvement across training episodes.

### Proposed system

The proposed system provides a human-playable Pygame grid world and a
Q-Learning agent that learns through episodic interaction. The state includes
both location and item-collection history, allowing the agent to distinguish
states that otherwise share a position. Models are stored per difficulty and
evaluated using fresh episodes, with plots and tables automatically generated.

### Reinforcement-learning methodology and implementation

The agent starts each episode at the map's start tile. It selects a cardinal
movement, receives the environment's reward, observes the next position and
collection mask, and updates one Q-table entry. Episodes end at the exit after
all items are collected or when the step cap is reached. The reward balances
task completion (large positive reward), collecting items (positive rewards),
hazards/blocked actions (negative rewards), and path efficiency (small step
cost plus distance-based progress shaping). The game uses a fixed map during
each training run; selecting a different difficulty loads a different table.

### Results and graphs

Run `python train.py --difficulty Easy --episodes 1200` to produce the actual
results for your machine and chosen settings. The learning report contains
reward, success/item progress, step distribution, epsilon decay, and trained vs
random evaluation curves. The CSV files contain the underlying episode-level
metrics so results can be discussed quantitatively. Do not copy fabricated
scores into a submission: use the outputs from your run and state its episode
count and difficulty.

### Advantages

- Clear, interactive demonstration of state, action, reward, and policy.
- Q-Learning is small, transparent, and implemented without a pretrained model.
- Item-aware state avoids treating already-collected treasure as still available.
- Reproducible runs, persistent models, multiple maps, and measurable baselines.
- Charts communicate both average learning trends and episode variability.

### Limitations

- Tabular Q-Learning scales poorly as maps, objects, and state combinations grow.
- The game uses discrete, fully observable states and deterministic movement.
- A fixed exploration schedule and reward values may not be optimal.
- A random baseline can vary substantially; evaluation needs enough episodes.
- The maps and reward shaping are designed for an educational demonstration,
  not a benchmark of general-purpose intelligence.

### Future enhancements

- Add procedurally generated maps and verify every objective is reachable.
- Compare SARSA, Monte Carlo control, or Deep Q-Networks on larger states.
- Add keyboard/gamepad settings, sprite sheets, background music, and map editor.
- Tune reward and learning parameters using repeated seeds and confidence intervals.
- Add obstacles that move, partial observations, and stochastic transitions.
- Export a replay of the best episode and plot Q-value heatmaps by item mask.

### Conclusion

AI Treasure Hunter provides a complete, runnable introduction to tabular
reinforcement learning. It connects a visual grid environment to a manually
implemented Q-Learning agent and makes the learning process inspectable through
gameplay, saved tables, evaluation metrics, and visualizations. The separation
between environment, agent, training, evaluation, and interface makes the
project suitable for demonstration and further experimentation.

### Viva questions and answers

1. **What is Reinforcement Learning?** Learning actions by interacting with an
   environment and using rewards to improve future decisions.
2. **What is a state in this game?** The robot's grid position plus a bit mask
   indicating which treasures and coins have been collected.
3. **Why include a collected-item mask?** The same position has different future
   value depending on whether an item there has already been collected.
4. **What is the Q-table?** A table estimating long-term return for each
   state-action pair.
5. **What does epsilon control?** The probability of taking a random exploratory
   action instead of the current best-known action.
6. **What does the discount factor do?** It controls how much future rewards
   contribute relative to immediate rewards.
7. **Why is the terminal bootstrap value zero?** A terminal state has no future
   action value within that episode.
8. **How is success measured?** The agent collects all items and reaches the exit
   before the step limit.
9. **How is learning evaluated?** With held-out greedy episodes measuring reward,
   success, steps, and items, compared with a random-action baseline.
10. **Why can training reward fluctuate?** Exploration, map hazards, and the
    changing behavior induced by Q updates make individual episodes variable.
11. **What is a limitation of tabular Q-Learning?** Memory and learning needs
    grow rapidly with the number of possible states.
12. **Does a high reward on one run prove the agent is reliable?** No. Repeat
    training/evaluation with multiple seeds and report variability.

## Safety and scope note

This is a local educational game. It does not use network services, external
datasets, pretrained models, or remotely downloaded assets.
