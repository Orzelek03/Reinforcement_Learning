"""
Automated RL Training & Evaluation Bot for the Aim Trainer DDA Engine.

Generates thesis-ready ("praca inżynierska") datasets, LaTeX/Markdown tables,
vector SVG charts (plus optional 300 DPI PNG charts if matplotlib is installed),
and saves trained PyTorch DQN weights.

Usage:
    # Fast local training directly against DQNAgent from backend/main.py (recommended):
    python train_bot.py

    # Custom hyperparameters / ablation study:
    python train_bot.py --episodes 300 --steps-per-episode 30 --accuracy-mode window

    # End-to-end training via live FastAPI HTTP endpoint (start uvicorn main:app first):
    python train_bot.py --mode api --url http://localhost:8000/api/rl-step --episodes 150
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure backend directory is importable regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from main import (  # noqa: E402
    ACTION_SPACE,
    DQNAgent,
    build_state_vector,
    compute_flow_reward,
)

# Game environment constraints (matching frontend/src/components/AimTrainer.tsx)
INIT_TARGET_SIZE = 50
INIT_TARGET_LIFESPAN = 1200
MIN_TARGET_SIZE, MAX_TARGET_SIZE = 20, 120
MIN_TARGET_LIFESPAN, MAX_TARGET_LIFESPAN = 400, 2000
BATCH_SHOTS = 5
TARGET_ACCURACY = 0.75
FLOW_LOW, FLOW_HIGH = 0.65, 0.85


@dataclass
class PlayerProfile:
    """Synthetic player profile modeled with a Fitts-like logistic hit curve."""

    key: str
    label_pl: str
    base_skill: float
    skill_end: Optional[float] = None  # If set, skill interpolates across the session

    def skill_at(self, step: int, total_steps: int) -> float:
        if self.skill_end is None or total_steps <= 1:
            return self.base_skill
        progress = min(max(step / (total_steps - 1), 0.0), 1.0)
        return self.base_skill + (self.skill_end - self.base_skill) * progress


PLAYER_PROFILES: Dict[str, PlayerProfile] = {
    "beginner": PlayerProfile("beginner", "Początkujący", base_skill=0.15),
    "intermediate": PlayerProfile("intermediate", "Średniozaawansowany", base_skill=0.45),
    "expert": PlayerProfile("expert", "Zaawansowany (Pro)", base_skill=0.80),
    "dynamic": PlayerProfile(
        "dynamic", "Dynamiczny (Rozgrzewka)", base_skill=0.20, skill_end=0.78
    ),
}


def compute_hit_probability(skill: float, target_size: float, target_lifespan: float) -> float:
    """
    Psychomotor hit probability model inspired by Fitts's Law.
    Larger targets (20..120px) and longer lifespans (400..2000ms) increase hit chance.
    """
    norm_size = (target_size - MIN_TARGET_SIZE) / (MAX_TARGET_SIZE - MIN_TARGET_SIZE)
    norm_time = (target_lifespan - MIN_TARGET_LIFESPAN) / (
        MAX_TARGET_LIFESPAN - MIN_TARGET_LIFESPAN
    )
    easiness = 0.5 * norm_size + 0.5 * norm_time
    logit = 6.0 * (easiness + skill - 0.85)
    return 1.0 / (1.0 + math.exp(-logit))


def apply_difficulty_action(
    size: int, lifespan: int, mod_size: float, mod_time: float
) -> Tuple[int, int]:
    """Mirrors AimTrainer.tsx clamping logic exactly."""
    new_size = max(MIN_TARGET_SIZE, min(MAX_TARGET_SIZE, int(round(size * mod_size))))
    new_lifespan = max(
        MIN_TARGET_LIFESPAN, min(MAX_TARGET_LIFESPAN, int(round(lifespan * mod_time)))
    )
    return new_size, new_lifespan


def modifier_to_action_idx(mod_size: float, mod_time: float) -> int:
    for idx, (m1, m2) in ACTION_SPACE.items():
        if abs(m1 - mod_size) < 1e-6 and abs(m2 - mod_time) < 1e-6:
            return idx
    return 2


class AimTrainerSimulator:
    """Simulates a single Aim Trainer game session for a given player profile."""

    def __init__(
        self,
        profile: PlayerProfile,
        total_steps: int,
        accuracy_mode: str = "window",
        window_shots: int = 15,
        rng: Optional[random.Random] = None,
    ):
        self.profile = profile
        self.total_steps = total_steps
        self.accuracy_mode = accuracy_mode
        self.window_shots = window_shots
        self.rng = rng or random.Random()
        self.reset()

    def reset(self) -> None:
        self.target_size = INIT_TARGET_SIZE
        self.target_lifespan = INIT_TARGET_LIFESPAN
        self.total_hits = 0
        self.total_shots = 0
        self.step_idx = 0
        self.recent_shots: deque[int] = deque(maxlen=self.window_shots)
        self.ema_accuracy: Optional[float] = None

    def play_batch(self) -> Tuple[float, float, float]:
        """
        Simulate BATCH_SHOTS (5) target appearances.
        Returns: (reported_accuracy, batch_accuracy, true_hit_prob)
        """
        skill = self.profile.skill_at(self.step_idx, self.total_steps)
        hit_prob = compute_hit_probability(skill, self.target_size, self.target_lifespan)

        batch_hits = 0
        for _ in range(BATCH_SHOTS):
            hit = 1 if self.rng.random() < hit_prob else 0
            batch_hits += hit
            self.total_hits += hit
            self.total_shots += 1
            self.recent_shots.append(hit)

        batch_acc = batch_hits / BATCH_SHOTS
        if self.ema_accuracy is None:
            self.ema_accuracy = batch_acc
        else:
            self.ema_accuracy = 0.35 * batch_acc + 0.65 * self.ema_accuracy

        if self.accuracy_mode == "cumulative":
            reported_acc = self.total_hits / self.total_shots
        elif self.accuracy_mode == "ema":
            reported_acc = self.ema_accuracy
        else:  # "window"
            reported_acc = sum(self.recent_shots) / len(self.recent_shots)

        self.step_idx += 1
        return reported_acc, batch_acc, hit_prob

    def apply_action(self, mod_size: float, mod_time: float) -> None:
        self.target_size, self.target_lifespan = apply_difficulty_action(
            self.target_size, self.target_lifespan, mod_size, mod_time
        )


def run_training_local(
    episodes: int,
    steps_per_episode: int,
    accuracy_mode: str,
    window_shots: int,
    seed: int,
) -> Tuple[DQNAgent, List[dict]]:
    """Train DQNAgent from backend/main.py locally with full metric logging."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    agent = DQNAgent()
    agent.train_mode = True
    rng = random.Random(seed)
    train_profiles = ["beginner", "intermediate", "expert", "dynamic"]
    history: List[dict] = []

    for ep in range(1, episodes + 1):
        # Cycle through all profiles evenly
        profile_key = train_profiles[(ep - 1) % len(train_profiles)]
        profile = PLAYER_PROFILES[profile_key]
        env = AimTrainerSimulator(
            profile=profile,
            total_steps=steps_per_episode,
            accuracy_mode=accuracy_mode,
            window_shots=window_shots,
            rng=rng,
        )

        prev_state = None
        prev_action = None
        ep_rewards: List[float] = []
        ep_accs: List[float] = []
        ep_true_probs: List[float] = []
        ep_losses: List[float] = []

        for step_idx in range(steps_per_episode):
            reported_acc, batch_acc, true_prob = env.play_batch()
            current_state = build_state_vector(
                accuracy=reported_acc,
                step_count=env.total_shots,
                target_size=env.target_size,
                target_lifespan=env.target_lifespan,
            )
            reward = compute_flow_reward(reported_acc)
            is_last_step = step_idx == (steps_per_episode - 1)

            if prev_state is not None and prev_action is not None:
                agent.remember(prev_state, prev_action, reward, current_state, done=is_last_step)
                loss = agent.train_step(batch_size=32)
                if loss is not None:
                    ep_losses.append(loss)

            action_idx = agent.get_action(current_state, eval_mode=False)
            prev_state = current_state
            prev_action = action_idx

            mod_size, mod_time = ACTION_SPACE[action_idx]
            env.apply_action(mod_size, mod_time)

            ep_rewards.append(reward)
            ep_accs.append(batch_acc)
            ep_true_probs.append(true_prob)

        tail_n = max(5, steps_per_episode // 3)
        final_acc = float(np.mean(ep_accs[-tail_n:]))
        final_true_prob = float(np.mean(ep_true_probs[-tail_n:]))
        flow_ratio = float(
            np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in ep_true_probs[-tail_n:]])
        )

        history.append(
            {
                "episode": ep,
                "profile": profile_key,
                "mean_reward": float(np.mean(ep_rewards)),
                "mean_batch_accuracy": float(np.mean(ep_accs)),
                "final_window_accuracy": final_acc,
                "final_true_hit_prob": final_true_prob,
                "mae_from_target": float(np.mean([abs(p - TARGET_ACCURACY) for p in ep_true_probs[-tail_n:]])),
                "flow_zone_pct": flow_ratio * 100.0,
                "final_target_size": env.target_size,
                "final_target_lifespan": env.target_lifespan,
                "mean_loss": float(np.mean(ep_losses)) if ep_losses else float("nan"),
                "epsilon": float(agent.epsilon),
            }
        )

        if ep % max(1, episodes // 10) == 0 or ep == 1 or ep == episodes:
            print(
                f"[Ep {ep:4d}/{episodes}] profile={profile_key:12s} | "
                f"reward={history[-1]['mean_reward']:+.3f} | "
                f"final_p={final_true_prob:.3f} | "
                f"size={env.target_size:3d}px | time={env.target_lifespan:4d}ms | "
                f"eps={agent.epsilon:.3f}"
            )

    return agent, history


def run_training_api(
    api_url: str,
    episodes: int,
    steps_per_episode: int,
    accuracy_mode: str,
    window_shots: int,
    seed: int,
) -> List[dict]:
    """Train the live FastAPI server over HTTP POST requests."""
    import requests

    rng = random.Random(seed)
    session = requests.Session()
    train_profiles = ["beginner", "intermediate", "expert", "dynamic"]
    history: List[dict] = []

    for ep in range(1, episodes + 1):
        profile_key = train_profiles[(ep - 1) % len(train_profiles)]
        profile = PLAYER_PROFILES[profile_key]
        env = AimTrainerSimulator(
            profile=profile,
            total_steps=steps_per_episode,
            accuracy_mode=accuracy_mode,
            window_shots=window_shots,
            rng=rng,
        )
        sid = f"bot-train-ep-{ep}-{int(time.time() * 1000)}"

        ep_rewards: List[float] = []
        ep_accs: List[float] = []
        ep_true_probs: List[float] = []

        for _ in range(steps_per_episode):
            reported_acc, batch_acc, true_prob = env.play_batch()
            payload = {
                "session_id": sid,
                "game_id": "aim_trainer",
                "state": {
                    "accuracy": float(reported_acc),
                    "step_count": int(env.total_shots),
                    "target_size": float(env.target_size),
                    "target_lifespan": float(env.target_lifespan),
                },
                "reward": float(compute_flow_reward(reported_acc)),
            }
            resp = session.post(api_url, json=payload, timeout=10)
            resp.raise_for_status()
            action = resp.json()["action"]
            env.apply_action(action["difficulty_modifier_1"], action["difficulty_modifier_2"])

            ep_rewards.append(compute_flow_reward(reported_acc))
            ep_accs.append(batch_acc)
            ep_true_probs.append(true_prob)

        tail_n = max(5, steps_per_episode // 3)
        final_acc = float(np.mean(ep_accs[-tail_n:]))
        final_true_prob = float(np.mean(ep_true_probs[-tail_n:]))
        flow_ratio = float(
            np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in ep_true_probs[-tail_n:]])
        )
        history.append(
            {
                "episode": ep,
                "profile": profile_key,
                "mean_reward": float(np.mean(ep_rewards)),
                "mean_batch_accuracy": float(np.mean(ep_accs)),
                "final_window_accuracy": final_acc,
                "final_true_hit_prob": final_true_prob,
                "mae_from_target": float(np.mean([abs(p - TARGET_ACCURACY) for p in ep_true_probs[-tail_n:]])),
                "flow_zone_pct": flow_ratio * 100.0,
                "final_target_size": env.target_size,
                "final_target_lifespan": env.target_lifespan,
                "mean_loss": float("nan"),
                "epsilon": float("nan"),
            }
        )
        if ep % max(1, episodes // 10) == 0 or ep == 1 or ep == episodes:
            print(
                f"[API Ep {ep:4d}/{episodes}] profile={profile_key:12s} | "
                f"reward={history[-1]['mean_reward']:+.3f} | "
                f"final_p={final_true_prob:.3f} | "
                f"size={env.target_size:3d}px | time={env.target_lifespan:4d}ms"
            )

    return history


def evaluate_policies(
    agent: Optional[DQNAgent],
    steps_per_episode: int,
    eval_runs_per_profile: int,
    accuracy_mode: str,
    window_shots: int,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    """
    Evaluates Static (no DDA), Random Agent, and Trained DQN (greedy, eps=0)
    across all player profiles over multiple random seeds.
    """
    policies = ["static", "random"]
    if agent is not None:
        policies.append("dqn")

    summary_rows: List[dict] = []
    trajectory_rows: List[dict] = []

    saved_eps = agent.epsilon if agent is not None else 0.0
    if agent is not None:
        agent.epsilon = 0.0  # Pure exploitation during evaluation

    for policy in policies:
        for profile_key, profile in PLAYER_PROFILES.items():
            run_accs: List[float] = []
            run_true_probs: List[float] = []
            run_maes: List[float] = []
            run_flow_pcts: List[float] = []
            run_rewards: List[float] = []
            run_final_sizes: List[int] = []
            run_final_times: List[int] = []

            for run_idx in range(eval_runs_per_profile):
                rng = random.Random(seed * 1000 + run_idx * 17 + hash(profile_key) % 97)
                env = AimTrainerSimulator(
                    profile=profile,
                    total_steps=steps_per_episode,
                    accuracy_mode=accuracy_mode,
                    window_shots=window_shots,
                    rng=rng,
                )

                step_accs: List[float] = []
                step_probs: List[float] = []
                step_rewards: List[float] = []

                for step_num in range(1, steps_per_episode + 1):
                    size_before = env.target_size
                    time_before = env.target_lifespan
                    reported_acc, batch_acc, true_prob = env.play_batch()
                    reward = compute_flow_reward(reported_acc)

                    if policy == "static":
                        action_idx = 2  # (1.0, 1.0)
                    elif policy == "random":
                        action_idx = rng.randrange(len(ACTION_SPACE))
                    else:
                        state_vec = build_state_vector(
                            accuracy=reported_acc,
                            step_count=env.total_shots,
                            target_size=env.target_size,
                            target_lifespan=env.target_lifespan,
                        )
                        action_idx = agent.get_action(state_vec, eval_mode=True)

                    mod_size, mod_time = ACTION_SPACE[action_idx]
                    env.apply_action(mod_size, mod_time)

                    step_accs.append(batch_acc)
                    step_probs.append(true_prob)
                    step_rewards.append(reward)

                    # Save representative trajectory (run 0) for plotting
                    if run_idx == 0:
                        trajectory_rows.append(
                            {
                                "policy": policy,
                                "profile": profile_key,
                                "step": step_num,
                                "total_shots": env.total_shots,
                                "reported_accuracy": reported_acc,
                                "batch_accuracy": batch_acc,
                                "true_hit_prob": true_prob,
                                "target_size": size_before,
                                "target_lifespan": time_before,
                                "action_idx": action_idx,
                                "reward": reward,
                            }
                        )

                # Evaluate post-adaptation phase (second half of session)
                eval_slice = slice(steps_per_episode // 2, None)
                tail_probs = step_probs[eval_slice]
                tail_accs = step_accs[eval_slice]

                run_accs.append(float(np.mean(tail_accs)))
                run_true_probs.append(float(np.mean(tail_probs)))
                run_maes.append(float(np.mean([abs(p - TARGET_ACCURACY) for p in tail_probs])))
                run_flow_pcts.append(
                    float(np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in tail_probs])) * 100.0
                )
                run_rewards.append(float(np.mean(step_rewards[eval_slice])))
                run_final_sizes.append(env.target_size)
                run_final_times.append(env.target_lifespan)

            summary_rows.append(
                {
                    "policy": policy,
                    "profile": profile_key,
                    "profile_pl": profile.label_pl,
                    "mean_accuracy": float(np.mean(run_accs)),
                    "std_accuracy": float(np.std(run_accs)),
                    "mean_true_hit_prob": float(np.mean(run_true_probs)),
                    "std_true_hit_prob": float(np.std(run_true_probs)),
                    "mae_from_target": float(np.mean(run_maes)),
                    "std_mae": float(np.std(run_maes)),
                    "flow_zone_pct": float(np.mean(run_flow_pcts)),
                    "std_flow_zone_pct": float(np.std(run_flow_pcts)),
                    "mean_reward": float(np.mean(run_rewards)),
                    "mean_final_size": float(np.mean(run_final_sizes)),
                    "mean_final_lifespan": float(np.mean(run_final_times)),
                }
            )

    if agent is not None:
        agent.epsilon = saved_eps

    return summary_rows, trajectory_rows


def probe_q_values(agent: DQNAgent) -> List[dict]:
    """Exports learned Q-values across the accuracy spectrum [0.0 .. 1.0] at mid difficulty."""
    rows: List[dict] = []
    for acc_pct in range(0, 105, 5):
        acc = acc_pct / 100.0
        state_vec = build_state_vector(
            accuracy=acc,
            step_count=30,
            target_size=INIT_TARGET_SIZE,
            target_lifespan=INIT_TARGET_LIFESPAN,
        )
        state_t = torch.FloatTensor(state_vec).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            q_vals = agent.model(state_t).cpu().numpy()[0]
        best_idx = int(np.argmax(q_vals))
        m1, m2 = ACTION_SPACE[best_idx]
        rows.append(
            {
                "accuracy": acc,
                "best_action_idx": best_idx,
                "modifier_size": m1,
                "modifier_time": m2,
                **{f"q_action_{i}": float(q_vals[i]) for i in range(len(ACTION_SPACE))},
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Pure-Python Vector SVG Chart Generators (zero external plotting dependencies)
# ---------------------------------------------------------------------------

def _moving_average(values: List[float], window: int = 15) -> List[float]:
    out: List[float] = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(sum(values[start : i + 1]) / (i - start + 1))
    return out


def generate_learning_curve_svg(history: List[dict], out_path: Path) -> None:
    w, h = 860, 420
    ml, mr, mt, mb = 70, 75, 55, 55
    pw, ph = w - ml - mr, h - mt - mb

    eps = [r["episode"] for r in history]
    rewards = [r["mean_reward"] for r in history]
    ma_rewards = _moving_average(rewards, window=max(5, len(rewards) // 15))
    epsilons = [r["epsilon"] for r in history]
    has_eps = all(not math.isnan(e) for e in epsilons)

    y_min = min(min(rewards), -0.5)
    y_max = max(max(rewards), 1.0)
    y_pad = (y_max - y_min) * 0.08
    y_min -= y_pad
    y_max += y_pad

    def sx(ep: float) -> float:
        return ml + ((ep - eps[0]) / max(1, eps[-1] - eps[0])) * pw

    def sy(val: float) -> float:
        return mt + ph - ((val - y_min) / max(1e-6, y_max - y_min)) * ph

    def sy_eps(val: float) -> float:
        return mt + ph - (val * ph)

    raw_pts = " ".join(f"{sx(e):.1f},{sy(r):.1f}" for e, r in zip(eps, rewards))
    ma_pts = " ".join(f"{sx(e):.1f},{sy(r):.1f}" for e, r in zip(eps, ma_rewards))
    eps_pts = (
        " ".join(f"{sx(e):.1f},{sy_eps(v):.1f}" for e, v in zip(eps, epsilons))
        if has_eps
        else ""
    )

    grid_lines = []
    for i in range(6):
        yv = y_min + i * (y_max - y_min) / 5
        yy = sy(yv)
        grid_lines.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.2f}</text>'
        )

    x_ticks = []
    for i in range(6):
        ev = int(round(eps[0] + i * (eps[-1] - eps[0]) / 5))
        xx = sx(ev)
        x_ticks.append(
            f'<line x1="{xx:.1f}" y1="{mt+ph}" x2="{xx:.1f}" y2="{mt+ph+5}" stroke="#64748b"/>'
            f'<text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#475569">{ev}</text>'
        )

    eps_axis = ""
    if has_eps:
        eps_axis_ticks = []
        for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
            yy = sy_eps(v)
            eps_axis_ticks.append(
                f'<text x="{w-mr+10}" y="{yy+4:.1f}" font-size="11" fill="#d97706">{v:.2f}</text>'
            )
        eps_axis = (
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6,4" points="{eps_pts}"/>'
            + "".join(eps_axis_ticks)
            + f'<text x="{w-18}" y="{mt+ph/2:.1f}" transform="rotate(90 {w-18},{mt+ph/2:.1f})" '
            f'text-anchor="middle" font-size="12" fill="#d97706">Eksploracja (ε)</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Krzywa uczenia agenta DQN (DDA Aim Trainer)</text>
  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
  {''.join(grid_lines)}
  {''.join(x_ticks)}
  <polyline fill="none" stroke="#93c5fd" stroke-width="1.2" opacity="0.7" points="{raw_pts}"/>
  <polyline fill="none" stroke="#1d4ed8" stroke-width="2.6" points="{ma_pts}"/>
  {eps_axis}
  <text x="{ml+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="12" fill="#334155">Epizod treningowy</text>
  <text x="20" y="{mt+ph/2:.1f}" transform="rotate(-90 20,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#1d4ed8">Średnia nagroda Flow</text>
  <g transform="translate({ml+14},{mt+12})">
    <rect x="0" y="0" width="290" height="58" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>
    <line x1="10" y1="16" x2="34" y2="16" stroke="#93c5fd" stroke-width="2"/>
    <text x="42" y="20" font-size="11" fill="#334155">Nagroda epizodu</text>
    <line x1="10" y1="33" x2="34" y2="33" stroke="#1d4ed8" stroke-width="2.6"/>
    <text x="42" y="37" font-size="11" fill="#334155">Średnia krocząca nagrody</text>
    <line x1="10" y1="50" x2="34" y2="50" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5,3"/>
    <text x="42" y="54" font-size="11" fill="#334155">Współczynnik eksploracji ε</text>
  </g>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def generate_adaptation_svg(trajectories: List[dict], out_path: Path) -> None:
    """Two-panel chart: (Top) True Hit Probability vs Flow Zone; (Bottom) Target Size adaptation."""
    dqn_rows = [r for r in trajectories if r["policy"] == "dqn"]
    if not dqn_rows:
        return

    w, h = 900, 560
    ml, mr, mt, gap, mb = 70, 185, 55, 45, 55
    pw = w - ml - mr
    ph = (h - mt - mb - gap) / 2

    colors = {
        "beginner": "#dc2626",
        "intermediate": "#2563eb",
        "expert": "#059669",
        "dynamic": "#7c3aed",
    }
    max_step = max(r["step"] for r in dqn_rows)

    def sx(step: float) -> float:
        return ml + ((step - 1) / max(1, max_step - 1)) * pw

    def sy_top(prob: float) -> float:
        return mt + ph - (prob * ph)

    top_y2 = mt + ph + gap

    def sy_bot(size: float) -> float:
        norm = (size - MIN_TARGET_SIZE) / (MAX_TARGET_SIZE - MIN_TARGET_SIZE)
        return top_y2 + ph - (norm * ph)

    # Flow zone band
    fy_top = sy_top(FLOW_HIGH)
    fy_bot = sy_top(FLOW_LOW)
    fy_target = sy_top(TARGET_ACCURACY)

    top_lines, bot_lines, legend_items = [], [], []
    for idx, (pkey, prof) in enumerate(PLAYER_PROFILES.items()):
        prows = sorted(
            [r for r in dqn_rows if r["profile"] == pkey], key=lambda x: x["step"]
        )
        if not prows:
            continue
        col = colors[pkey]
        pts_top = " ".join(f"{sx(r['step']):.1f},{sy_top(r['true_hit_prob']):.1f}" for r in prows)
        pts_bot = " ".join(f"{sx(r['step']):.1f},{sy_bot(r['target_size']):.1f}" for r in prows)
        top_lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{pts_top}"/>')
        bot_lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{pts_bot}"/>')
        ly = mt + 20 + idx * 24
        legend_items.append(
            f'<line x1="{w-mr+16}" y1="{ly}" x2="{w-mr+38}" y2="{ly}" stroke="{col}" stroke-width="3"/>'
            f'<text x="{w-mr+44}" y="{ly+4}" font-size="11" fill="#1e293b">{prof.label_pl}</text>'
        )

    top_grid = []
    for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = sy_top(v)
        top_grid.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
            f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{int(v*100)}%</text>'
        )

    bot_grid = []
    for sz in [20, 45, 70, 95, 120]:
        yy = sy_bot(sz)
        bot_grid.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
            f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{sz}px</text>'
        )

    x_ticks = []
    for step_t in [1, max_step // 4, max_step // 2, (3 * max_step) // 4, max_step]:
        xx = sx(step_t)
        x_ticks.append(
            f'<text x="{xx:.1f}" y="{top_y2+ph+20:.1f}" text-anchor="middle" font-size="11" fill="#475569">{step_t}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Adaptacja trudności przez wytrenowany model DQN (ε = 0)</text>

  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>
  <rect x="{ml}" y="{fy_top:.1f}" width="{pw}" height="{fy_bot-fy_top:.1f}" fill="#bbf7d0" opacity="0.45"/>
  {''.join(top_grid)}
  <line x1="{ml}" y1="{fy_target:.1f}" x2="{ml+pw}" y2="{fy_target:.1f}" stroke="#15803d" stroke-width="1.5" stroke-dasharray="6,4"/>
  {''.join(top_lines)}
  <text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Prawd. trafienia gracza</text>

  <rect x="{ml}" y="{top_y2:.1f}" width="{pw}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>
  {''.join(bot_grid)}
  {''.join(bot_lines)}
  {''.join(x_ticks)}
  <text x="18" y="{top_y2+ph/2:.1f}" transform="rotate(-90 18,{top_y2+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Rozmiar celu (px)</text>
  <text x="{ml+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="12" fill="#334155">Krok adaptacji RL (co 5 strzałów)</text>

  <g>
    <rect x="{w-mr+10}" y="{mt}" width="{mr-20}" height="150" rx="6" fill="#ffffff" stroke="#cbd5e1"/>
    {''.join(legend_items)}
    <rect x="{w-mr+16}" y="{mt+118}" width="22" height="10" fill="#bbf7d0" stroke="#15803d" stroke-width="0.8"/>
    <text x="{w-mr+44}" y="{mt+127}" font-size="11" fill="#15803d">Strefa Flow (65-85%)</text>
  </g>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def generate_baseline_comparison_svg(summary_rows: List[dict], out_path: Path) -> None:
    """Grouped bar chart comparing MAE from 75% target across policies and profiles."""
    w, h = 860, 420
    ml, mr, mt, mb = 70, 30, 60, 75
    pw, ph = w - ml - mr, h - mt - mb

    profiles = list(PLAYER_PROFILES.keys())
    policies = ["static", "random", "dqn"]
    policy_labels = {
        "static": "Statyczny (bez DDA)",
        "random": "Losowy agent",
        "dqn": "Wytrenowany DQN (RL)",
    }
    policy_colors = {"static": "#94a3b8", "random": "#f59e0b", "dqn": "#10b981"}

    lookup = {(r["policy"], r["profile"]): r for r in summary_rows}
    max_mae = max((r["mae_from_target"] for r in summary_rows), default=0.5)
    y_max = max(0.35, math.ceil(max_mae * 10) / 10 + 0.05)

    def sy(val: float) -> float:
        return mt + ph - (val / y_max) * ph

    group_w = pw / len(profiles)
    bar_w = min(46, (group_w - 30) / len(policies))

    bars = []
    for gi, pkey in enumerate(profiles):
        gx = ml + gi * group_w + (group_w - bar_w * len(policies) - 8 * (len(policies) - 1)) / 2
        for pi, pol in enumerate(policies):
            row = lookup.get((pol, pkey))
            if not row:
                continue
            val = row["mae_from_target"]
            bx = gx + pi * (bar_w + 8)
            by = sy(val)
            bh = (mt + ph) - by
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{policy_colors[pol]}"/>'
                f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" font-weight="bold" fill="#1e293b">{val*100:.1f}pp</text>'
            )
        cx = ml + (gi + 0.5) * group_w
        bars.append(
            f'<text x="{cx:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="11" fill="#334155">{PLAYER_PROFILES[pkey].label_pl}</text>'
        )

    grid = []
    for i in range(6):
        yv = i * y_max / 5
        yy = sy(yv)
        grid.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
            f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv*100:.0f}pp</text>'
        )

    legend = []
    for i, pol in enumerate(policies):
        lx = ml + 16 + i * 210
        legend.append(
            f'<rect x="{lx}" y="38" width="14" height="12" rx="2" fill="{policy_colors[pol]}"/>'
            f'<text x="{lx+20}" y="48" font-size="11" fill="#334155">{policy_labels[pol]}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Porównanie błędu MAE od docelowej celności 75% (niżej = lepiej)</text>
  {''.join(legend)}
  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
  {''.join(grid)}
  {''.join(bars)}
  <text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Średni błąd |celność - 75%| [pp]</text>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def write_thesis_report(
    out_path: Path,
    args: argparse.Namespace,
    history: List[dict],
    summary_rows: List[dict],
    q_rows: Optional[List[dict]],
) -> None:
    """Writes a Polish Markdown + LaTeX summary report ready for an engineering thesis."""
    first10 = history[: min(10, len(history))]
    last10 = history[-min(10, len(history)) :]

    r_start = float(np.mean([r["mean_reward"] for r in first10]))
    r_end = float(np.mean([r["mean_reward"] for r in last10]))
    mae_start = float(np.mean([r["mae_from_target"] for r in first10])) * 100
    mae_end = float(np.mean([r["mae_from_target"] for r in last10])) * 100

    policy_names = {
        "static": "Statyczny (bez DDA)",
        "random": "Losowy",
        "dqn": "DQN (RL)",
    }

    lines = [
        "# Raport z treningu i ewaluacji modelu RL (Aim Trainer DDA)",
        "",
        "## 1. Parametry eksperymentu",
        f"- Tryb uruchomienia: `{args.mode}`",
        f"- Tryb obliczania celności stanu: `{args.accuracy_mode}`"
        + (f" (okno {args.window_shots} strzałów)" if args.accuracy_mode == "window" else ""),
        f"- Liczba epizodów treningowych: **{args.episodes}** ({args.steps_per_episode} kroków RL / epizod, łącznie **{args.episodes * args.steps_per_episode * BATCH_SHOTS}** symulowanych strzałów)",
        f"- Liczba sesji ewaluacyjnych na profil (ε = 0): **{args.eval_runs}**",
        f"- Cel strefy Flow: **75%** celności (akceptowalny przedział: **65%–85%**)",
        f"- Ziarno losowości (`seed`): `{args.seed}`",
        "",
        "## 2. Postęp treningu",
        f"- Średnia nagroda Flow (pierwsze 10 epizodów → ostatnie 10 epizodów): **{r_start:+.3f} → {r_end:+.3f}**",
        f"- Średni błąd bezwzględny MAE od 75% (pierwsze 10 → ostatnie 10 epizodów): **{mae_start:.1f} pp → {mae_end:.1f} pp**",
        "",
        "## 3. Porównanie strategii (ewaluacja deterministyczna, druga połowa sesji)",
        "",
        "| Strategia | Profil gracza | Śr. prawd. trafienia | MAE od 75% [pp] | Czas w strefie Flow [%] | Końcowy rozmiar [px] | Końcowy czas [ms] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for r in summary_rows:
        lines.append(
            f"| {policy_names[r['policy']]} | {r['profile_pl']} | "
            f"{r['mean_true_hit_prob']*100:.1f}% ± {r['std_true_hit_prob']*100:.1f}% | "
            f"{r['mae_from_target']*100:.1f} ± {r['std_mae']*100:.1f} | "
            f"{r['flow_zone_pct']:.1f}% | "
            f"{r['mean_final_size']:.0f} | "
            f"{r['mean_final_lifespan']:.0f} |"
        )

    # Overall averages per policy
    lines.extend(["", "### Podsumowanie zbiorcze po wszystkich profilach", ""])
    lines.append("| Strategia | Średnie MAE od 75% [pp] | Średni % czasu w strefie Flow | Średnia nagroda Flow |")
    lines.append("|---|---:|---:|---:|")
    for pol in ["static", "random", "dqn"]:
        prows = [r for r in summary_rows if r["policy"] == pol]
        if not prows:
            continue
        avg_mae = float(np.mean([r["mae_from_target"] for r in prows])) * 100
        avg_flow = float(np.mean([r["flow_zone_pct"] for r in prows]))
        avg_rew = float(np.mean([r["mean_reward"] for r in prows]))
        lines.append(f"| **{policy_names[pol]}** | **{avg_mae:.1f} pp** | **{avg_flow:.1f}%** | **{avg_rew:+.3f}** |")

    # LaTeX table ready to copy-paste
    lines.extend(
        [
            "",
            "## 4. Tabela gotowa do wklejenia w LaTeX",
            "",
            "```latex",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Porównanie skuteczności adaptacji poziomu trudności (cel: 75\\% celności)}",
            "\\label{tab:dda_results}",
            "\\begin{tabular}{llcccc}",
            "\\hline",
            "Strategia & Profil gracza & Trafienia [\\%] & MAE [pp] & Strefa Flow [\\%] & Rozmiar [px] \\\\",
            "\\hline",
        ]
    )
    for r in summary_rows:
        lines.append(
            f"{policy_names[r['policy']]} & {r['profile_pl']} & "
            f"{r['mean_true_hit_prob']*100:.1f} $\\pm$ {r['std_true_hit_prob']*100:.1f} & "
            f"{r['mae_from_target']*100:.1f} & "
            f"{r['flow_zone_pct']:.1f} & "
            f"{r['mean_final_size']:.0f} \\\\"
        )
    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "```",
        ]
    )

    if q_rows:
        lines.extend(
            [
                "",
                "## 5. Wyuczona polityka Q(s, a) dla wybranych stanów (step_norm = 0.5)",
                "",
                "| Celność stanu | Wybrana akcja | Mnożnik (rozmiar, czas) | Q(0) | Q(1) | Q(2) | Q(3) | Q(4) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for qr in q_rows:
            if int(round(qr["accuracy"] * 100)) in {0, 20, 40, 60, 75, 85, 100}:
                lines.append(
                    f"| {qr['accuracy']*100:.0f}% | {qr['best_action_idx']} | "
                    f"({qr['modifier_size']:.2f}, {qr['modifier_time']:.2f}) | "
                    f"{qr['q_action_0']:.2f} | {qr['q_action_1']:.2f} | "
                    f"{qr['q_action_2']:.2f} | {qr['q_action_3']:.2f} | {qr['q_action_4']:.2f} |"
                )

    lines.extend(
        [
            "",
            "## 6. Wygenerowane pliki",
            "- `training_history.csv` – metryki wszystkich epizodów treningowych",
            "- `evaluation_summary.csv` – statystyki ewaluacji dla 3 strategii i 4 profili graczy",
            "- `evaluation_trajectories.csv` – trajektorie krok po kroku do własnych wykresów",
            "- `q_table_probe.csv` – wartości funkcji Q dla całego zakresu celności",
            "- `fig1_learning_curve.svg` – krzywa uczenia i zanik eksploracji ε",
            "- `fig2_dda_adaptation.svg` – adaptacja celności i rozmiaru celu w czasie",
            "- `fig3_baseline_comparison.svg` – porównanie MAE względem statycznej i losowej polityki",
            "- `dqn_model.pt` – zapisane wagi wytrenowanej sieci PyTorch (`state_dict`)",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_csv(rows: List[dict], out_path: Path) -> None:
    if not rows:
        return
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated RL training bot and thesis experiment runner for Aim Trainer DDA."
    )
    parser.add_argument(
        "--mode",
        choices=["local", "api"],
        default="local",
        help="local: fast training importing DQNAgent from main.py; api: live HTTP POST to FastAPI.",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000/api/rl-step",
        help="FastAPI endpoint URL (used in --mode api).",
    )
    parser.add_argument("--episodes", type=int, default=200, help="Number of training episodes.")
    parser.add_argument(
        "--steps-per-episode",
        type=int,
        default=30,
        help="RL steps per episode (each step = 5 shots).",
    )
    parser.add_argument(
        "--accuracy-mode",
        choices=["window", "ema", "cumulative"],
        default="window",
        help="How state accuracy is computed: sliding window (recommended), EMA, or cumulative (current frontend).",
    )
    parser.add_argument(
        "--window-shots",
        type=int,
        default=15,
        help="Sliding window size in shots when --accuracy-mode=window.",
    )
    parser.add_argument(
        "--eval-runs",
        type=int,
        default=20,
        help="Number of evaluation sessions per player profile.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output-dir",
        default=str(SCRIPT_DIR / "results"),
        help="Directory where CSVs, SVG charts, report, and model weights are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"=== Start treningu DDA RL Bot (mode={args.mode}, accuracy_mode={args.accuracy_mode}) ===")

    agent: Optional[DQNAgent] = None
    if args.mode == "local":
        agent, history = run_training_local(
            episodes=args.episodes,
            steps_per_episode=args.steps_per_episode,
            accuracy_mode=args.accuracy_mode,
            window_shots=args.window_shots,
            seed=args.seed,
        )
        model_path = agent.save(out_dir / "dqn_model.pt")
        print(f"Zapisano wagi modelu (4D + Target Network): {model_path}")
    else:
        history = run_training_api(
            api_url=args.url,
            episodes=args.episodes,
            steps_per_episode=args.steps_per_episode,
            accuracy_mode=args.accuracy_mode,
            window_shots=args.window_shots,
            seed=args.seed,
        )

    save_csv(history, out_dir / "training_history.csv")

    print("\n=== Uruchamianie ewaluacji porównawczej (Static vs Random vs DQN) ===")
    summary_rows, trajectory_rows = evaluate_policies(
        agent=agent,
        steps_per_episode=args.steps_per_episode,
        eval_runs_per_profile=args.eval_runs,
        
        accuracy_mode=args.accuracy_mode,
        window_shots=args.window_shots,
        seed=args.seed,
    )
    save_csv(summary_rows, out_dir / "evaluation_summary.csv")
    save_csv(trajectory_rows, out_dir / "evaluation_trajectories.csv")

    q_rows = None
    if agent is not None:
        q_rows = probe_q_values(agent)
        save_csv(q_rows, out_dir / "q_table_probe.csv")

    generate_learning_curve_svg(history, out_dir / "fig1_learning_curve.svg")
    generate_adaptation_svg(trajectory_rows, out_dir / "fig2_dda_adaptation.svg")
    generate_baseline_comparison_svg(summary_rows, out_dir / "fig3_baseline_comparison.svg")
    write_thesis_report(out_dir / "thesis_report.md", args, history, summary_rows, q_rows)

    elapsed = time.time() - t0
    print(f"\n=== Zakończono w {elapsed:.1f}s. Wyniki zapisano w: {out_dir} ===")


if __name__ == "__main__":
    main()
