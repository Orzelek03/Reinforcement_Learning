"""
Bot treningowy i ewaluacyjny dla silnika DDA RL (Aim Trainer).

Przykłady uruchomienia (z katalogu głównego lub backend/):
    python backend/experiments/train_bot.py --episodes 300
    python backend/experiments/train_bot.py --mode api --url http://localhost:8000/api/rl-step --episodes 150
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

# Dodanie katalogu backend/ do sys.path niezależnie od miejsca uruchomienia
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import (  # noqa: E402
    ACTION_SPACE,
    DQNAgent,
    build_state_vector,
    compute_flow_reward,
)
from experiments.simulator import (  # noqa: E402
    AimTrainerSimulator,
    FLOW_HIGH,
    FLOW_LOW,
    INIT_TARGET_LIFESPAN,
    INIT_TARGET_SIZE,
    PLAYER_PROFILES,
    TARGET_ACCURACY,
)
from experiments.report import (  # noqa: E402
    generate_adaptation_svg,
    generate_baseline_comparison_svg,
    generate_learning_curve_svg,
    save_csv,
    write_thesis_report,
)


def run_training_local(
    episodes: int,
    steps_per_episode: int,
    accuracy_mode: str,
    window_shots: int,
    seed: int,
) -> Tuple[DQNAgent, List[dict]]:
    """Szybki trening lokalny bezpośrednio na klasie DQNAgent z backend/main.py."""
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
        profile_key = train_profiles[(ep - 1) % len(train_profiles)]
        env = AimTrainerSimulator(
            profile=PLAYER_PROFILES[profile_key],
            total_steps=steps_per_episode,
            accuracy_mode=accuracy_mode,
            window_shots=window_shots,
            rng=rng,
        )

        prev_state, prev_action = None, None
        ep_rewards, ep_accs, ep_true_probs, ep_losses = [], [], [], []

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
            prev_state, prev_action = current_state, action_idx

            mod_size, mod_time = ACTION_SPACE[action_idx]
            env.apply_action(mod_size, mod_time)

            ep_rewards.append(reward)
            ep_accs.append(batch_acc)
            ep_true_probs.append(true_prob)

        tail_n = max(5, steps_per_episode // 3)
        history.append(
            {
                "episode": ep,
                "profile": profile_key,
                "mean_reward": float(np.mean(ep_rewards)),
                "mean_batch_accuracy": float(np.mean(ep_accs)),
                "final_window_accuracy": float(np.mean(ep_accs[-tail_n:])),
                "final_true_hit_prob": float(np.mean(ep_true_probs[-tail_n:])),
                "mae_from_target": float(
                    np.mean([abs(p - TARGET_ACCURACY) for p in ep_true_probs[-tail_n:]])
                ),
                "flow_zone_pct": float(
                    np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in ep_true_probs[-tail_n:]])
                )
                * 100.0,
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
                f"final_p={history[-1]['final_true_hit_prob']:.3f} | "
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
    """Trening end-to-end przez żywe żądania HTTP POST do uruchomionego FastAPI."""
    import requests

    rng = random.Random(seed)
    session = requests.Session()
    train_profiles = ["beginner", "intermediate", "expert", "dynamic"]
    history: List[dict] = []

    for ep in range(1, episodes + 1):
        profile_key = train_profiles[(ep - 1) % len(train_profiles)]
        env = AimTrainerSimulator(
            profile=PLAYER_PROFILES[profile_key],
            total_steps=steps_per_episode,
            accuracy_mode=accuracy_mode,
            window_shots=window_shots,
            rng=rng,
        )
        sid = f"bot-api-ep-{ep}-{int(time.time() * 1000)}"
        ep_rewards, ep_accs, ep_true_probs = [], [], []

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
            }
            resp = session.post(api_url, json=payload, timeout=10)
            resp.raise_for_status()
            act = resp.json()["action"]
            env.apply_action(act["difficulty_modifier_1"], act["difficulty_modifier_2"])

            ep_rewards.append(compute_flow_reward(reported_acc))
            ep_accs.append(batch_acc)
            ep_true_probs.append(true_prob)

        tail_n = max(5, steps_per_episode // 3)
        history.append(
            {
                "episode": ep,
                "profile": profile_key,
                "mean_reward": float(np.mean(ep_rewards)),
                "mean_batch_accuracy": float(np.mean(ep_accs)),
                "final_window_accuracy": float(np.mean(ep_accs[-tail_n:])),
                "final_true_hit_prob": float(np.mean(ep_true_probs[-tail_n:])),
                "mae_from_target": float(
                    np.mean([abs(p - TARGET_ACCURACY) for p in ep_true_probs[-tail_n:]])
                ),
                "flow_zone_pct": float(
                    np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in ep_true_probs[-tail_n:]])
                )
                * 100.0,
                "final_target_size": env.target_size,
                "final_target_lifespan": env.target_lifespan,
                "mean_loss": float("nan"),
                "epsilon": float("nan"),
            }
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
    """Porównuje strategie: Statyczny (bez DDA) vs Losowy vs wytrenowany DQN (ε=0)."""
    policies = ["static", "random"] + (["dqn"] if agent is not None else [])
    summary_rows, trajectory_rows = [], []

    for policy in policies:
        for profile_key, profile in PLAYER_PROFILES.items():
            run_accs, run_probs, run_maes, run_flows, run_rewards = [], [], [], [], []
            run_sizes, run_times = [], []

            for run_idx in range(eval_runs_per_profile):
                rng = random.Random(seed * 1000 + run_idx * 17 + hash(profile_key) % 97)
                env = AimTrainerSimulator(
                    profile=profile,
                    total_steps=steps_per_episode,
                    accuracy_mode=accuracy_mode,
                    window_shots=window_shots,
                    rng=rng,
                )
                step_accs, step_probs, step_rewards = [], [], []

                for step_num in range(1, steps_per_episode + 1):
                    size_before, time_before = env.target_size, env.target_lifespan
                    reported_acc, batch_acc, true_prob = env.play_batch()
                    reward = compute_flow_reward(reported_acc)

                    if policy == "static":
                        action_idx = 2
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

                sl = slice(steps_per_episode // 2, None)
                tail_probs = step_probs[sl]
                run_accs.append(float(np.mean(step_accs[sl])))
                run_probs.append(float(np.mean(tail_probs)))
                run_maes.append(float(np.mean([abs(p - TARGET_ACCURACY) for p in tail_probs])))
                run_flows.append(
                    float(np.mean([FLOW_LOW <= p <= FLOW_HIGH for p in tail_probs])) * 100.0
                )
                run_rewards.append(float(np.mean(step_rewards[sl])))
                run_sizes.append(env.target_size)
                run_times.append(env.target_lifespan)

            summary_rows.append(
                {
                    "policy": policy,
                    "profile": profile_key,
                    "profile_pl": profile.label_pl,
                    "mean_accuracy": float(np.mean(run_accs)),
                    "std_accuracy": float(np.std(run_accs)),
                    "mean_true_hit_prob": float(np.mean(run_probs)),
                    "std_true_hit_prob": float(np.std(run_probs)),
                    "mae_from_target": float(np.mean(run_maes)),
                    "std_mae": float(np.std(run_maes)),
                    "flow_zone_pct": float(np.mean(run_flows)),
                    "std_flow_zone_pct": float(np.std(run_flows)),
                    "mean_reward": float(np.mean(run_rewards)),
                    "mean_final_size": float(np.mean(run_sizes)),
                    "mean_final_lifespan": float(np.mean(run_times)),
                }
            )

    return summary_rows, trajectory_rows


def probe_q_values(agent: DQNAgent) -> List[dict]:
    """Sprawdza wyuczoną politykę Q(s, a) w całym zakresie celności 0..100%."""
    rows = []
    for acc_pct in range(0, 105, 5):
        acc = acc_pct / 100.0
        state_vec = build_state_vector(acc, 30, INIT_TARGET_SIZE, INIT_TARGET_LIFESPAN)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bot treningowy i ewaluacyjny DDA RL.")
    parser.add_argument("--mode", choices=["local", "api"], default="local")
    parser.add_argument("--url", default="http://localhost:8000/api/rl-step")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps-per-episode", type=int, default=30)
    parser.add_argument("--accuracy-mode", choices=["window", "ema", "cumulative"], default="window")
    parser.add_argument("--window-shots", type=int, default=15)
    parser.add_argument("--eval-runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(BACKEND_DIR / "results"))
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
            args.episodes, args.steps_per_episode, args.accuracy_mode, args.window_shots, args.seed
        )
        saved_path = agent.save(out_dir / "dqn_model.pt")
        print(f"Zapisano wagi modelu: {saved_path}")
    else:
        history = run_training_api(
            args.url, args.episodes, args.steps_per_episode, args.accuracy_mode, args.window_shots, args.seed
        )

    save_csv(history, out_dir / "training_history.csv")

    print("\n=== Ewaluacja porównawcza (Statyczny vs Losowy vs DQN) ===")
    summary_rows, trajectory_rows = evaluate_policies(
        agent, args.steps_per_episode, args.eval_runs, args.accuracy_mode, args.window_shots, args.seed
    )
    save_csv(summary_rows, out_dir / "evaluation_summary.csv")
    save_csv(trajectory_rows, out_dir / "evaluation_trajectories.csv")

    q_rows = probe_q_values(agent) if agent is not None else None
    if q_rows:
        save_csv(q_rows, out_dir / "q_table_probe.csv")

    generate_learning_curve_svg(history, out_dir / "fig1_learning_curve.svg")
    generate_adaptation_svg(trajectory_rows, out_dir / "fig2_dda_adaptation.svg")
    generate_baseline_comparison_svg(summary_rows, out_dir / "fig3_baseline_comparison.svg")
    write_thesis_report(out_dir / "thesis_report.md", args, history, summary_rows, q_rows)

    print(f"\n=== Zakończono w {time.time() - t0:.1f}s. Wyniki zapisano w: {out_dir} ===")


if __name__ == "__main__":
    main()
