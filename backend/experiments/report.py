"""
Generator raportów, plików CSV oraz wektorowych wykresów SVG do pracy inżynierskiej.
Nie wymaga zewnętrznych bibliotek wykresowych (np. matplotlib).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from experiments.simulator import (
    BATCH_SHOTS,
    FLOW_HIGH,
    FLOW_LOW,
    MAX_TARGET_SIZE,
    MIN_TARGET_SIZE,
    PLAYER_PROFILES,
    TARGET_ACCURACY,
)


def save_csv(rows: List[dict], out_path: Path) -> None:
    if not rows:
        return
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _moving_average(values: List[float], window: int = 15) -> List[float]:
    return [
        sum(values[max(0, i - window + 1) : i + 1]) / (i - max(0, i - window + 1) + 1)
        for i in range(len(values))
    ]


def generate_learning_curve_svg(history: List[dict], out_path: Path) -> None:
    """Wykres krzywej uczenia: nagroda epizodu, średnia krocząca oraz spadek epsilon."""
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
    pad = (y_max - y_min) * 0.08
    y_min, y_max = y_min - pad, y_max + pad

    sx = lambda ep: ml + ((ep - eps[0]) / max(1, eps[-1] - eps[0])) * pw
    sy = lambda val: mt + ph - ((val - y_min) / max(1e-6, y_max - y_min)) * ph
    sy_eps = lambda val: mt + ph - (val * ph)

    raw_pts = " ".join(f"{sx(e):.1f},{sy(r):.1f}" for e, r in zip(eps, rewards))
    ma_pts = " ".join(f"{sx(e):.1f},{sy(r):.1f}" for e, r in zip(eps, ma_rewards))

    grid_lines = "".join(
        f'<line x1="{ml}" y1="{sy(y_min + i*(y_max-y_min)/5):.1f}" x2="{w-mr}" '
        f'y2="{sy(y_min + i*(y_max-y_min)/5):.1f}" stroke="#e2e8f0"/>'
        f'<text x="{ml-10}" y="{sy(y_min + i*(y_max-y_min)/5)+4:.1f}" text-anchor="end" '
        f'font-size="11" fill="#475569">{y_min + i*(y_max-y_min)/5:.2f}</text>'
        for i in range(6)
    )
    x_ticks = "".join(
        f'<line x1="{sx(int(round(eps[0]+i*(eps[-1]-eps[0])/5))):.1f}" y1="{mt+ph}" '
        f'x2="{sx(int(round(eps[0]+i*(eps[-1]-eps[0])/5))):.1f}" y2="{mt+ph+5}" stroke="#64748b"/>'
        f'<text x="{sx(int(round(eps[0]+i*(eps[-1]-eps[0])/5))):.1f}" y="{mt+ph+20}" '
        f'text-anchor="middle" font-size="11" fill="#475569">{int(round(eps[0]+i*(eps[-1]-eps[0])/5))}</text>'
        for i in range(6)
    )

    eps_layer = ""
    if has_eps:
        eps_pts = " ".join(f"{sx(e):.1f},{sy_eps(v):.1f}" for e, v in zip(eps, epsilons))
        ticks = "".join(
            f'<text x="{w-mr+10}" y="{sy_eps(v)+4:.1f}" font-size="11" fill="#d97706">{v:.2f}</text>'
            for v in (0.0, 0.25, 0.5, 0.75, 1.0)
        )
        eps_layer = (
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6,4" points="{eps_pts}"/>'
            f'{ticks}<text x="{w-18}" y="{mt+ph/2:.1f}" transform="rotate(90 {w-18},{mt+ph/2:.1f})" '
            f'text-anchor="middle" font-size="12" fill="#d97706">Eksploracja (ε)</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Krzywa uczenia agenta DQN (DDA Aim Trainer)</text>
  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
  {grid_lines}{x_ticks}
  <polyline fill="none" stroke="#93c5fd" stroke-width="1.2" opacity="0.7" points="{raw_pts}"/>
  <polyline fill="none" stroke="#1d4ed8" stroke-width="2.6" points="{ma_pts}"/>
  {eps_layer}
  <text x="{ml+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="12" fill="#334155">Epizod treningowy</text>
  <text x="20" y="{mt+ph/2:.1f}" transform="rotate(-90 20,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#1d4ed8">Średnia nagroda Flow</text>
  <g transform="translate({ml+14},{mt+12})">
    <rect x="0" y="0" width="285" height="58" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>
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
    """Wykres dwupanelowy: adaptacja prawdopodobieństwa trafienia oraz rozmiaru celu."""
    dqn_rows = [r for r in trajectories if r["policy"] == "dqn"]
    if not dqn_rows:
        return

    w, h = 900, 560
    ml, mr, mt, gap, mb = 70, 185, 55, 45, 55
    pw, ph = w - ml - mr, (h - mt - mb - gap) / 2
    top_y2 = mt + ph + gap
    max_step = max(r["step"] for r in dqn_rows)

    colors = {
        "beginner": "#dc2626",
        "intermediate": "#2563eb",
        "expert": "#059669",
        "dynamic": "#7c3aed",
    }
    sx = lambda step: ml + ((step - 1) / max(1, max_step - 1)) * pw
    sy_top = lambda prob: mt + ph - (prob * ph)
    sy_bot = lambda sz: top_y2 + ph - ((sz - MIN_TARGET_SIZE) / (MAX_TARGET_SIZE - MIN_TARGET_SIZE)) * ph

    top_lines, bot_lines, legend_items = [], [], []
    for idx, (pkey, prof) in enumerate(PLAYER_PROFILES.items()):
        prows = sorted([r for r in dqn_rows if r["profile"] == pkey], key=lambda x: x["step"])
        if not prows:
            continue
        col = colors[pkey]
        top_lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="'
            + " ".join(f"{sx(r['step']):.1f},{sy_top(r['true_hit_prob']):.1f}" for r in prows)
            + '"/>'
        )
        bot_lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="'
            + " ".join(f"{sx(r['step']):.1f},{sy_bot(r['target_size']):.1f}" for r in prows)
            + '"/>'
        )
        ly = mt + 20 + idx * 24
        legend_items.append(
            f'<line x1="{w-mr+16}" y1="{ly}" x2="{w-mr+38}" y2="{ly}" stroke="{col}" stroke-width="3"/>'
            f'<text x="{w-mr+44}" y="{ly+4}" font-size="11" fill="#1e293b">{prof.label_pl}</text>'
        )

    top_grid = "".join(
        f'<line x1="{ml}" y1="{sy_top(v):.1f}" x2="{ml+pw}" y2="{sy_top(v):.1f}" stroke="#e2e8f0"/>'
        f'<text x="{ml-8}" y="{sy_top(v)+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{int(v*100)}%</text>'
        for v in (0.0, 0.25, 0.5, 0.75, 1.0)
    )
    bot_grid = "".join(
        f'<line x1="{ml}" y1="{sy_bot(sz):.1f}" x2="{ml+pw}" y2="{sy_bot(sz):.1f}" stroke="#e2e8f0"/>'
        f'<text x="{ml-8}" y="{sy_bot(sz)+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{sz}px</text>'
        for sz in (20, 45, 70, 95, 120)
    )
    x_ticks = "".join(
        f'<text x="{sx(t):.1f}" y="{top_y2+ph+20:.1f}" text-anchor="middle" font-size="11" fill="#475569">{t}</text>'
        for t in (1, max_step // 4, max_step // 2, (3 * max_step) // 4, max_step)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Adaptacja trudności przez wytrenowany model DQN (ε = 0)</text>
  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>
  <rect x="{ml}" y="{sy_top(FLOW_HIGH):.1f}" width="{pw}" height="{sy_top(FLOW_LOW)-sy_top(FLOW_HIGH):.1f}" fill="#bbf7d0" opacity="0.45"/>
  {top_grid}
  <line x1="{ml}" y1="{sy_top(TARGET_ACCURACY):.1f}" x2="{ml+pw}" y2="{sy_top(TARGET_ACCURACY):.1f}" stroke="#15803d" stroke-width="1.5" stroke-dasharray="6,4"/>
  {''.join(top_lines)}
  <text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Prawd. trafienia gracza</text>
  <rect x="{ml}" y="{top_y2:.1f}" width="{pw}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>
  {bot_grid}{''.join(bot_lines)}{x_ticks}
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
    """Wykres słupkowy porównujący MAE od 75% (Statyczny vs Losowy vs DQN)."""
    w, h = 860, 420
    ml, mr, mt, mb = 70, 30, 60, 75
    pw, ph = w - ml - mr, h - mt - mb

    profiles = list(PLAYER_PROFILES.keys())
    policies = ["static", "random", "dqn"]
    labels = {"static": "Statyczny (bez DDA)", "random": "Losowy agent", "dqn": "Wytrenowany DQN (RL)"}
    colors = {"static": "#94a3b8", "random": "#f59e0b", "dqn": "#10b981"}

    lookup = {(r["policy"], r["profile"]): r for r in summary_rows}
    y_max = max(0.35, math.ceil(max((r["mae_from_target"] for r in summary_rows), default=0.5) * 10) / 10 + 0.05)
    sy = lambda val: mt + ph - (val / y_max) * ph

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
            bx, by = gx + pi * (bar_w + 8), sy(val)
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{(mt+ph)-by:.1f}" rx="3" fill="{colors[pol]}"/>'
                f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" font-weight="bold" fill="#1e293b">{val*100:.1f}pp</text>'
            )
        bars.append(
            f'<text x="{ml+(gi+0.5)*group_w:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="11" fill="#334155">{PLAYER_PROFILES[pkey].label_pl}</text>'
        )

    grid = "".join(
        f'<line x1="{ml}" y1="{sy(i*y_max/5):.1f}" x2="{ml+pw}" y2="{sy(i*y_max/5):.1f}" stroke="#e2e8f0"/>'
        f'<text x="{ml-8}" y="{sy(i*y_max/5)+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{i*y_max*20:.0f}pp</text>'
        for i in range(6)
    )
    legend = "".join(
        f'<rect x="{ml+16+i*210}" y="38" width="14" height="12" rx="2" fill="{colors[pol]}"/>'
        f'<text x="{ml+36+i*210}" y="48" font-size="11" fill="#334155">{labels[pol]}</text>'
        for i, pol in enumerate(policies)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff">
  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Porównanie błędu MAE od docelowej celności 75% (niżej = lepiej)</text>
  {legend}
  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
  {grid}{''.join(bars)}
  <text x="18" y="{mt+ph/2:.1f}" transform="rotate(-90 18,{mt+ph/2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Średni błąd |celność - 75%| [pp]</text>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def write_thesis_report(
    out_path: Path,
    args: Any,
    history: List[dict],
    summary_rows: List[dict],
    q_rows: Optional[List[dict]],
) -> None:
    """Zapisuje gotowy raport po polsku (tabele Markdown + tabela LaTeX)."""
    first10, last10 = history[: min(10, len(history))], history[-min(10, len(history)) :]
    r_start = float(np.mean([r["mean_reward"] for r in first10]))
    r_end = float(np.mean([r["mean_reward"] for r in last10]))
    mae_start = float(np.mean([r["mae_from_target"] for r in first10])) * 100
    mae_end = float(np.mean([r["mae_from_target"] for r in last10])) * 100

    pnames = {"static": "Statyczny (bez DDA)", "random": "Losowy", "dqn": "DQN (RL)"}
    lines = [
        "# Raport z treningu i ewaluacji modelu RL (Aim Trainer DDA)",
        "",
        "## 1. Parametry eksperymentu",
        f"- Tryb uruchomienia: `{args.mode}`",
        f"- Tryb obliczania celności stanu: `{args.accuracy_mode}`"
        + (f" (okno {args.window_shots} strzałów)" if args.accuracy_mode == "window" else ""),
        f"- Liczba epizodów treningowych: **{args.episodes}** ({args.steps_per_episode} kroków RL / epizod, łącznie **{args.episodes * args.steps_per_episode * BATCH_SHOTS}** symulowanych strzałów)",
        f"- Liczba sesji ewaluacyjnych na profil (ε = 0): **{args.eval_runs}**",
        "- Cel strefy Flow: **75%** celności (akceptowalny przedział: **65%–85%**)",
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
            f"| {pnames[r['policy']]} | {r['profile_pl']} | "
            f"{r['mean_true_hit_prob']*100:.1f}% ± {r['std_true_hit_prob']*100:.1f}% | "
            f"{r['mae_from_target']*100:.1f} ± {r['std_mae']*100:.1f} | "
            f"{r['flow_zone_pct']:.1f}% | {r['mean_final_size']:.0f} | {r['mean_final_lifespan']:.0f} |"
        )

    lines.extend([
        "",
        "### Podsumowanie zbiorcze po wszystkich profilach",
        "",
        "| Strategia | Średnie MAE od 75% [pp] | Średni % czasu w strefie Flow | Średnia nagroda Flow |",
        "|---|---:|---:|---:|",
    ])
    for pol in ("static", "random", "dqn"):
        prows = [r for r in summary_rows if r["policy"] == pol]
        if prows:
            lines.append(
                f"| **{pnames[pol]}** | **{np.mean([r['mae_from_target'] for r in prows])*100:.1f} pp** | "
                f"**{np.mean([r['flow_zone_pct'] for r in prows]):.1f}%** | "
                f"**{np.mean([r['mean_reward'] for r in prows]):+.3f}** |"
            )

    lines.extend([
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
    ])
    for r in summary_rows:
        lines.append(
            f"{pnames[r['policy']]} & {r['profile_pl']} & "
            f"{r['mean_true_hit_prob']*100:.1f} $\\pm$ {r['std_true_hit_prob']*100:.1f} & "
            f"{r['mae_from_target']*100:.1f} & {r['flow_zone_pct']:.1f} & {r['mean_final_size']:.0f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", "```"])

    if q_rows:
        lines.extend([
            "",
            "## 5. Wyuczona polityka Q(s, a) dla wybranych stanów (step_norm = 0.5)",
            "",
            "| Celność stanu | Wybrana akcja | Mnożnik (rozmiar, czas) | Q(0) | Q(1) | Q(2) | Q(3) | Q(4) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for qr in q_rows:
            if int(round(qr["accuracy"] * 100)) in {0, 20, 40, 60, 75, 85, 100}:
                lines.append(
                    f"| {qr['accuracy']*100:.0f}% | {qr['best_action_idx']} | "
                    f"({qr['modifier_size']:.2f}, {qr['modifier_time']:.2f}) | "
                    f"{qr['q_action_0']:.2f} | {qr['q_action_1']:.2f} | "
                    f"{qr['q_action_2']:.2f} | {qr['q_action_3']:.2f} | {qr['q_action_4']:.2f} |"
                )

    out_path.write_text("\n".join(lines), encoding="utf-8")
