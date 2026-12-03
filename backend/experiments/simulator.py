"""
Symulator środowiska Aim Trainer oraz syntetycznych profili graczy.

Model prawdopodobieństwa trafienia inspirowany jest prawem Fittsa:
większy cel (target_size) oraz dłuższy czas ekspozycji (target_lifespan)
zwiększają prawdopodobieństwo trafienia zgodnie z funkcją logistyczną.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Dict, Optional, Tuple

# Parametry gry (zgodne z frontend/src/components/AimTrainer.tsx)
INIT_TARGET_SIZE = 50
INIT_TARGET_LIFESPAN = 1200
MIN_TARGET_SIZE, MAX_TARGET_SIZE = 20, 120
MIN_TARGET_LIFESPAN, MAX_TARGET_LIFESPAN = 400, 2000
BATCH_SHOTS = 5
TARGET_ACCURACY = 0.75
FLOW_LOW, FLOW_HIGH = 0.65, 0.85


@dataclass
class PlayerProfile:
    """Profil syntetycznego gracza (opcjonalnie ze zmianą umiejętności w czasie)."""

    key: str
    label_pl: str
    base_skill: float
    skill_end: Optional[float] = None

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


def compute_hit_probability(
    skill: float, target_size: float, target_lifespan: float
) -> float:
    """Prawdopodobieństwo trafienia"""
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
    """Aplikuje mnożniki trudności z ograniczeniem do bezpiecznych granic gry."""
    new_size = max(MIN_TARGET_SIZE, min(MAX_TARGET_SIZE, int(round(size * mod_size))))
    new_lifespan = max(
        MIN_TARGET_LIFESPAN, min(MAX_TARGET_LIFESPAN, int(round(lifespan * mod_time)))
    )
    return new_size, new_lifespan


class AimTrainerSimulator:
    """Symulacja rozgrywki w środowisku"""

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
        Symuluje paczkę BATCH_SHOTS (5) strzałów.
        Zwraca: (celność_raportowana_do_RL, celność_paczki, teoretyczne_prawd_trafienia).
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
