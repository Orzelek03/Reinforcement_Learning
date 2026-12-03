from collections import deque
from pathlib import Path
from typing import Optional
import math
import random

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Stałe środowiska gry (zgodne z AimTrainer.tsx)
MIN_TARGET_SIZE, MAX_TARGET_SIZE = 20.0, 120.0
MIN_TARGET_LIFESPAN, MAX_TARGET_LIFESPAN = 400.0, 2000.0
TARGET_ACCURACY = 0.75

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "results" / "dqn_model.pt"

# Mapowanie akcji agenta na mnożniki -> Zmiana trudności (rozmiar, czas trwania)
ACTION_SPACE = {
    0: (0.85, 0.85),  # Największe utrudnienie
    1: (0.95, 0.95),  # Lekkie utrudnienie
    2: (1.00, 1.00),  # Bez zmian
    3: (1.05, 1.05),  # Lekkie ułatwienie
    4: (1.15, 1.15),  # Największe ułatwienie
}

ACTION_LABELS = {
    0: "Mocne utrudnienie (×0.85)",
    1: "Lekkie utrudnienie (×0.95)",
    2: "Utrzymanie poziomu (×1.00)",
    3: "Lekkie ułatwienie (×1.05)",
    4: "Mocne ułatwienie (×1.15)",
}


# PYDANTIC SCHEMAS -> DANE
class StatePayload(BaseModel):
    accuracy: float
    step_count: int
    target_size: float = 50.0
    target_lifespan: float = 1200.0


class RLStepPayload(BaseModel):
    session_id: str
    game_id: str
    state: StatePayload
    reward: Optional[float] = None  # Opcjonalne; nagroda Flow liczona po stronie silnika RL


class ActionModifier(BaseModel):
    difficulty_modifier_1: float
    difficulty_modifier_2: float


class RLActionMeta(BaseModel):
    action_idx: int
    action_label: str
    epsilon: float
    flow_reward: float
    train_mode: bool
    difficulty_level: int


class RLActionResponse(BaseModel):
    action: ActionModifier
    meta: RLActionMeta


class ModelModePayload(BaseModel):
    train_mode: bool


def build_state_vector(
    accuracy: float,
    step_count: int,
    target_size: float = 50.0,
    target_lifespan: float = 1200.0,
) -> np.ndarray:
    """Zwrot wektora stanu (4 elementy) z normalizacją do zakresu [0, 1]."""
    acc_norm = float(np.clip(accuracy, 0.0, 1.0))
    step_norm = float(min(max(step_count, 0) / 60.0, 1.0))
    size_norm = float(
        np.clip((target_size - MIN_TARGET_SIZE) / (MAX_TARGET_SIZE - MIN_TARGET_SIZE), 0.0, 1.0)
    )
    time_norm = float(
        np.clip(
            (target_lifespan - MIN_TARGET_LIFESPAN) / (MAX_TARGET_LIFESPAN - MIN_TARGET_LIFESPAN),
            0.0,
            1.0,
        )
    )
    return np.array([acc_norm, step_norm, size_norm, time_norm], dtype=np.float32)


def compute_flow_reward(accuracy: float) -> float:
    """
    Nagroda - Krzywa Gaussa wokół docelowej wartości 75%
    """
    sigma = 0.12
    gaussian = math.exp(-((accuracy - TARGET_ACCURACY) ** 2) / (2.0 * sigma * sigma))
    return float(2.0 * gaussian - 1.0)


def compute_difficulty_level(target_size: float, target_lifespan: float) -> int:
    """Skala trudności 1-10"""
    size_norm = np.clip((target_size - MIN_TARGET_SIZE) / (MAX_TARGET_SIZE - MIN_TARGET_SIZE), 0.0, 1.0)
    time_norm = np.clip(
        (target_lifespan - MIN_TARGET_LIFESPAN) / (MAX_TARGET_LIFESPAN - MIN_TARGET_LIFESPAN),
        0.0,
        1.0,
    )
    easiness = 0.5 * float(size_norm) + 0.5 * float(time_norm)
    level = int(round(1 + (1.0 - easiness) * 9))
    return max(1, min(10, level))


# Sieć neuronowa
class DDANetwork(nn.Module):
    def __init__(self, input_dim: int = 4, output_dim: int = 5):
        super().__init__()
        # MLP
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),  # wartości Q dla 5 akcji
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Deep Q-Learning z Target Network oraz zapisem/wczytywaniem wag
class DQNAgent:
    def __init__(self, state_dim: int = 4, action_dim: int = 5):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DDANetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_model = DDANetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.SmoothL1Loss()  # Huber Loss – bardziej stabilny niż MSE w DQN

        # Pamięć powtórek (Experience Replay) do przełamywania korelacji
        self.memory = deque(maxlen=5000)

        # Hiperparametry
        self.gamma = 0.95          # Dyskontowanie przyszłych nagród
        self.epsilon = 1.0          # Początkowa eksploracja
        self.epsilon_min = 0.05     # Minimalna eksploracja podczas treningu
        self.epsilon_decay = 0.9988 # Łagodniejsze wygaszanie eksploracji (ok. 80-100 epizodów)
        self.target_update_freq = 50

        self.train_steps = 0
        self.train_mode = True
        self.model_loaded = False

    def get_action(self, state_vector: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and self.train_mode and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_dim)

        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return int(torch.argmax(q_values[0]).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool = False,
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self, batch_size: int = 32) -> Optional[float]:
        if len(self.memory) < batch_size:
            return None  # Oczekiwanie na minimalną liczbę próbek

        minibatch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor(np.array([m[0] for m in minibatch])).to(self.device)
        actions = torch.LongTensor(np.array([m[1] for m in minibatch])).to(self.device)
        rewards = torch.FloatTensor(np.array([m[2] for m in minibatch])).to(self.device)
        next_states = torch.FloatTensor(np.array([m[3] for m in minibatch])).to(self.device)
        dones = torch.FloatTensor(np.array([1.0 if m[4] else 0.0 for m in minibatch])).to(self.device)

        # Równanie Bellmana z Target Network
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            max_next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (1.0 - dones) * (self.gamma * max_next_q_values)

        loss = self.criterion(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return float(loss.item())

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "epsilon": self.epsilon,
                "train_steps": self.train_steps,
                "action_space": ACTION_SPACE,
            },
            path,
        )
        return path

    def load(self, path: Path = DEFAULT_MODEL_PATH) -> bool:
        if not path.exists():
            return False
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint.get("state_dim") != self.state_dim or checkpoint.get("action_dim") != self.action_dim:
            return False
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.target_model.load_state_dict(self.model.state_dict())
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon_min))
        self.train_steps = int(checkpoint.get("train_steps", 0))
        self.model_loaded = True
        return True


# Konfiguracja FastAPI i Stanu
app = FastAPI(title="DDA RL Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = DQNAgent()
# Automatyczne wczytanie wcześniej wytrenowanego modelu, jeśli istnieje
if agent.load(DEFAULT_MODEL_PATH):
    agent.train_mode = False  # Domyślnie tryb ewaluacji (ε=0) dla gotowego modelu

active_sessions: dict = {}  # Przechowywanie poprzedniego stanu dla aktywnych sesji


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": agent.model_loaded,
        "train_mode": agent.train_mode,
        "epsilon": round(agent.epsilon, 4),
        "train_steps": agent.train_steps,
        "memory_size": len(agent.memory),
        "device": str(agent.device),
    }


@app.post("/api/model/mode")
async def set_model_mode(payload: ModelModePayload):
    agent.train_mode = payload.train_mode
    return {
        "train_mode": agent.train_mode,
        "epsilon": round(agent.epsilon, 4),
    }


@app.post("/api/model/save")
async def save_model():
    saved_path = agent.save(DEFAULT_MODEL_PATH)
    return {
        "saved": True,
        "path": str(saved_path),
        "train_steps": agent.train_steps,
    }


@app.post("/api/rl-step", response_model=RLActionResponse)
async def rl_step(payload: RLStepPayload):
    session = payload.session_id

    current_state = build_state_vector(
        accuracy=payload.state.accuracy,
        step_count=payload.state.step_count,
        target_size=payload.state.target_size,
        target_lifespan=payload.state.target_lifespan,
    )

    flow_reward = compute_flow_reward(payload.state.accuracy)

    # Nauka tylko w trybie treningu i gdy istnieje poprzedni krok tej samej sesji
    if agent.train_mode and session in active_sessions:
        prev_state = active_sessions[session]["state"]
        prev_action = active_sessions[session]["action"]
        agent.remember(prev_state, prev_action, flow_reward, current_state, done=False)
        agent.train_step()

    # Decyzja agenta na podstawie bieżącego stanu
    action_idx = agent.get_action(current_state, eval_mode=not agent.train_mode)

    active_sessions[session] = {
        "state": current_state,
        "action": action_idx,
    }

    mod_size, mod_time = ACTION_SPACE[action_idx]
    next_size = max(MIN_TARGET_SIZE, min(MAX_TARGET_SIZE, round(payload.state.target_size * mod_size)))
    next_time = max(
        MIN_TARGET_LIFESPAN,
        min(MAX_TARGET_LIFESPAN, round(payload.state.target_lifespan * mod_time)),
    )
    difficulty_level = compute_difficulty_level(next_size, next_time)

    return RLActionResponse(
        action=ActionModifier(
            difficulty_modifier_1=mod_size,
            difficulty_modifier_2=mod_time,
        ),
        meta=RLActionMeta(
            action_idx=action_idx,
            action_label=ACTION_LABELS[action_idx],
            epsilon=0.0 if not agent.train_mode else round(agent.epsilon, 4),
            flow_reward=round(flow_reward, 3),
            train_mode=agent.train_mode,
            difficulty_level=difficulty_level,
        ),
    )
