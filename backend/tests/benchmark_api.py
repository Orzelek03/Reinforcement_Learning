"""
Pomiar wydajności (latencji) inferencji PyTorch DQN oraz endpointu POST /api/rl-step.

Uruchomienie:
    python backend/tests/benchmark_api.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import time

import httpx
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as backend_main  # noqa: E402
from main import app, build_state_vector  # noqa: E402


async def run_benchmark(n_requests: int = 200) -> None:
    backend_main.agent.train_mode = False

    # 1. Pomiar czystej inferencji PyTorch (DQNAgent.get_action)
    sample_state = build_state_vector(0.72, 25, 55.0, 1250.0)
    for _ in range(20):
        backend_main.agent.get_action(sample_state, eval_mode=True)

    inf_times_ms = []
    for _ in range(n_requests):
        t0 = time.perf_counter()
        backend_main.agent.get_action(sample_state, eval_mode=True)
        inf_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Pomiar pełnego cyklu ASGI (FastAPI + Pydantic + inferencja DQN + serializacja JSON)
    payload = {
        "session_id": "bench-session",
        "game_id": "aim_trainer",
        "state": {
            "accuracy": 0.72,
            "step_count": 25,
            "target_size": 55.0,
            "target_lifespan": 1250.0,
        },
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for _ in range(10):
            await client.post("/api/rl-step", json=payload)

        api_times_ms = []
        for i in range(n_requests):
            payload["state"]["step_count"] = 5 * (i % 12 + 1)
            t0 = time.perf_counter()
            resp = await client.post("/api/rl-step", json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            api_times_ms.append(elapsed_ms)

    backend_main.active_sessions.pop("bench-session", None)

    for label, arr in [
        ("Czysta inferencja PyTorch DQN (CPU)", np.array(inf_times_ms)),
        ("Pełne żądanie POST /api/rl-step (FastAPI + Pydantic + DQN)", np.array(api_times_ms)),
    ]:
        print(f"\n=== {label} (N={n_requests}) ===")
        print(f"  Min    : {np.min(arr):.3f} ms")
        print(f"  Średnia: {np.mean(arr):.3f} ms")
        print(f"  Mediana: {np.median(arr):.3f} ms")
        print(f"  P95    : {np.percentile(arr, 95):.3f} ms")
        print(f"  P99    : {np.percentile(arr, 99):.3f} ms")
        print(f"  Max    : {np.max(arr):.3f} ms")


if __name__ == "__main__":
    asyncio.run(run_benchmark(200))
