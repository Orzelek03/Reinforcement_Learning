"""
Testy jednostkowe i integracyjne systemu DDA RL (FastAPI + PyTorch DQN).

Uruchomienie:
    python -m unittest backend/tests/test_system.py -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import httpx
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as backend_main  # noqa: E402
from main import (  # noqa: E402
    ACTION_SPACE,
    DEFAULT_MODEL_PATH,
    DQNAgent,
    app,
    build_state_vector,
    compute_difficulty_level,
    compute_flow_reward,
)


class TestRLLogicUnit(unittest.TestCase):
    """Testy jednostkowe logiki RL (normalizacja, funkcja nagrody, skala trudności, DQN)."""

    def test_state_vector_normalization_and_clipping(self) -> None:
        vec_mid = build_state_vector(0.75, 30, 70.0, 1200.0)
        self.assertEqual(vec_mid.shape, (4,))
        self.assertEqual(vec_mid.dtype, np.float32)
        self.assertAlmostEqual(float(vec_mid[0]), 0.75, places=5)
        self.assertAlmostEqual(float(vec_mid[1]), 0.50, places=5)
        self.assertAlmostEqual(float(vec_mid[2]), 0.50, places=5)
        self.assertAlmostEqual(float(vec_mid[3]), 0.50, places=5)

        # Przycinanie wartości spoza zakresu (clamping do [0, 1])
        vec_low = build_state_vector(-0.5, -10, 5.0, 100.0)
        vec_high = build_state_vector(1.8, 999, 500.0, 9000.0)
        self.assertTrue(np.allclose(vec_low, [0.0, 0.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(vec_high, [1.0, 1.0, 1.0, 1.0]))

    def test_flow_reward_symmetry_and_extrema(self) -> None:
        r_target = compute_flow_reward(0.75)
        r_65 = compute_flow_reward(0.65)
        r_85 = compute_flow_reward(0.85)
        r_50 = compute_flow_reward(0.50)
        r_100 = compute_flow_reward(1.00)
        r_0 = compute_flow_reward(0.00)

        self.assertAlmostEqual(r_target, 1.0, places=6)
        self.assertAlmostEqual(r_65, r_85, places=6)
        self.assertGreater(r_65, 0.40)
        self.assertAlmostEqual(r_50, r_100, places=6)
        self.assertLess(r_100, -0.75)  # Wyraźna kara za nudę (100% trafień)
        self.assertAlmostEqual(r_0, -1.0, places=4)

    def test_difficulty_level_scale_bounds(self) -> None:
        self.assertEqual(compute_difficulty_level(120.0, 2000.0), 1)
        self.assertEqual(compute_difficulty_level(20.0, 400.0), 10)
        self.assertEqual(compute_difficulty_level(50.0, 1200.0), 6)
        # Wartości skrajne nadal w [1, 10]
        self.assertEqual(compute_difficulty_level(999.0, 9999.0), 1)
        self.assertEqual(compute_difficulty_level(1.0, 10.0), 10)

    def test_dqn_checkpoint_save_load_and_eval_determinism(self) -> None:
        agent_a = DQNAgent()
        state = build_state_vector(0.6, 20, 50.0, 1200.0)
        expected_action = agent_a.get_action(state, eval_mode=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_model.pt"
            agent_a.save(ckpt_path)
            self.assertTrue(ckpt_path.exists())

            agent_b = DQNAgent()
            self.assertTrue(agent_b.load(ckpt_path))
            self.assertTrue(agent_b.model_loaded)

            # Wielokrotne wywołanie w trybie ewaluacji musi być w 100% deterministyczne
            actions = [agent_b.get_action(state, eval_mode=True) for _ in range(10)]
            self.assertTrue(all(a == expected_action for a in actions))

    def test_trained_model_policy_sanity(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Brak wytrenowanego pliku dqn_model.pt")
        agent = DQNAgent()
        self.assertTrue(agent.load(DEFAULT_MODEL_PATH))

        low_acc_state = build_state_vector(0.20, 30, 50.0, 1200.0)
        high_acc_state = build_state_vector(0.95, 30, 50.0, 1200.0)

        act_low = agent.get_action(low_acc_state, eval_mode=True)
        act_high = agent.get_action(high_acc_state, eval_mode=True)

        # Przy 20% celności model musi ułatwiać (> 1.0), przy 95% utrudniać (< 1.0)
        self.assertGreater(ACTION_SPACE[act_low][0], 1.0)
        self.assertLess(ACTION_SPACE[act_high][0], 1.0)


class TestFastAPIIntegration(unittest.IsolatedAsyncioTestCase):
    """Testy integracyjne warstwy REST API (FastAPI + Pydantic przez ASGI)."""

    async def asyncSetUp(self) -> None:
        self._orig_train_mode = backend_main.agent.train_mode
        self._orig_memory_len = len(backend_main.agent.memory)
        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url="http://test")

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        backend_main.agent.train_mode = self._orig_train_mode
        while len(backend_main.agent.memory) > self._orig_memory_len:
            backend_main.agent.memory.pop()
        backend_main.active_sessions.pop("test-session-valid", None)
        backend_main.active_sessions.pop("test-session-train", None)

    async def test_health_endpoint(self) -> None:
        resp = await self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        for key in ("model_loaded", "train_mode", "epsilon", "train_steps", "memory_size", "device"):
            self.assertIn(key, data)

    async def test_rl_step_valid_payload_and_response_schema(self) -> None:
        payload = {
            "session_id": "test-session-valid",
            "game_id": "aim_trainer",
            "state": {
                "accuracy": 0.75,
                "step_count": 15,
                "target_size": 50.0,
                "target_lifespan": 1200.0,
            },
        }
        resp = await self.client.post("/api/rl-step", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertIn("action", body)
        self.assertIn("meta", body)
        mod_pair = (
            body["action"]["difficulty_modifier_1"],
            body["action"]["difficulty_modifier_2"],
        )
        self.assertIn(mod_pair, ACTION_SPACE.values())
        self.assertGreaterEqual(body["meta"]["difficulty_level"], 1)
        self.assertLessEqual(body["meta"]["difficulty_level"], 10)
        self.assertAlmostEqual(body["meta"]["flow_reward"], 1.0, places=3)

    async def test_rl_step_invalid_payloads_return_422(self) -> None:
        invalid_cases = [
            {},  # Pusty JSON
            {"session_id": "s1", "game_id": "aim_trainer"},  # Brak obiektu state
            {
                "session_id": "s1",
                "game_id": "aim_trainer",
                "state": {"accuracy": "not-a-float", "step_count": 5},  # Błędny typ
            },
        ]
        for bad_payload in invalid_cases:
            resp = await self.client.post("/api/rl-step", json=bad_payload)
            self.assertEqual(resp.status_code, 422)

    async def test_model_mode_toggle(self) -> None:
        resp_on = await self.client.post("/api/model/mode", json={"train_mode": True})
        self.assertEqual(resp_on.status_code, 200)
        self.assertTrue(resp_on.json()["train_mode"])

        resp_off = await self.client.post("/api/model/mode", json={"train_mode": False})
        self.assertEqual(resp_off.status_code, 200)
        self.assertFalse(resp_off.json()["train_mode"])

    async def test_online_training_records_transition_in_replay_buffer(self) -> None:
        await self.client.post("/api/model/mode", json={"train_mode": True})
        mem_before = len(backend_main.agent.memory)

        for step in (5, 10):
            resp = await self.client.post(
                "/api/rl-step",
                json={
                    "session_id": "test-session-train",
                    "game_id": "aim_trainer",
                    "state": {
                        "accuracy": 0.60,
                        "step_count": step,
                        "target_size": 50.0,
                        "target_lifespan": 1200.0,
                    },
                },
            )
            self.assertEqual(resp.status_code, 200)

        self.assertEqual(len(backend_main.agent.memory), mem_before + 1)


if __name__ == "__main__":
    unittest.main()
