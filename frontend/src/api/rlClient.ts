import type { HealthResponse, RLActionResponse, RLStepPayload } from "../types/rl";

const API_BASE = "http://localhost:8000";

export async function sendStepToAPI(
  payload: RLStepPayload,
): Promise<RLActionResponse | null> {
  try {
    const response = await fetch(`${API_BASE}/api/rl-step`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorBody = await response.text();
      console.error("Szczegóły błędu z FastAPI:", errorBody);
      throw new Error(`Błąd HTTP: ${response.status}`);
    }
    const data: RLActionResponse = await response.json();
    return data;
  } catch (error) {
    // Błąd z połączeniem -> gra działa na starym poziomie trudności
    console.error("Błąd komunikacji z FastAPI:", error);
    return null;
  }
}

export async function checkBackendHealth(): Promise<HealthResponse | null> {
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    if (!response.ok) return null;
    return (await response.json()) as HealthResponse;
  } catch {
    return null;
  }
}

export async function setBackendModelMode(
  trainMode: boolean,
): Promise<{ train_mode: boolean; epsilon: number } | null> {
  try {
    const response = await fetch(`${API_BASE}/api/model/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ train_mode: trainMode }),
    });
    if (!response.ok) return null;
    return (await response.json()) as { train_mode: boolean; epsilon: number };
  } catch {
    return null;
  }
}

export async function saveBackendModel(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/api/model/save`, {
      method: "POST",
    });
    return response.ok;
  } catch {
    return false;
  }
}
