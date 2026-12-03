import { useEffect, useState } from "react";
import AimTrainer, { type RLTelemetryUpdate } from "./components/AimTrainer";
import OtherGames from "./components/OtherGames";
import {
  checkBackendHealth,
  saveBackendModel,
  setBackendModelMode,
} from "./api/rlClient";

function App() {
  const [difficulty, setDifficulty] = useState<number>(6);
  const [activegame, setActivegame] = useState<string | null>("reaction");
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [trainMode, setTrainMode] = useState<boolean>(false);
  const [modelLoaded, setModelLoaded] = useState<boolean>(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [agentStatus, setAgentStatus] = useState<string>(
    "Oczekuje na akcję gracza...",
  );

  useEffect(() => {
    let active = true;

    const refreshHealth = async () => {
      const health = await checkBackendHealth();
      if (!active) return;
      if (health) {
        setBackendOnline(true);
        setTrainMode(health.train_mode);
        setModelLoaded(health.model_loaded);
      } else {
        setBackendOnline(false);
      }
    };

    void refreshHealth();
    const interval = window.setInterval(() => {
      void refreshHealth();
    }, 15000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const handleRLUpdate = (update: RLTelemetryUpdate) => {
    setDifficulty(update.difficultyLevel);
    setAgentStatus(update.agentStatus);
    setBackendOnline(update.isOnline);
  };

  const handleToggleMode = async () => {
    const nextMode = !trainMode;
    const res = await setBackendModelMode(nextMode);
    if (res) {
      setTrainMode(res.train_mode);
      setAgentStatus(
        res.train_mode
          ? `Tryb treningu online (ε=${res.epsilon.toFixed(2)})`
          : "Tryb ewaluacji wytrenowanego modelu (ε=0.00)",
      );
    }
  };

  const handleSaveModel = async () => {
    const ok = await saveBackendModel();
    setSaveMessage(ok ? "Zapisano wagi modelu" : "Błąd zapisu modelu");
    window.setTimeout(() => setSaveMessage(null), 3000);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-700 text-slate-100 font-san">
      <header className="bg-slate-900 px-6 py-4 border-b border-slate-900 items-center shadow-xl">
        <div className="w-full text-center ">
          <h1 className="text-5xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-emerald-400 min-h-[9vh] font-bitcount">
            Reinforcement-Learning Engine
          </h1>
          <h2 className="text-2xl pt-4 text-transparent bg-gradient-to-r bg-clip-text from-blue-400 via-emerald-400 to-blue-400 min-h-[4vh] font-anta">
            Auto-Adaptation Engine for Difficulty
          </h2>
        </div>
      </header>

      <main className="flex-1 min-h-[60vh] flex flex-row gap-5 items-center justify-center p-5">
        {/* Left column for games */}
        <div className="main-side-div flex-col gap-10 shrink-0 justify-center">
          <div className="text-center flex flex-col min-h-[5vh] gap-3 text-lg ">
            <h2 className="font-anta text-xl uppercase tracking-wider text-green-600/90 font-bold mb-6">
              Lista gier:
            </h2>
          </div>
          {/* game grid */}
          <div className="grid grid-cols-2 gap-8 w-full">
            <div className="relative group w-full aspect-[4/3]">
              <div className="bt-div"></div>
              <button
                className="bt-game w-full h-full flex items-center justify-center text-center leading-tight"
                onClick={() => setActivegame("reaction")}
              >
                Trening celności
              </button>
            </div>

            <div className="relative group w-full aspect-[4/3]">
              <div className="bt-div"></div>
              <button
                className="bt-game w-full h-full flex items-center justify-center text-center leading-tight"
                onClick={() => setActivegame("memory")}
              >
                Pamięć
              </button>
            </div>

            <div className="relative group w-full aspect-[4/3]">
              <div className="bt-div"></div>
              <button
                className="bt-game w-full h-full flex items-center justify-center text-center leading-tight"
                onClick={() => setActivegame("logical")}
              >
                Logika
              </button>
            </div>
          </div>
        </div>

        {/* Center column for gamearea */}
        <div className="w-[45vw] bg-slate-800 rounded-2xl shadow-2xl border border-slate-700 p-7 min-h-[65vh] flex flex-col items-center justify-center relative overflow-hidden">
          {activegame === "reaction" ? (
            <AimTrainer onRLUpdate={handleRLUpdate} />
          ) : (
            <OtherGames />
          )}
        </div>

        {/* Right column for agent telemetry and controls */}
        <div className="main-side-div gap-6">
          <div className="items-center gap-5 text-center w-full">
            <span className="text-slate-400 text-sm font-anta">
              Poziom trudności (1–10):
            </span>
            <div className="w-full items-center text-center mt-3">
              <span className="text-center bg-slate-800 px-4 py-1.5 rounded-full font-bold text-xl text-emerald-400 border border-slate-600">
                {difficulty} / 10
              </span>
            </div>
          </div>

          <div className="w-full bg-slate-800/80 border border-slate-600 rounded-xl p-4 flex flex-col gap-3 font-anta text-sm">
            <div className="flex justify-between text-slate-300">
              <span>Wytrenowane wagi:</span>
              <span className={modelLoaded ? "text-emerald-400" : "text-amber-400"}>
                {modelLoaded ? "Załadowane" : "Nowa sieć"}
              </span>
            </div>
            <div className="flex justify-between text-slate-300">
              <span>Tryb agenta:</span>
              <span className={trainMode ? "text-amber-400" : "text-blue-400"}>
                {trainMode ? "Trening online" : "Ewaluacja (ε=0)"}
              </span>
            </div>

            <button
              onClick={handleToggleMode}
              disabled={!backendOnline}
              className="mt-1 px-3 py-2 rounded-lg bg-slate-700 hover:bg-slate-600 disabled:opacity-40 text-slate-100 border border-slate-500 transition-colors cursor-pointer"
            >
              Przełącz na: {trainMode ? "Ewaluacja (ε=0)" : "Trening online"}
            </button>

            <button
              onClick={handleSaveModel}
              disabled={!backendOnline}
              className="px-3 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 text-white transition-colors cursor-pointer"
            >
              Zapisz wagi modelu
            </button>

            {saveMessage && (
              <p className="text-center text-xs text-emerald-300">{saveMessage}</p>
            )}
          </div>
        </div>
      </main>

      <footer className="flex-none min-h-[6vh] flex justify-between items-center text-base text-slate-400 bg-slate-950 px-6 py-3 border-t border-slate-800 font-anta">
        <div>
          <span>Status połączenia: </span>
          {backendOnline ? (
            <span className="text-emerald-500">● Online (FastAPI)</span>
          ) : (
            <span className="text-red-400">● Offline (uruchom backend)</span>
          )}
        </div>
        <div>
          <span>Model RL: </span>
          <span className="text-blue-400">{agentStatus}</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
