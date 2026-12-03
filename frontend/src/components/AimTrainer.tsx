import { useState, useRef, useEffect } from "react";
import type { RLStepPayload } from "../types/rl";
import { sendStepToAPI } from "../api/rlClient";

type GameState = "waiting" | "playing" | "finished";

export interface RLTelemetryUpdate {
  difficultyLevel: number;
  agentStatus: string;
  isOnline: boolean;
  lastReward?: number;
  epsilon?: number;
}

interface AimTrainerProps {
  onRLUpdate?: (update: RLTelemetryUpdate) => void;
}

const INIT_TARGET_SIZE = 50;
const INIT_TARGET_LIFESPAN = 1200;
const BATCH_SIZE = 5;
const ACCURACY_WINDOW_SIZE = 15;

function getRandomTargetPosition() {

  return {
    x: 4 + Math.random() * 92,
    y: 4 + Math.random() * 92,
  };
}

export default function AimTrainer({ onRLUpdate }: AimTrainerProps) {
  const [gameState, setGameState] = useState<GameState>("waiting");
  const [score, setScore] = useState({ hits: 0, misses: 0 });
  const [windowAccuracy, setWindowAccuracy] = useState(0);
  const [targetPos, setTargetPos] = useState({ x: 50, y: 50 });

  const [targetSize, setTargetSize] = useState(INIT_TARGET_SIZE);
  const [targetLifespan, setTargetLifespan] = useState(INIT_TARGET_LIFESPAN);

  const sessionIdRef = useRef<string>("");
  const isPlayingRef = useRef(false);
  const timerRef = useRef<number | null>(null);
  const scoreRef = useRef({ hits: 0, misses: 0 });
  const recentShotsRef = useRef<number[]>([]);
  const targetSizeRef = useRef(INIT_TARGET_SIZE);
  const targetLifespanRef = useRef(INIT_TARGET_LIFESPAN);

  const clearTargetTimer = () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  const processRLStep = async (
    currentWindowAccuracy: number,
    totalShots: number,
  ) => {
    const payload: RLStepPayload = {
      session_id: sessionIdRef.current,
      game_id: "aim_trainer",
      state: {
        accuracy: currentWindowAccuracy,
        step_count: totalShots,
        target_size: targetSizeRef.current,
        target_lifespan: targetLifespanRef.current,
      },
    };

    const response = await sendStepToAPI(payload);

    if (!response) {
      onRLUpdate?.({
        difficultyLevel: Math.max(
          1,
          Math.min(
            10,
            Math.round(
              1 +
                (1 -
                  (0.5 * ((targetSizeRef.current - 20) / 100) +
                    0.5 * ((targetLifespanRef.current - 400) / 1600))) *
                  9,
            ),
          ),
        ),
        agentStatus: "Brak odpowiedzi z backendu FastAPI",
        isOnline: false,
      });
      return;
    }

    const newSize = Math.max(
      20,
      Math.min(
        120,
        Math.round(targetSizeRef.current * response.action.difficulty_modifier_1),
      ),
    );
    const newLifespan = Math.max(
      400,
      Math.min(
        2000,
        Math.round(
          targetLifespanRef.current * response.action.difficulty_modifier_2,
        ),
      ),
    );

    targetSizeRef.current = newSize;
    targetLifespanRef.current = newLifespan;
    setTargetSize(newSize);
    setTargetLifespan(newLifespan);

    const meta = response.meta;
    if (meta) {
      onRLUpdate?.({
        difficultyLevel: meta.difficulty_level,
        agentStatus: `${meta.action_label} | Nagroda Flow: ${meta.flow_reward >= 0 ? "+" : ""}${meta.flow_reward.toFixed(2)} | ε=${meta.epsilon.toFixed(2)}`,
        isOnline: true,
        lastReward: meta.flow_reward,
        epsilon: meta.epsilon,
      });
    }
  };

  const spawnTarget = () => {
    if (!isPlayingRef.current) return;

    setTargetPos(getRandomTargetPosition());

    clearTargetTimer();

    
    timerRef.current = window.setTimeout(() => {
      recordShot(false);
    }, targetLifespanRef.current);
  };

  const recordShot = (isHit: boolean) => {
    if (!isPlayingRef.current) return;

    const updatedScore = {
      hits: scoreRef.current.hits + (isHit ? 1 : 0),
      misses: scoreRef.current.misses + (isHit ? 0 : 1),
    };
    scoreRef.current = updatedScore;
    setScore(updatedScore);

    // Okno kroczące ostatnich 15 strzałów do obliczania aktualnej celności dla RL
    recentShotsRef.current.push(isHit ? 1 : 0);
    if (recentShotsRef.current.length > ACCURACY_WINDOW_SIZE) {
      recentShotsRef.current.shift();
    }
    const recentHits = recentShotsRef.current.reduce((acc, v) => acc + v, 0);
    const rollingAcc = recentHits / recentShotsRef.current.length;
    setWindowAccuracy(Math.round(rollingAcc * 100));

    const totalShots = updatedScore.hits + updatedScore.misses;
    if (totalShots > 0 && totalShots % BATCH_SIZE === 0) {
      void processRLStep(rollingAcc, totalShots);
    }

    spawnTarget();
  };

  const startGame = () => {
    sessionIdRef.current = crypto.randomUUID();
    scoreRef.current = { hits: 0, misses: 0 };
    recentShotsRef.current = [];
    targetSizeRef.current = INIT_TARGET_SIZE;
    targetLifespanRef.current = INIT_TARGET_LIFESPAN;

    setScore({ hits: 0, misses: 0 });
    setWindowAccuracy(0);
    setTargetSize(INIT_TARGET_SIZE);
    setTargetLifespan(INIT_TARGET_LIFESPAN);
    setGameState("playing");
    isPlayingRef.current = true;

    onRLUpdate?.({
      difficultyLevel: 6,
      agentStatus: "Sesja aktywna – zbieranie pierwszych 5 strzałów...",
      isOnline: true,
    });

    spawnTarget();
  };

  const stopGame = () => {
    isPlayingRef.current = false;
    setGameState("finished");
    clearTargetTimer();
  };

  const handleHit = (e: React.MouseEvent) => {
    e.stopPropagation();
    recordShot(true);
  };

  const handleBackgroundClick = () => {
    if (gameState === "playing" && isPlayingRef.current) {
      recordShot(false);
    }
  };

  useEffect(() => {
    return () => clearTargetTimer();
  }, []);

  const total = score.hits + score.misses;
  const sessionAccuracy = total > 0 ? Math.round((score.hits / total) * 100) : 0;

  return (
    <div className="w-full flex flex-col items-center">
      <div className="flex justify-between w-full max-w-2xl mb-4 text-slate-300 font-anta">
        <h2 className="text-2xl font-bold">Trening celności</h2>
        {gameState === "playing" && (
          <div className="flex flex-col items-end gap-2 text-lg">
            <div className="flex gap-4 text-base">
              <span className="text-green-400">Trafienia: {score.hits}</span>
              <span className="text-red-400">Pudła: {score.misses}</span>
              <span className="text-blue-400">Sesja: {sessionAccuracy}%</span>
              <span className="text-emerald-400">
                Okno ({ACCURACY_WINDOW_SIZE}): {windowAccuracy}%
              </span>
            </div>
            {/* Diagnoza parametrów DDA */}
            <div className="flex gap-4 text-sm text-yellow-400 bg-slate-800 px-3 py-1 rounded border border-yellow-700/50">
              <span>Rozmiar: {targetSize}px</span>
              <span>Czas: {targetLifespan}ms</span>
            </div>
          </div>
        )}
      </div>

      {/* Div gry (Plansza) */}
      <div
        onClick={handleBackgroundClick}
        className="w-full max-w-2xl h-96 bg-slate-700 rounded-lg border-2 border-slate-500 relative overflow-hidden cursor-crosshair shadow-inner"
      >
        {gameState === "waiting" && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-800/80 z-10">
            <button
              onClick={startGame}
              className="px-6 py-3 bg-blue-600 hover:bg-blue-500 text-white text-xl font-bold rounded-lg transition-colors font-anta cursor-pointer"
            >
              Rozpocznij test
            </button>
          </div>
        )}

        {/* Cel - kółko */}
        {gameState === "playing" && (
          <button
            onClick={handleHit}
            style={{
              position: "absolute",
              left: `calc(${targetPos.x}% - ${(targetPos.x / 100) * targetSize}px)`,
              top: `calc(${targetPos.y}% - ${(targetPos.y / 100) * targetSize}px)`,
              width: `${targetSize}px`,
              height: `${targetSize}px`,
            }}
            className="bg-red-500 rounded-full hover:bg-red-400 transition-colors shadow-lg active:scale-95 cursor-crosshair"
          />
        )}

        {/* Ekran końcowy */}
        {gameState === "finished" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-800/90 text-slate-200 font-anta z-10">
            <h3 className="text-3xl mb-2 font-bold">Koniec</h3>
            <p className="text-xl">Ostateczna celność: {sessionAccuracy}%</p>
            <p className="text-sm text-slate-400 mt-1">
              Końcowe parametry: {targetSize}px / {targetLifespan}ms
            </p>
            <button
              onClick={startGame}
              className="mt-6 px-6 py-2 bg-blue-600 hover:bg-blue-500 text-white rounded-lg cursor-pointer"
            >
              Zagraj ponownie
            </button>
          </div>
        )}
      </div>

      {gameState === "playing" && (
        <button
          onClick={stopGame}
          className="mt-4 text-sm text-slate-500 hover:text-slate-400 underline font-anta cursor-pointer"
        >
          Zakończ rozgrywkę
        </button>
      )}
    </div>
  );
}
