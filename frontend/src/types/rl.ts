export interface RLStepPayload {
  session_id: string;
  game_id: string;
  state: {
    accuracy: number;
    step_count: number;
    target_size: number;
    target_lifespan: number;
  };
  reward?: number;
}

export interface RLActionMeta {
  action_idx: number;
  action_label: string;
  epsilon: number;
  flow_reward: number;
  train_mode: boolean;
  difficulty_level: number;
}

export interface RLActionResponse {
  action: {
    difficulty_modifier_1: number;
    difficulty_modifier_2: number;
  };
  meta?: RLActionMeta;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  train_mode: boolean;
  epsilon: number;
  train_steps: number;
  memory_size: number;
  device: string;
}
