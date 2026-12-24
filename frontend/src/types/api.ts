export type DecodingMethod = "greedy" | "beam_search";

export interface HealthResponse {
  status: string;
  model_status: string;
  model_loaded: boolean;
  device: string;
  model_version: string | null;
  operational_languages: string[];
  missing_artifacts: string[];
  details?: Record<string, unknown>;
}

export interface LanguageEvalMetrics {
  code: string;
  name: string;
  native_name: string;
  script: string;
  evaluated_samples: number;
  total_test_samples: number;
  validation_loss: number;
  test_loss: number;
  cer: number;
  exact_match_accuracy: number;
  word_accuracy: number;
  avg_inference_ms: number;
  sample_predictions: Array<{
    source: string;
    reference: string;
    prediction: string;
    exact_match: boolean;
  }>;
}

export interface LanguageEntry {
  code: string;
  name: string;
  native_name: string;
  script: string;
  aksharantar_key: string;
  sample_roman: string;
  sample_output?: string;
  dataset_available: boolean;
  raw_counts?: { train: number; validation: number; test: number };
  processed_counts?: { train: number; validation: number; test: number };
  trained: boolean;
  operational: boolean;
  status: string;
  evaluation: LanguageEvalMetrics | null;
}

export interface LanguagesResponse {
  model_status: string;
  total_languages: number;
  operational_count: number;
  languages: LanguageEntry[];
}

export interface TransliterateResponse {
  input: string;
  target_language: string;
  target_language_name: string;
  native_script: string;
  output: string;
  inference_time_ms: number;
  model_version: string;
  decoding: DecodingMethod;
  beam_width: number;
}

export interface ModelInfoResponse {
  model_status: string;
  model_loaded: boolean;
  device: string;
  version: string | null;
  architecture: string;
  parameter_count: number;
  trainable_parameter_count: number;
  vocab_size: number;
  transformer_config: Record<string, number | boolean>;
  training_config: Record<string, number | string | boolean>;
  manifest: Record<string, unknown>;
  missing_artifacts: string[];
  load_error?: string | null;
}

export interface TrainingEpochRecord {
  epoch: number;
  train_loss: number;
  val_loss: number;
  learning_rate: number;
  epoch_seconds: number;
  total_elapsed_seconds: number;
  top_sampled_languages: Record<string, number>;
  is_best: boolean;
}

export interface EvaluationResponse {
  model_status: string;
  available: boolean;
  version?: string;
  generated_at?: string;
  training_history: TrainingEpochRecord[];
  evaluation: {
    decoding_method: string;
    languages_evaluated: number;
    total_evaluated_samples: number;
    overall_validation_loss: number;
    overall_test_loss: number;
    overall_cer: number;
    overall_exact_match_accuracy: number;
    overall_word_accuracy: number;
    overall_avg_inference_ms: number;
    per_language: Record<string, LanguageEvalMetrics>;
  } | null;
}

export interface AttentionResponse {
  input: string;
  target_language: string;
  target_language_name: string;
  output: string;
  decoding: DecodingMethod;
  inference_time_ms: number;
  source_tokens: string[];
  target_input_tokens: string[];
  target_output_tokens: string[];
  num_encoder_layers: number;
  num_decoder_layers: number;
  num_heads: number;
  d_model: number;
  encoder_attentions: number[][][][];
  decoder_self_attentions: number[][][][];
  decoder_cross_attentions: number[][][][];
  encoder_embedding_norms: number[];
  encoder_output_norms: number[];
  encoder_embeddings_preview: number[][];
  positional_encoding_preview: number[][];
  causal_mask: boolean[][];
  step_trace: Array<{
    step: number;
    token: string;
    probability: number;
    top_candidates: Array<{ token: string; probability: number }>;
  }>;
  beam_candidates: Array<{
    rank: number;
    score: number;
    text: string;
    tokens: string[];
  }>;
}

export interface HistoryItem {
  id: number;
  input_text: string;
  target_language: string;
  target_language_name: string;
  output_text: string;
  decoding: string;
  beam_width: number;
  inference_time_ms: number;
  model_version: string;
  created_at: string;
}

export interface AppSettings {
  default_language: string;
  default_decoding: DecodingMethod;
  default_beam_width: number;
}
