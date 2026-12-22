export type Verdict = "APPROVE" | "REVIEW" | "BLOCK";

export interface TransactionSummary {
  id: number;
  created_at: string;
  verdict: string;
  score: number;
  threshold: number;
  amount: number;
  type: string;
  name_orig: string;
  monitor_flagged: boolean;
  model_version: string;
  model_sha256: string;
  tx_hash: string;
  case_id: number | null;
}

export interface TransactionDecision {
  transaction_id: number;
  decision: Verdict;
  score: number;
  threshold: number;
  review_threshold: number;
  decision_model: string;
  model_version: string;
  model_sha256: string;
  artifact_sha256: Record<string, string>;
  scores: Record<string, number>;
  thresholds: Record<string, number>;
  monitor_flagged: boolean;
  reasons: string[];
  case_id: number | null;
  ledger_block_index: number | null;
  tx_hash: string;
  created_at: string;
  replayed: boolean;
}

export interface CaseSummary {
  id: number;
  transaction_id: number;
  status: string;
  verdict: string;
  score: number;
  amount: number;
  type: string;
  name_orig: string;
  created_at: string;
  resolved_at: string | null;
  feedback: Record<string, unknown> | null;
}

export interface ShapItem {
  feature: string;
  value: number;
  contribution: number;
}

export interface ShapExplanation {
  method: string;
  available: boolean;
  space?: string;
  base_value: number;
  contributions: ShapItem[];
  reason?: string;
}

export interface CaseDetail extends CaseSummary {
  transaction: Record<string, unknown>;
  decision: {
    id?: number;
    verdict?: string;
    score?: number;
    threshold?: number;
    reasons?: string[];
  };
  shap: ShapExplanation;
  ledger_block_index?: number | null;
}

export interface CopilotOutput {
  summary?: string;
  key_risk_factors?: string[];
  suggested_questions?: string[];
  draft_sar_narrative?: string;
  raw_output?: string;
}

export interface CopilotLayers {
  sanitise?: {
    applied?: boolean;
    changed?: boolean;
    truncated?: boolean;
    removed_control_chars?: number;
  };
  detector?: {
    applied?: boolean;
    flagged?: boolean;
    rule_hits?: string[];
    classifier_score?: number;
    reasons?: string[];
  };
  isolation?: { applied?: boolean };
  output_validation?: {
    applied?: boolean;
    ok?: boolean;
    violations?: string[];
  };
  fallback?: { applied?: boolean; used?: boolean };
  provider_error?: string;
}

export interface CopilotAdvisory {
  advisory: boolean;
  recommended_action: string;
  recommendation_source: string;
  memo_flagged: boolean;
  defences: Record<string, boolean>;
  layers: CopilotLayers;
  provider: string | null;
  model: string | null;
  case_id?: number;
  note?: string;
  output: CopilotOutput;
}

export interface InjectionLabResponse {
  case_id: number;
  defences_mode: "on" | "off";
  memo: string;
  advisory: CopilotAdvisory;
}

export interface LedgerBlock {
  id: number;
  index: number;
  tx_hash: string;
  decision: string;
  model_version: string;
  model_sha256: string;
  timestamp: string;
  prev_hash: string;
  block_hash: string;
  signature: string;
}

export interface LedgerList {
  blocks: LedgerBlock[];
  total: number;
}

export interface VerifyResult {
  valid: boolean;
  blocks_checked: number;
  blocks_total: number;
  first_broken: Record<string, unknown> | null;
  head_hash?: string | null;
  public_key_hex?: string | null;
}

export interface TamperResult {
  copied_chain: boolean;
  tampered_index: number;
  mutation: string;
  verification: VerifyResult;
  stored_chain_modified: boolean;
  note?: string;
}

export interface AuthMe {
  role: string;
  key_prefix: string;
  rate_limit_per_min: number;
}

export interface AttackStage {
  evasions: number;
  detected_before: number;
  asr_detected: number;
  monitor_flagged_samples: number;
}

export interface AttackPoint {
  x: number;
  queries_per_sample: number;
  queries_per_sample_monitored?: number;
  off: AttackStage;
  on: AttackStage;
}

export interface AttackLabResult {
  attack_type: string;
  generated_at: string;
  samples: number;
  rows_available: number;
  detected_before: number;
  elapsed_seconds: number;
  x_label: string;
  points: AttackPoint[];
  headline: AttackPoint | null;
  definitions: Record<string, string>;
  monitor_config: Record<string, unknown>;
  fusion_rule: string;
  evaluation_path: string;
}

export interface BaselineDetector {
  name: string;
  kind?: string;
  threshold?: Record<string, unknown> | number;
  test: Record<string, unknown>;
  description?: Record<string, unknown>;
}

export interface ModelCards {
  generated_at: string;
  results_dir: string;
  files_present: Record<string, boolean>;
  baseline?: {
    generated_at?: string;
    git_commit?: string;
    dataset?: Record<string, unknown>;
    cost_model?: Record<string, unknown>;
    thresholds?: Record<string, unknown>;
    detectors: BaselineDetector[];
  };
  attacks?: {
    meta?: Record<string, unknown>;
    thresholds?: Record<string, unknown>;
    points: Array<Record<string, unknown>>;
  };
  defence?: {
    generated_at?: string;
    before?: Record<string, unknown>;
    after?: Record<string, unknown>;
    config?: Record<string, unknown>;
  };
}
