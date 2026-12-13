export interface ActivityDay {
  date: string;
  date_short?: string;
  label?: string;
  count: number;
}

export interface WorkspaceOverview {
  today: string;
  today_pretty: string;
  exam_date: string;
  exam_date_pretty: string;
  days_left: number;
  display_name: string;
  daily_target: number;
  today_count: number;
  week_count: number;
  active_days_7d: number;
  best_day_84d: number;
  streak_days: number;
  pyq_bank_size: number;
  qb_bank_size: number;
  seen_pyq_count: number;
  fresh_ca_count: number;
  due_revision_count: number;
  bookmark_count: number;
  total_attempts: number;
  total_sessions: number;
  today_subjects: { id: string; label: string }[];
  split: {
    same_day_done: number;
    mixed_done: number;
    ca_lab_done: number;
    total_done: number;
  };
  summary: Record<string, unknown>;
  routine_plan: {
    days_remaining: number;
    phase: string;
    phase_label: string;
    optimal_daily_qs: number;
    same_day_target: number;
    mixed_target: number;
  };
  mocks: {
    past_count: number;
    past_avg_last5: number | null;
    past_best: number | null;
    reconstructed_count: number;
    reconstructed_best: number | null;
  };
  recent_sessions: {
    session_id: string;
    mode: string;
    mode_label: string;
    date: string;
    correct: number;
    total_questions: number;
  }[];
  where_to_focus: { unit_id: string; unit_name: string; missed: number }[];
  trends: {
    accuracy_daily: { day: string; accuracy_pct: number; count: number }[];
    subject_scores: { subject_id: string; subject_name: string; accuracy_pct: number; count: number }[];
    pace_sessions: { session_id: string; seconds: number; accuracy_pct: number; answers: number }[];
  };
  backend_mode: string;
  save_status: string;
  active_draft: Record<string, unknown> | null;
  activity_7d: ActivityDay[];
  activity_84d: ActivityDay[];
}

export interface FilterOption {
  id: string;
  label: string;
  count: number;
}

export interface PracticeFilters {
  pyq_subjects: FilterOption[];
  pyq_units_by_subject: Record<string, FilterOption[]>;
  pyq_branches_by_subject: Record<string, string[]>;
  mock_cycles: { cycle: string; label: string; count: number }[];
  qb_subjects: FilterOption[];
  qb_units_by_subject: Record<string, FilterOption[]>;
  qb_branches_by_subject: Record<string, string[]>;
  qb_difficulties: string[];
  ca_sources: Record<string, { total: number; units: FilterOption[] }>;
  ca_themes: { rank: number; theme: string; mean_q: number; cycles_seen: number; fresh_q: number; last_checked: string }[];
  ca_events: Record<string, unknown>[];
  fact_subjects: string[];
}

export interface StructuredExplanation {
  core_answer?: string;
  key_facts?: string[];
  option_elimination?: string[];
  memory_hook?: string;
}

export interface QuestionCard {
  question_id: string;
  exam_cycle: string;
  cycle_label: string;
  q_num: string;
  subject_id: string;
  subject_name: string;
  unit_id: string;
  unit_name: string;
  subtopic_id: string;
  stem_en: string;
  stem_hi: string;
  options: Record<string, string>;
  options_hi: Record<string, string>;
  option_order: string;
  option_e_substantive: boolean;
  correct_option: string;
  explanation_text: string;
  explanation_structured: StructuredExplanation | null;
  distractor_explanation: string;
  key_takeaway: string;
  booklet_refs: string;
  booklet_label: string;
  booklet_keys: string;
  ca_source_url: string;
  ca_event_date: string;
  verified_as_of: string;
  is_72nd_ca_counterpart: boolean;
  question_format: string;
  repeat_cycle_count: number;
  repeat_cycles: string;
  wp40_verified_status: string;
  difficulty: string;
}

export interface PracticeSession {
  resume?: {
    current_index: number;
    elapsed_sec: number;
    language: "English" | "Hindi" | "Both";
    answers: Record<string, string>;
    confidence: Record<string, string>;
    struck: Record<string, string[]>;
    error_tags: Record<string, string>;
    notes: Record<string, string>;
    q_times: Record<string, number>;
    rough_work: Record<string, string>;
    highlights: Record<string, string>;
    marked: string[];
    visited: string[];
    checked: string[];
    bookmarked: string[];
  };
  session_id: string;
  mode: string;
  pool: string;
  subject_filter: string;
  timed: boolean;
  instant_feedback: boolean;
  enforce_blank_penalty: boolean;
  duration_limit_sec: number;
  started_at: string;
  questions: QuestionCard[];
}

export interface SubmitSessionResponse {
  summary: {
    session_id: string;
    total_questions: number;
    attempted: number;
    correct: number;
    wrong: number;
    skipped_e: number;
    blank_penalized: number;
    net_score: number;
    scaled_150_score: number;
  };
  results: {
    question_id: string;
    selected_option: string;
    correct_option: string;
    outcome: string;
    marks: number;
  }[];
  subject_breakdown: {
    subject_id: string;
    subject_name: string;
    total: number;
    correct: number;
    wrong: number;
    skipped: number;
    marks: number;
  }[];
}

export interface TopicFocusRow {
  topic: string;
  name: string;
  subject: string;
  subject_name: string;
  path: string[];
  total: number;
  seen: number;
  n: number;
  correct: number;
  accuracy: number | null;
  low: number | null;
  high: number | null;
  open: number;
  sure: number;
  repeated: number;
  guessed: number;
  delayed: number;
  recovered: number;
  blanks: number;
  skips: number;
  seconds: number | null;
  mean: number | null;
  tier: number;
  priority: number;
  drill_ids: string[];
  drill_options: Record<string, string[]>;
  samples: {
    question_id: string;
    stem: string;
    first_answer: string;
    latest: string;
    misses: number;
    open_mistake: boolean;
    error_tag: string;
  }[];
}

export interface PerformanceFocusResponse {
  pool: string;
  level: string;
  historical_applied: boolean;
  subjects: FilterOption[];
  branches: string[];
  headline: {
    total: number;
    seen: number;
    n: number;
    correct: number;
    accuracy: number | null;
    open: number;
    sure: number;
    repeated: number;
    guessed: number;
    delayed: number;
    recovered: number;
    blanks: number;
    skips: number;
  };
  missing_label_count: number;
  unassigned_seen_count: number;
  topics: TopicFocusRow[];
  backtest: {
    days: number;
    focus_n: number;
    focus_wrong: number;
    other_n: number;
    other_wrong: number;
  };
  sessions: Record<string, unknown>[];
}

export interface VaultItem {
  question_id: string;
  bookmarked: boolean;
  personal_note: string;
  error_tag: string;
  review_stage: number;
  next_review_date: string;
  last_outcome: string;
  updated_at: string;
  ca_update_note: string;
  is_ca_update_hook: boolean;
  question: QuestionCard | null;
}

export interface SettingsPayload {
  backend_mode: string;
  is_postgres: boolean;
  pg_version: number | null;
  pg_error: string | null;
  save_status: string;
  last_sync_at: string;
  sessions_count: number;
  attempts_count: number;
  daily_target: number;
  recommended_daily_qs: number;
  opt_pacing: {
    unique_solved: number;
    total_bank: number;
    pct_cleared: number;
    days_remaining: number;
    due_review_count: number;
    recommended_daily_qs: number;
  };
  exam_date: string;
  default_unseen_first: boolean;
  default_blank_penalty: boolean;
  default_palette_expanded: boolean;
  shuffle_options: boolean;
  today_subjects: string[];
  available_subjects: { id: string; label: string }[];
  display_name: string;
  font_scale: string;
  stem_language: string;
  reading_appearance: string;
  exam_density: string;
  shortcuts: boolean;
  practice_pace: boolean;
  focus_mode: boolean;
  ai_deep_model: string;
  ai_fast_model: string;
  ai_usage_today: number;
  gemini_connected: boolean;
  bank_quality: Record<string, unknown> | null;
  classification_overrides_count: number;
}
