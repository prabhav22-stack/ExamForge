export interface ActivityDay {
  date: string;
  label?: string;
  count: number;
}

export interface WorkspaceOverview {
  today: string;
  exam_date: string;
  days_left: number;
  daily_target: number;
  today_count: number;
  week_count: number;
  streak_days: number;
  pyq_bank_size: number;
  qb_bank_size: number;
  fresh_ca_count: number;
  due_revision_count: number;
  bookmark_count: number;
  total_attempts: number;
  total_sessions: number;
  summary: Record<string, number>;
  routine_plan: Record<string, unknown>;
  backend_mode: string;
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
  mock_cycles: { cycle: string; count: number }[];
  qb_subjects: FilterOption[];
  qb_units_by_subject: Record<string, FilterOption[]>;
  qb_difficulties: string[];
  ca_total: number;
  ca_units: FilterOption[];
}

export interface StructuredExplanation {
  core_answer?: string;
  key_facts?: string[];
  option_breakdown?: Record<string, string>;
  memory_hook?: string;
}

export interface QuestionCard {
  question_id: string;
  exam_cycle: string;
  q_num: string;
  subject_id: string;
  subject_name: string;
  unit_id: string;
  unit_name: string;
  subtopic_id: string;
  stem_en: string;
  stem_hi: string;
  options: Record<string, string>;
  option_order: string;
  option_e_substantive: boolean;
  correct_option: string;
  explanation_text: string;
  explanation_structured: StructuredExplanation | null;
  booklet_refs: string;
  difficulty: string;
}

export interface PracticeSession {
  session_id: string;
  mode: string;
  pool: string;
  subject_filter: string;
  timed: boolean;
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
}

export interface TopicFocusRow {
  topic: string;
  name: string;
  subject: string;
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
}

export interface PerformanceFocusResponse {
  pool: string;
  level: string;
  historical_applied: boolean;
  topics: TopicFocusRow[];
  backtest: Record<string, number>;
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
  question: QuestionCard | null;
}

export interface SettingsPayload {
  backend_mode: string;
  save_status: string;
  daily_target: number;
  exam_date: string;
  shuffle_options: boolean;
  default_palette_expanded: boolean;
  stem_language: string;
}
