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

export type PoolCount = [subject: string, branch: string, unit: string, cycleOrDifficulty: string, total: number, watchlist: number];

export interface PracticeFilters {
  pyq_counts?: PoolCount[];
  qb_counts?: PoolCount[];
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
  explanation_source?: string;
  has_verified_explanation?: boolean;
}

export interface PracticeSession {
  plan_matches?: number;
  plan_repeats?: number;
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
    prior_miss?: boolean;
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

export interface BehavioralClusterRow {
  cluster_id: string;
  label: string;
  count: number;
  marks_lost: number;
  question_ids: string[];
  recommended_fix: string;
}

export interface MarkEvRow {
  tier: string;
  attempted: number;
  correct: number;
  wrong: number;
  accuracy: number;
  expected_mark_yield: number;
  breakeven_accuracy: number;
  should_skip_e: boolean;
  net_gain_vs_skip_e: number;
}

export interface SavedFlashcard {
  card_id: string;
  card_type?: string;
  front: string;
  back: string;
  tags?: string[];
  source_question_id?: string;
  unit_id?: string;
  review_stage?: number;
  next_review_date?: string;
}

export interface ScheduledRetest {
  retest_id: string;
  topic_label: string;
  unit_id?: string;
  question_ids: string[];
  scheduled_for: string;
  status: string;
  source?: string;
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

export type TutorMode =
  | "Auto"
  | "Assess"
  | "Notes"
  | "Test"
  | "Teach back"
  | "Flashcards"
  | "Research"
  | "My progress";

export type TutorBankSource = "QB" | "PYQ" | "Both";

export type TutorLanguage = "en" | "hi" | "both";

export type BlueprintAttemptStatus =
  | "ALL"
  | "UNSEEN"
  | "WRONG"
  | "CONFIDENT_ERROR"
  | "LUCKY_GUESS"
  | "BOOKMARKED"
  | "DUE";

export interface BlueprintSubjectSlice {
  subject_id: string;
  subject_name: string;
  count: number;
  branch_ids?: string[];
  unit_ids?: string[];
  subtopic_ids?: string[];
}

export interface TestBlueprint {
  blueprint_id: string;
  title: string;
  total_count: number;
  requested_count: number;
  available_pool_size: number;
  source: TutorBankSource;
  exam_cycles: string[];
  attempt_status: BlueprintAttemptStatus;
  include_ca_links: boolean;
  timed: boolean;
  duration_min: number;
  negative_marking: boolean;
  slices: BlueprintSubjectSlice[];
  candidate_ids: string[];
  locked_ids: string[];
  warnings: string[];
}

export interface SprintStep {
  step_id: string;
  kind: "READ_NOTES" | "DRILL" | "TEACH_BACK" | "REVIEW";
  title: string;
  duration_min: number;
  prompt_or_ids: string[] | string;
  done?: boolean;
}

export interface StudySprintPlan {
  sprint_id: string;
  title: string;
  total_minutes: number;
  steps: SprintStep[];
}

export interface ComparisonMatrixRow {
  aspect: string;
  cells: string[];
  exam_trap?: string;
}

export interface ComparisonMatrix {
  title: string;
  columns: string[];
  rows: ComparisonMatrixRow[];
}

export interface ChronologicalTimelineEvent {
  date: string;
  title: string;
  detail: string;
  ca_link_qid?: string;
}

export interface ChronologicalTimeline {
  title: string;
  events: ChronologicalTimelineEvent[];
}

export interface TeachBackState {
  topic: string;
  turn: number;
  score_pct: number;
  mastery_level: 0 | 1 | 2 | 3;
  covered_concepts: string[];
  missing_concepts: string[];
  misconceptions: string[];
  mastery_achieved: boolean;
  next_prompt: string;
  booklet_refs?: string[];
  pyq_traps?: string[];
}

export type AgenticActionType =
  | "VAULT_ADD"
  | "SCHEDULE_RETEST"
  | "EXPORT_APKG"
  | "UPDATE_PREFS"
  | "SAVE_FLASHCARDS";

export interface AgenticActionProposal {
  action_id: string;
  type: AgenticActionType;
  label: string;
  summary: string;
  payload: Record<string, unknown>;
  status?: "pending" | "applied" | "dismissed";
}

export interface AgenticActionResult {
  action_id: string;
  type: AgenticActionType;
  ok: boolean;
  message: string;
  data?: Record<string, unknown>;
}

export interface TutorTelemetry {
  request_id?: string;
  intent?: string;
  latency_ms?: number;
  llm_calls?: number;
  models_tried?: string[];
  fallback_used?: boolean;
  fallback_reason?: string;
  rag_chunks_used?: number;
  cache_hit?: boolean;
}

export interface TutorItemSummary {
  id: string;
  source: string;
  stem: string;
  unit: string;
}

export interface TutorCard {
  card_id?: string;
  card_type?: string;
  front: string;
  back: string;
  tags?: string[];
}

export interface TutorSourceLink {
  excerpt?: string;
  title: string;
  url: string;
}

export interface AssessmentEvidence {
  seen: number;
  n: number;
  correct: number;
  low: number | null;
  high: number | null;
  seconds: number | null;
  open: number;
  repeated: number;
  guessed: number;
  sure: number;
  skips: number;
  blanks: number;
  recovered: number;
}

export interface AssessmentReport {
  cycles: string[];
  focus: (AssessmentEvidence & {
    topic: string;
    unit: string;
    appearances: number | null;
    historyLevel: string;
    practice: string[];
  })[];
  stats: AssessmentEvidence;
  ids: string[];
  answer: string;
  scope: string;
  groups: (AssessmentEvidence & { topic: string; action: string })[];
  available: number;
  by_source: Record<string, AssessmentEvidence>;
  retests: number;
  planned: number;
  timing: Record<string, { median: number | null; n: number }>;
  confidence: Record<string, { correct: number; n: number }>;
  subjects: Record<string, AssessmentEvidence>;
}

export interface GuideResponse {
  assessment?: AssessmentReport;
  diagnostic?: boolean;
  start_now?: boolean;
  answer: string;
  kind: string;
  limit?: number;
  items: TutorItemSummary[];
  cards?: TutorCard[];
  sources?: TutorSourceLink[];
  blueprint?: TestBlueprint;
  sprint?: StudySprintPlan;
  matrix?: ComparisonMatrix;
  timeline?: ChronologicalTimeline;
  teach_back?: TeachBackState;
  actions?: AgenticActionProposal[];
  telemetry?: TutorTelemetry;
  language?: TutorLanguage;
}

export interface GuideRequestPayload {
  question: string;
  context: string;
  mode: TutorMode | string;
  source: TutorBankSource | string;
  language?: TutorLanguage;
  teach_back_state?: TeachBackState;
  session_id?: string;
  question_id?: string;
}

export type GuideStreamEvent =
  | { type: "status"; data: { message: string } }
  | { type: "token"; data: { text: string } }
  | { type: "blueprint"; data: TestBlueprint }
  | { type: "sprint"; data: StudySprintPlan }
  | { type: "matrix"; data: ComparisonMatrix }
  | { type: "timeline"; data: ChronologicalTimeline }
  | { type: "cards"; data: TutorCard[] }
  | { type: "items"; data: { items: TutorItemSummary[]; limit?: number; diagnostic?: boolean; start_now?: boolean } }
  | { type: "assessment"; data: AssessmentReport }
  | { type: "teach_back"; data: TeachBackState }
  | { type: "action"; data: AgenticActionProposal }
  | { type: "sources"; data: TutorSourceLink[] }
  | { type: "done"; data: GuideResponse }
  | { type: "error"; data: { message: string } };
