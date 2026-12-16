"use client";

import { useState } from "react";
import { CheckCircle2, Circle, Clock, Play } from "lucide-react";
import type { SprintStep, StudySprintPlan, TutorMode } from "@/lib/types";

const STEP_KIND_LABEL: Record<SprintStep["kind"], string> = {
  READ_NOTES: "Notes",
  DRILL: "Drill",
  TEACH_BACK: "Teach back",
  REVIEW: "Review",
};

export function StudySprintCard({
  sprint,
  busy = false,
  onLaunchIds,
  onRunStepPrompt,
}: {
  sprint: StudySprintPlan;
  busy?: boolean;
  onLaunchIds: (ids: string[]) => void;
  onRunStepPrompt: (prompt: string, mode: TutorMode) => void;
}) {
  const [completed, setCompleted] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(sprint.steps.filter((s) => s.done).map((s) => [s.step_id, true]))
  );

  const doneCount = sprint.steps.filter((s) => completed[s.step_id]).length;
  const pct = sprint.steps.length ? Math.round((doneCount / sprint.steps.length) * 100) : 0;

  const toggleDone = (stepId: string) => {
    setCompleted((prev) => ({ ...prev, [stepId]: !prev[stepId] }));
  };

  const runStep = (step: SprintStep) => {
    setCompleted((prev) => ({ ...prev, [step.step_id]: true }));
    if (Array.isArray(step.prompt_or_ids)) {
      if (step.prompt_or_ids.length > 0) {
        onLaunchIds(step.prompt_or_ids);
      }
      return;
    }
    const modeMap: Record<SprintStep["kind"], TutorMode> = {
      READ_NOTES: "Notes",
      DRILL: "Test",
      TEACH_BACK: "Teach back",
      REVIEW: "Notes",
    };
    onRunStepPrompt(String(step.prompt_or_ids || step.title), modeMap[step.kind] || "Auto");
  };

  return (
    <section className="ef-metric-card space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--st-primary-color)] inline-flex items-center gap-1.5">
            <Clock size={13} /> Guided Study Sprint · {sprint.total_minutes} min
          </div>
          <h3 className="text-base font-bold mt-0.5">{sprint.title}</h3>
        </div>
        <span className="text-xs font-mono text-[var(--ef-muted)]">
          {doneCount}/{sprint.steps.length} steps ({pct}%)
        </span>
      </div>

      <div className="w-full h-1.5 rounded-full bg-[var(--ef-line)] overflow-hidden">
        <div
          className="h-full bg-[var(--st-primary-color)] transition-all"
          style={{ width: `${pct}%` }}
        />
      </div>

      <div className="space-y-2">
        {sprint.steps.map((step, idx) => {
          const isDone = Boolean(completed[step.step_id]);
          const hasIds = Array.isArray(step.prompt_or_ids) && step.prompt_or_ids.length > 0;
          const canRun = hasIds || (typeof step.prompt_or_ids === "string" && step.prompt_or_ids.trim().length > 0);
          return (
            <div
              key={step.step_id || idx}
              className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-xs transition-colors ${
                isDone
                  ? "border-emerald-500/40 bg-emerald-500/10"
                  : "border-[var(--ef-line)] bg-[var(--ef-panel)]"
              }`}
            >
              <button
                type="button"
                onClick={() => toggleDone(step.step_id)}
                className="flex items-center gap-2 text-left flex-1 min-w-[180px]"
              >
                {isDone ? (
                  <CheckCircle2 size={16} className="text-emerald-400 shrink-0" />
                ) : (
                  <Circle size={16} className="text-[var(--ef-muted)] shrink-0" />
                )}
                <div>
                  <div className="font-semibold">
                    {idx + 1}. {step.title}
                  </div>
                  <div className="text-[var(--ef-muted)]">
                    {STEP_KIND_LABEL[step.kind] || step.kind} · {step.duration_min} min
                    {hasIds && ` · ${(step.prompt_or_ids as string[]).length} questions`}
                  </div>
                </div>
              </button>
              {canRun && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runStep(step)}
                  className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
                >
                  <Play size={12} /> {hasIds ? "Start drill" : "Run step"}
                </button>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
