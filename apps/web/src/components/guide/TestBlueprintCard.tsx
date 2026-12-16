"use client";

import { useState } from "react";
import { Play, Plus, RefreshCw, SlidersHorizontal, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type {
  BlueprintAttemptStatus,
  BlueprintSubjectSlice,
  TestBlueprint,
  TutorBankSource,
} from "@/lib/types";

const ATTEMPT_STATUS_OPTIONS: { value: BlueprintAttemptStatus; label: string }[] = [
  { value: "ALL", label: "All questions" },
  { value: "UNSEEN", label: "Unseen only" },
  { value: "WRONG", label: "Past mistakes" },
  { value: "CONFIDENT_ERROR", label: "Confident errors" },
  { value: "LUCKY_GUESS", label: "Lucky guesses" },
  { value: "BOOKMARKED", label: "Bookmarked" },
  { value: "DUE", label: "Due for revision" },
];

export function TestBlueprintCard({
  blueprint,
  busy = false,
  availableSubjects = [],
  onUpdate,
  onLaunch,
}: {
  blueprint: TestBlueprint;
  busy?: boolean;
  availableSubjects?: { id: string; label: string }[];
  onUpdate: (next: TestBlueprint) => void;
  onLaunch: (
    ids: string[],
    options: { timed: boolean; durationMinutes?: number; negativeMarking: boolean }
  ) => void;
}) {
  const [draft, setDraft] = useState<TestBlueprint>(blueprint);
  const [dirty, setDirty] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [rebuildError, setRebuildError] = useState("");
  const [addSubjectId, setAddSubjectId] = useState("");

  const updateDraft = (updater: (prev: TestBlueprint) => TestBlueprint) => {
    setDraft((prev) => updater(prev));
    setDirty(true);
    setRebuildError("");
  };

  const applyTotalCount = (nextTotalRaw: number) => {
    const nextTotal = Math.max(1, Math.min(150, Math.round(nextTotalRaw) || 1));
    updateDraft((prev) => {
      const slices = prev.slices.length ? [...prev.slices] : [];
      if (slices.length === 1) {
        slices[0] = { ...slices[0], count: nextTotal };
      } else if (slices.length > 1) {
        const currentSum = slices.reduce((acc, s) => acc + Math.max(1, s.count), 0) || slices.length;
        let allocated = 0;
        const scaled = slices.map((s, idx) => {
          if (idx === slices.length - 1) {
            return { ...s, count: Math.max(1, nextTotal - allocated) };
          }
          const c = Math.max(1, Math.round((s.count / currentSum) * nextTotal));
          allocated += c;
          return { ...s, count: c };
        });
        return {
          ...prev,
          total_count: nextTotal,
          requested_count: nextTotal,
          duration_min: prev.timed ? Math.max(1, Math.ceil((nextTotal * 48) / 60)) : prev.duration_min,
          slices: scaled,
        };
      }
      return {
        ...prev,
        total_count: nextTotal,
        requested_count: nextTotal,
        duration_min: prev.timed ? Math.max(1, Math.ceil((nextTotal * 48) / 60)) : prev.duration_min,
        slices,
      };
    });
  };

  const updateSliceCount = (index: number, rawVal: number) => {
    const val = Math.max(1, Math.min(150, Math.round(rawVal) || 1));
    updateDraft((prev) => {
      const nextSlices = prev.slices.map((s, i) => (i === index ? { ...s, count: val } : s));
      const sum = Math.min(150, nextSlices.reduce((acc, s) => acc + s.count, 0));
      return {
        ...prev,
        slices: nextSlices,
        total_count: sum,
        requested_count: sum,
        duration_min: prev.timed ? Math.max(1, Math.ceil((sum * 48) / 60)) : prev.duration_min,
      };
    });
  };

  const removeSlice = (index: number) => {
    updateDraft((prev) => {
      if (prev.slices.length <= 1) return prev;
      const nextSlices = prev.slices.filter((_, i) => i !== index);
      const sum = Math.max(1, Math.min(150, nextSlices.reduce((acc, s) => acc + s.count, 0)));
      return {
        ...prev,
        slices: nextSlices,
        total_count: sum,
        requested_count: sum,
      };
    });
  };

  const handleAddSlice = () => {
    if (!addSubjectId) return;
    const subj = availableSubjects.find((s) => s.id === addSubjectId);
    if (!subj) return;
    updateDraft((prev) => {
      const nextSlice: BlueprintSubjectSlice = {
        subject_id: subj.id,
        subject_name: subj.label,
        count: 10,
        branch_ids: [],
        unit_ids: [],
        subtopic_ids: [],
      };
      const nextSlices = [...prev.slices, nextSlice];
      const sum = Math.min(150, nextSlices.reduce((acc, s) => acc + s.count, 0));
      return {
        ...prev,
        slices: nextSlices,
        total_count: sum,
        requested_count: sum,
      };
    });
    setAddSubjectId("");
  };

  const handleRebuild = async () => {
    setRebuilding(true);
    setRebuildError("");
    try {
      const rebuilt = await api.rebuildTestBlueprint(draft);
      setDraft(rebuilt);
      setDirty(false);
      onUpdate(rebuilt);
    } catch (e) {
      setRebuildError(e instanceof Error ? e.message : "Could not rebuild custom test mix.");
    } finally {
      setRebuilding(false);
    }
  };

  const unusedSubjects = availableSubjects.filter(
    (s) => !draft.slices.some((sl) => sl.subject_id === s.id)
  );
  const effectiveCandidateIds = draft.candidate_ids || [];

  return (
    <section className="ef-metric-card space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--st-primary-color)] inline-flex items-center gap-1.5">
            <SlidersHorizontal size={13} /> Custom Test Blueprint
          </div>
          <h3 className="text-base font-bold mt-0.5">{draft.title || "Custom Practice Mix"}</h3>
          <p className="text-xs text-[var(--ef-muted)]">
            {effectiveCandidateIds.length} ready · Pool size {draft.available_pool_size} ·{" "}
            {draft.timed ? `${draft.duration_min} min timed` : "Untimed"}
          </p>
        </div>
        <button
          type="button"
          className="ef-btn-primary text-sm inline-flex items-center gap-1.5"
          disabled={busy || rebuilding || effectiveCandidateIds.length === 0 || dirty}
          title={dirty ? "Click Rebuild Mix to apply your edits first" : undefined}
          onClick={() =>
            onLaunch(effectiveCandidateIds, {
              timed: draft.timed,
              durationMinutes: draft.timed ? draft.duration_min : undefined,
              negativeMarking: draft.negative_marking,
            })
          }
        >
          <Play size={14} /> Launch Test ({effectiveCandidateIds.length} Qs)
        </button>
      </div>

      {draft.warnings?.length > 0 && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200 space-y-1">
          {draft.warnings.map((w, idx) => (
            <div key={idx}>{w}</div>
          ))}
        </div>
      )}

      {/* Total Question Count (1-150) */}
      <div className="grid grid-cols-1 sm:grid-cols-[1fr_auto] gap-3 items-center">
        <label className="text-xs font-semibold flex flex-col gap-1.5">
          <span>Total questions: {draft.total_count} (1–150)</span>
          <input
            type="range"
            min={1}
            max={150}
            value={draft.total_count}
            disabled={busy || rebuilding}
            onChange={(e) => applyTotalCount(Number(e.target.value))}
            className="w-full accent-[var(--st-primary-color)]"
          />
        </label>
        <input
          type="number"
          min={1}
          max={150}
          aria-label="Total question count"
          value={draft.total_count}
          disabled={busy || rebuilding}
          onChange={(e) => applyTotalCount(Number(e.target.value))}
          className="w-20 rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2.5 py-1.5 text-sm font-mono"
        />
      </div>

      {/* Subject Slices */}
      {draft.slices.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-semibold text-[var(--ef-muted)]">Subject Mix</div>
          <div className="space-y-2">
            {draft.slices.map((slice, idx) => (
              <div
                key={`${slice.subject_id}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--ef-line)] px-3 py-2 text-xs"
              >
                <div className="font-medium flex-1 min-w-[140px]">
                  {slice.subject_name || slice.subject_id}
                  {(slice.unit_ids?.length || 0) > 0 && (
                    <span className="text-[var(--ef-muted)]"> · {slice.unit_ids?.join(", ")}</span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={1}
                    max={150}
                    aria-label={`${slice.subject_name} count`}
                    value={slice.count}
                    disabled={busy || rebuilding}
                    onChange={(e) => updateSliceCount(idx, Number(e.target.value))}
                    className="w-16 rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2 py-1 text-xs font-mono"
                  />
                  <span>Qs</span>
                  {draft.slices.length > 1 && (
                    <button
                      type="button"
                      aria-label={`Remove ${slice.subject_name}`}
                      disabled={busy || rebuilding}
                      onClick={() => removeSlice(idx)}
                      className="text-[var(--ef-muted)] hover:text-rose-300 p-1"
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>

          {unusedSubjects.length > 0 && (
            <div className="flex flex-wrap gap-2 items-center pt-1">
              <select
                aria-label="Add subject to mix"
                value={addSubjectId}
                disabled={busy || rebuilding}
                onChange={(e) => setAddSubjectId(e.target.value)}
                className="rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-1.5 text-xs"
              >
                <option value="">Add subject slice…</option>
                {unusedSubjects.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!addSubjectId || busy || rebuilding}
                onClick={handleAddSlice}
                className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
              >
                <Plus size={13} /> Add
              </button>
            </div>
          )}
        </div>
      )}

      {/* Bank Source, Attempt Status, Timing & Negative Marking */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div>
          <div className="font-semibold text-[var(--ef-muted)] mb-1">Bank source</div>
          <div className="flex gap-1.5">
            {(["PYQ", "QB", "Both"] as TutorBankSource[]).map((src) => (
              <button
                key={src}
                type="button"
                disabled={busy || rebuilding}
                onClick={() => updateDraft((p) => ({ ...p, source: src }))}
                className={`px-2.5 py-1.5 rounded-lg border font-semibold ${
                  draft.source === src
                    ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                    : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                }`}
              >
                {src}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="block font-semibold text-[var(--ef-muted)] mb-1">Attempt filter</label>
          <select
            value={draft.attempt_status}
            disabled={busy || rebuilding}
            onChange={(e) =>
              updateDraft((p) => ({ ...p, attempt_status: e.target.value as BlueprintAttemptStatus }))
            }
            className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2.5 py-1.5 text-xs"
          >
            {ATTEMPT_STATUS_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-xs pt-1">
        <label className="flex items-center gap-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={draft.timed}
            disabled={busy || rebuilding}
            onChange={(e) => {
              const checked = e.target.checked;
              updateDraft((p) => ({
                ...p,
                timed: checked,
                duration_min: checked
                  ? Math.max(1, p.duration_min || Math.ceil((p.total_count * 48) / 60))
                  : p.duration_min,
              }));
            }}
          />
          <span>Timed (48s/Q BPSC pace)</span>
        </label>

        {draft.timed && (
          <label className="flex items-center gap-1.5">
            <span>Minutes:</span>
            <input
              type="number"
              min={1}
              max={240}
              value={draft.duration_min}
              disabled={busy || rebuilding}
              onChange={(e) =>
                updateDraft((p) => ({
                  ...p,
                  duration_min: Math.max(1, Math.min(240, Math.round(Number(e.target.value)) || 1)),
                }))
              }
              className="w-16 rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2 py-1 font-mono"
            />
          </label>
        )}

        <label className="flex items-center gap-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={draft.negative_marking}
            disabled={busy || rebuilding}
            onChange={(e) => updateDraft((p) => ({ ...p, negative_marking: e.target.checked }))}
          />
          <span>-1/3 negative marking</span>
        </label>

        <label className="flex items-center gap-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={draft.include_ca_links}
            disabled={busy || rebuilding}
            onChange={(e) => updateDraft((p) => ({ ...p, include_ca_links: e.target.checked }))}
          />
          <span>Include 72nd CA links</span>
        </label>
      </div>

      {rebuildError && (
        <p className="text-xs text-rose-300" role="alert">
          {rebuildError}
        </p>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--ef-line)]">
        <span className="text-xs text-[var(--ef-muted)]">
          {dirty ? "Blueprint modified — rebuild mix to refresh candidate questions." : "Selection synced with bank."}
        </span>
        <button
          type="button"
          disabled={busy || rebuilding || !dirty}
          onClick={() => void handleRebuild()}
          className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
        >
          <RefreshCw size={13} className={rebuilding ? "animate-spin" : ""} />
          <span>{rebuilding ? "Rebuilding…" : "Apply & Rebuild Mix"}</span>
        </button>
      </div>
    </section>
  );
}
