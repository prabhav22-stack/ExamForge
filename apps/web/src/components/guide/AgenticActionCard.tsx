"use client";

import { useState } from "react";
import { Check, Sparkles, X } from "lucide-react";
import { api } from "@/lib/api";
import type { AgenticActionProposal, AgenticActionType } from "@/lib/types";

const ACTION_TYPE_LABELS: Record<AgenticActionType, string> = {
  VAULT_ADD: "Revision Vault",
  SCHEDULE_RETEST: "Delayed Retest",
  EXPORT_APKG: "Anki Export",
  UPDATE_PREFS: "Study Preferences",
  SAVE_FLASHCARDS: "Save Flashcards",
};

export function AgenticActionCard({
  action,
  busy = false,
  onExecuted,
}: {
  action: AgenticActionProposal;
  busy?: boolean;
  onExecuted?: (actionId: string, status: "applied" | "dismissed", message?: string) => void;
}) {
  const [status, setStatus] = useState<"pending" | "applied" | "dismissed">(action.status || "pending");
  const [running, setRunning] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [err, setErr] = useState("");

  if (status === "dismissed") return null;

  const confirm = async () => {
    if (running || status === "applied") return;
    setRunning(true);
    setErr("");
    try {
      const res = await api.executeTutorAction(action);
      if (!res.ok) {
        setErr(res.message || "Could not complete this action.");
        return;
      }
      if (action.type === "EXPORT_APKG") {
        const cards =
          (res.data?.cards as unknown[]) ||
          (action.payload?.cards as unknown[]) ||
          [];
        if (cards.length > 0) {
          const deckName = String(action.payload?.deck_name || "ExamForge Tutor");
          const blob = await api.exportApkg(deckName, cards);
          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.href = url;
          link.download = "ExamForge-Tutor.apkg";
          link.click();
          setTimeout(() => URL.revokeObjectURL(url), 30000);
        }
      }
      setStatus("applied");
      setFeedback(res.message || "Applied successfully.");
      onExecuted?.(action.action_id, "applied", res.message);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Action failed. Please try again.");
    } finally {
      setRunning(false);
    }
  };

  const dismiss = () => {
    setStatus("dismissed");
    onExecuted?.(action.action_id, "dismissed");
  };

  return (
    <div className="ef-metric-card space-y-2 border-[var(--st-primary-color)]/30">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-[var(--st-primary-color)]">
          <Sparkles size={13} />
          <span>{ACTION_TYPE_LABELS[action.type] || action.type}</span>
        </div>
        {status === "applied" && (
          <span className="ef-badge ef-badge-success inline-flex items-center gap-1">
            <Check size={12} /> Applied
          </span>
        )}
      </div>
      <div className="text-sm font-semibold">{action.label}</div>
      <p className="text-xs text-[var(--ef-muted)]">{action.summary}</p>

      {err && (
        <p className="text-xs text-rose-300" role="alert">
          {err}
        </p>
      )}
      {feedback && (
        <p className="text-xs text-emerald-300" role="status">
          {feedback}
        </p>
      )}

      {status === "pending" && (
        <div className="flex flex-wrap gap-2 pt-1">
          <button
            type="button"
            disabled={busy || running}
            onClick={() => void confirm()}
            className="ef-btn-primary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
          >
            <Check size={13} /> {running ? "Applying…" : "Confirm & Apply"}
          </button>
          <button
            type="button"
            disabled={busy || running}
            onClick={dismiss}
            className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
          >
            <X size={13} /> Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
