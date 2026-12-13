"use client";

import { useEffect, useState } from "react";
import { Bookmark, Check, Download, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { VaultItem } from "@/lib/types";

export default function RevisionPage() {
  const [filterKind, setFilterKind] = useState<"due" | "bookmarked" | "all">("due");
  const [items, setItems] = useState<VaultItem[]>([]);
  const [counts, setCounts] = useState({ due: 0, bookmarked: 0, all: 0 });
  const [noteEdits, setNoteEdits] = useState<Record<string, string>>({});
  const [synthResult, setSynthResult] = useState<Record<string, unknown> | null>(null);
  const [synthLoading, setSynthLoading] = useState(false);
  const [error, setError] = useState("");

  const load = () => {
    api
      .getRevisionVault(filterKind)
      .then((res) => {
        setItems(res.items);
        setCounts(res.counts);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load vault"));
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterKind]);

  const markMastered = async (qid: string) => {
    await api.upsertVault({ question_id: qid, mark_mastered: true });
    load();
  };

  const saveNote = async (qid: string) => {
    await api.upsertVault({ question_id: qid, personal_note: noteEdits[qid] ?? "" });
    load();
  };

  const generateStudyPacket = async () => {
    setSynthLoading(true);
    setError("");
    try {
      const qids = items.slice(0, 12).map((i) => i.question_id);
      const res = await api.synthesizeStudy({ question_ids: qids.length ? qids : undefined });
      setSynthResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Synthesis failed");
    } finally {
      setSynthLoading(false);
    }
  };

  const downloadApkg = async () => {
    const cards = (synthResult?.cards as unknown[]) || [];
    if (!cards.length) return;
    const blob = await api.exportApkg("ExamForge Revision", cards);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ExamForge_Revision.apkg";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Revision & Mistake Vault</h1>
          <p className="text-sm text-slate-400">
            Spaced-repetition mistakes, bookmarks, personal notes & Anki `.apkg` studio
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={generateStudyPacket}
            disabled={synthLoading}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs sm:text-sm font-medium disabled:opacity-50"
          >
            <Sparkles className="w-4 h-4" />
            <span>{synthLoading ? "Synthesizing…" : "Generate Notes & Cards"}</span>
          </button>
          {Boolean((synthResult?.cards as unknown[] | undefined)?.length) && (
            <button
              onClick={downloadApkg}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs sm:text-sm font-medium"
            >
              <Download className="w-4 h-4" />
              <span>Download .apkg</span>
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {synthResult && (
        <div className="rounded-2xl border border-indigo-500/30 bg-[#0f172a] p-5 space-y-3">
          <h2 className="text-sm font-semibold text-indigo-300">Synthesized Notes & Anki Preview</h2>
          <pre className="text-xs text-slate-200 bg-slate-900 rounded-xl p-3 max-h-72 overflow-auto whitespace-pre-wrap">
            {JSON.stringify(synthResult, null, 2)}
          </pre>
        </div>
      )}

      <div className="flex gap-2">
        {(
          [
            ["due", `Due (${counts.due})`],
            ["bookmarked", `Bookmarked (${counts.bookmarked})`],
            ["all", `All Vault (${counts.all})`],
          ] as ["due" | "bookmarked" | "all", string][]
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => setFilterKind(id)}
            className={`px-3.5 py-1.5 rounded-xl text-xs sm:text-sm font-medium border ${
              filterKind === id
                ? "bg-indigo-600 border-indigo-500 text-white"
                : "bg-[#0f172a] border-slate-800 text-slate-300 hover:bg-slate-800"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="space-y-3">
        {items.map((item) => (
          <div key={item.question_id} className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <div className="flex items-center gap-2">
                <span className="font-mono text-indigo-300">{item.question_id}</span>
                {item.question && (
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                    {item.question.subject_name}
                  </span>
                )}
                <span>Stage {item.review_stage} · Next: {item.next_review_date}</span>
              </div>
              <div className="flex items-center gap-2">
                {item.bookmarked && <Bookmark className="w-3.5 h-3.5 text-amber-400" />}
                <button
                  onClick={() => markMastered(item.question_id)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
                >
                  <Check className="w-3 h-3" />
                  <span>Mark Mastered</span>
                </button>
              </div>
            </div>

            {item.question ? (
              <div className="text-sm text-slate-200 space-y-2">
                <p>{item.question.stem_en}</p>
                <div className="text-xs text-emerald-300">
                  Answer: {item.question.correct_option}.{" "}
                  {item.question.options[item.question.correct_option] || ""}
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400">Question metadata unavailable.</div>
            )}

            <div className="flex gap-2">
              <input
                value={noteEdits[item.question_id] ?? item.personal_note}
                onChange={(e) =>
                  setNoteEdits((prev) => ({ ...prev, [item.question_id]: e.target.value }))
                }
                placeholder="Add personal revision note…"
                className="flex-1 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-white"
              />
              <button
                onClick={() => saveNote(item.question_id)}
                className="px-3 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-200 hover:bg-slate-800"
              >
                Save Note
              </button>
            </div>
          </div>
        ))}
        {items.length === 0 && (
          <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-8 text-center text-sm text-slate-400">
            No items in this revision view.
          </div>
        )}
      </div>
    </div>
  );
}
