"use client";

import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Bookmark, Check, Download, Play, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession, VaultItem } from "@/lib/types";
import { ExamRunner } from "@/components/ExamRunner";
import { SolutionPanel } from "@/components/SolutionPanel";

function RevisionInner() {
  const searchParams = useSearchParams();
  const quickParam = searchParams.get("quick");

  const [tab, setTab] = useState<"Mistakes & Bookmarks" | "2026-27 CA Update Hooks">("Mistakes & Bookmarks");
  const [filterKind, setFilterKind] = useState<"due" | "bookmarked" | "notes" | "all">("due");
  const [items, setItems] = useState<VaultItem[]>([]);
  const [counts, setCounts] = useState({
    due: 0,
    overdue: 0,
    unresolved: 0,
    bookmarked: 0,
    mastered: 0,
    repeated: 0,
    all: 0,
  });
  const [noteEdits, setNoteEdits] = useState<Record<string, string>>({});
  const [session, setSession] = useState<PracticeSession | null>(null);

  // Notes & Anki Studio (WP44)
  const [studioScope, setStudioScope] = useState<"Recent Errors" | "Overdue & Repeated" | "By Subject">("Recent Errors");
  const [subjects, setSubjects] = useState<{id:string;label:string}[]>([]);
  const [subject, setSubject] = useState("");
  useEffect(() => {
    if (studioScope === "By Subject" && !subjects.length) {
      api.getSettings().then(data => setSubjects(data.available_subjects)).catch(() => setError("Unable to load subjects."));
    }
  }, [studioScope, subjects.length]);
  const [daysWindow, setDaysWindow] = useState(14);
  const [synthBundle, setSynthBundle] = useState<Record<string, unknown> | null>(null);
  const [showNotes, setShowNotes] = useState(false);
  const [showAnki, setShowAnki] = useState(false);
  const [synthLoading, setSynthLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (quickParam === "Bookmarked") setFilterKind("bookmarked");
    else if (quickParam === "Personal notes") setFilterKind("notes");
  }, [quickParam]);

  const load = () => {
    api
      .getRevisionVault(tab === "Mistakes & Bookmarks" ? filterKind : "all")
      .then((res) => {
        setItems(res.items);
        setCounts(res.counts);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load revision queue"));
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterKind, tab]);

  const startRevision = async () => {
    try { setSession(await api.startSession({ pool: "REVISION", count: 30 })); }
    catch(e) { setError(e instanceof Error ? e.message : "Unable to start revision."); }
  };

  const markMastered = async (qid: string) => {
    await api.upsertVault({ question_id: qid, mark_mastered: true });
    load();
  };

  const saveNote = async (qid: string) => {
    await api.upsertVault({ question_id: qid, personal_note: noteEdits[qid] ?? "" });
    load();
  };

  const runSynthesize = async (kind: "notes" | "anki") => {
    setSynthLoading(true);
    setError("");
    try {

      const res = await api.synthesizeStudy({
        scope: studioScope,
        subject_id: studioScope === "By Subject" ? subject : undefined,
        days_window: daysWindow,
      });
      setSynthBundle(res);
      if (kind === "notes") setShowNotes(true);
      else setShowAnki(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Synthesis failed");
    } finally {
      setSynthLoading(false);
    }
  };

  const downloadApkg = async () => {
    const cards = (synthBundle?.cards as unknown[]) || [];
    if (!cards.length) return;
    let blob;
    try { blob = await api.exportApkg("ExamForge Revision", cards); }
    catch { setError("Unable to build the deck. Check the cards and retry."); return; }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "examforge-revision.apkg";
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadNotesMd = () => {
    const blob = new Blob([String(synthBundle?.markdown || "")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "examforge-revision-notes.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  if (session) {
    return (
      <ExamRunner key={session.session_id}
        session={session}
        onExit={() => {
          setSession(null);
          load();
        }}
      />
    );
  }

  const caHooks = items.filter((i) => i.is_ca_update_hook || i.ca_update_note);
  const shownItems = tab === "2026-27 CA Update Hooks" ? caHooks : items;
  const packet = (synthBundle?.packet as Record<string, unknown>) || null;
  const cards = (synthBundle?.cards as Record<string, string>[]) || [];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-[clamp(1.85rem,2.5vw,2.35rem)] font-bold tracking-[-0.045em]">Revision</h1>
        <p className="text-sm text-[var(--ef-muted)]">
          Review due questions, revisit bookmarks and keep your notes together.
        </p>
      </div>

      {/* Create notes and Anki cards Expander (exact match to _render_notes_anki_studio) */}
      <details className="ef-surface p-5 space-y-4">
        <summary className="cursor-pointer text-sm font-semibold">Create notes and Anki cards</summary>
        <p className="text-xs text-[var(--ef-muted)]">
          Turn mistakes into linked study notes or short flashcards for Anki.
        </p>

        <div className="flex flex-wrap gap-2">
          {(["Recent Errors", "Overdue & Repeated", "By Subject"] as const).map((sc) => (
            <button
              key={sc}
              type="button"
              onClick={() => setStudioScope(sc)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                studioScope === sc
                  ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                  : "border-[var(--ef-line)] text-[var(--ef-muted)]"
              }`}
            >
              {sc}
            </button>
          ))}
          {studioScope === "By Subject" && (
            <select aria-label="Revision subject" className="ef-btn-secondary" value={subject} onChange={e => setSubject(e.target.value)}>
              <option value="">Choose subject</option>
              {subjects.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
            </select>
          )}
          {studioScope === "Recent Errors" && (
            <select
              value={daysWindow}
              onChange={(e) => setDaysWindow(Number(e.target.value))}
              className="rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2.5 py-1 text-xs"
            >
              <option value={7}>7 days</option>
              <option value={14}>14 days</option>
            </select>
          )}
        </div>

        <div className="grid sm:grid-cols-2 gap-3">
          <button
            type="button"
            disabled={synthLoading || (studioScope === "By Subject" && !subject)}
            onClick={() => runSynthesize("notes")}
            className="ef-btn-primary text-sm inline-flex items-center justify-center gap-1.5"
          >
            <Sparkles className="w-4 h-4" />
            <span>{synthLoading ? "Synthesizing…" : "Generate Revision Notes"}</span>
          </button>
          <button
            type="button"
            disabled={synthLoading || (studioScope === "By Subject" && !subject)}
            onClick={() => runSynthesize("anki")}
            className="ef-btn-primary text-sm inline-flex items-center justify-center gap-1.5"
          >
            <Sparkles className="w-4 h-4" />
            <span>{synthLoading ? "Synthesizing…" : "Generate Anki Cards"}</span>
          </button>
        </div>

        {synthBundle && (
          <div className="space-y-3 pt-2 border-t border-[var(--ef-line)]">
            <div className="text-xs text-[var(--ef-muted)]">
              Generated via <strong>{String(synthBundle.generation_mode || "deterministic")}</strong> ·{" "}
              {cards.length} card(s)
            </div>
            {showNotes && packet && (
              <div className="ef-metric-card space-y-2 text-sm">
                <div className="font-bold">{String(packet.title || "Revision Notes")}</div>
                <ul className="list-disc space-y-2 pl-5">
                  {((packet.core_distillate || []) as string[]).map((fact,i) => <li key={i}>{fact}</li>)}
                </ul>
                <details><summary>Full notes and references</summary>
                  <pre className="whitespace-pre-wrap text-sm py-3">{String(synthBundle.markdown)}</pre>
                </details>
                <button onClick={downloadNotesMd} className="ef-btn-secondary text-xs inline-flex items-center gap-1.5">
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Notes (.md)</span>
                </button>
              </div>
            )}
            {showAnki && (
              <div className="space-y-2">
                {cards.map((c, i) => (
                  <div key={i} className="ef-metric-card text-xs">
                    <strong>{c.card_type}</strong> &middot; {c.front}
                    <div className="text-[var(--ef-muted)] mt-1">{String(c.back || "")}</div>
                  </div>
                ))}
                {cards.length > 0 && (
                  <button onClick={downloadApkg} className="ef-btn-secondary text-xs inline-flex items-center gap-1.5">
                    <Download className="w-3.5 h-3.5" />
                    <span>Download Anki Deck (.apkg)</span>
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </details>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="text-xs text-[var(--ef-muted)]">
        {counts.overdue} overdue &middot; {counts.bookmarked} bookmarked &middot; {counts.mastered} mastered
      </div>

      {/* 3 Metrics + Start Revision Button */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 items-center">
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]">Due now</div>
          <div className="text-2xl font-bold mt-0.5">{counts.due}</div>
        </div>
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]">Unresolved Mistakes</div>
          <div className="text-2xl font-bold mt-0.5">{counts.unresolved}</div>
        </div>
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]">Repeated errors</div>
          <div className="text-2xl font-bold mt-0.5">{counts.repeated}</div>
        </div>
        <button
          disabled={counts.due === 0}
          onClick={startRevision}
          className="ef-btn-primary text-sm inline-flex items-center justify-center gap-1.5 h-full"
        >
          <Play className="w-4 h-4" />
          <span>Start revision</span>
        </button>
      </div>

      {/* Tabs */}
      <div className="flex gap-5 border-b border-[var(--ef-line)]">
        {(["Mistakes & Bookmarks", "2026-27 CA Update Hooks"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`pb-3 text-sm font-semibold border-b-2 ${
              tab === t
                ? "border-[var(--st-primary-color)] text-[var(--st-primary-color)]"
                : "border-transparent text-[var(--ef-muted)]"
            }`}
          >
            {t}
          </button>
        ))}
      </div>

      {tab === "Mistakes & Bookmarks" && (
        <div className="flex flex-wrap gap-2">
          {(
            [
              ["due", `Due (${counts.due})`],
              ["bookmarked", `Bookmarked (${counts.bookmarked})`],
              ["notes", "Personal notes"],
              ["all", `All (${counts.all})`],
            ] as ["due" | "bookmarked" | "notes" | "all", string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setFilterKind(id)}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold border ${
                filterKind === id
                  ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                  : "border-[var(--ef-line)] text-[var(--ef-muted)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {/* Review Cards */}
      <div className="space-y-4">
        {shownItems.map((item) => (
          <div key={item.question_id} className="ef-surface p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="ef-badge ef-badge-accent">{item.question_id}</span>
                {item.question && <span className="ef-badge">{item.question.subject_name}</span>}
                <span
                  className={`ef-badge ${
                    item.review_stage >= 3 ? "ef-badge-success" : "ef-badge-danger"
                  }`}
                >
                  {item.review_stage >= 3 ? "Mastered" : `Due ${item.next_review_date}`}
                </span>
                <span>{item.bookmarked ? "Saved by you" : item.last_outcome === "CORRECT" ? "Follow-up review" : item.last_outcome === "WRONG" ? "Incorrect answer" : "Due for review"}</span>
                {item.bookmarked && <Bookmark className="w-3.5 h-3.5 text-amber-400" />}
              </div>
              <button
                onClick={() => markMastered(item.question_id)}
                className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
              >
                <Check className="w-3.5 h-3.5" />
                <span>Mark Mastered</span>
              </button>
            </div>

            {item.question && (
              <>
                <p className="text-sm sm:text-base leading-relaxed">{item.question.stem_en}</p>
                <div className="text-xs text-emerald-300 font-semibold">
                  Correct: {item.question.correct_option}.{" "}
                  {item.question.options[item.question.correct_option] || ""}
                </div>
                <details className="rounded-xl border border-[var(--ef-line)] p-3">
                  <summary className="cursor-pointer text-xs font-semibold">Show solution &amp; connected concepts</summary>
                  <div className="mt-3">
                    <SolutionPanel q={item.question} />
                  </div>
                </details>
              </>
            )}

            <div className="flex gap-2 pt-1">
              <input
                value={noteEdits[item.question_id] ?? item.personal_note}
                onChange={(e) =>
                  setNoteEdits((prev) => ({ ...prev, [item.question_id]: e.target.value }))
                }
                placeholder="Personal note…"
                className="flex-1 rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-1.5 text-xs"
              />
              <button onClick={() => saveNote(item.question_id)} className="ef-btn-secondary !min-h-8 !px-3 text-xs">
                Save note
              </button>
            </div>
          </div>
        ))}
        {shownItems.length === 0 && (
          <div
            className="ef-surface p-8 space-y-2"
            style={{ background: "linear-gradient(115deg, var(--ef-wash), var(--ef-panel) 75%)" }}
          >
            <h3 className="text-lg font-bold">Your review queue is clear</h3>
            <p className="text-sm text-[var(--ef-muted)]">
              Save a question during practice or finish a test to collect mistakes here. Reviews are scheduled after 1, 3 and 7 days.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export default function RevisionPage() {
  return (
    <Suspense fallback={<div className="text-sm text-[var(--ef-muted)]">Loading Revision…</div>}>
      <RevisionInner />
    </Suspense>
  );
}
