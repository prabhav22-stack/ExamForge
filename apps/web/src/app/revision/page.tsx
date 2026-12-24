"use client";

import { CircleCheckBig, AlarmClock, CircleX, Repeat2, NotebookPen, ChevronDown as ExpandStudio } from "lucide-react";
import { Suspense, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Bookmark, Calendar, Check, Download, Play, Sparkles, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession, SavedFlashcard, ScheduledRetest, VaultItem } from "@/lib/types";
import { MemoryPanel } from "@/components/MemoryPanel";
import { ExamRunner } from "@/components/ExamRunner";
import { SolutionPanel } from "@/components/SolutionPanel";

function RevisionInner() {
  const searchParams = useSearchParams();
  const quickParam = searchParams.get("quick");

  const [tab, setTab] = useState<"Mistakes & Bookmarks" | "2026-27 CA Update Hooks" | "Saved Flashcards" | "Scheduled Retests">("Mistakes & Bookmarks");
  const [filterKind, setFilterKind] = useState<"due" | "bookmarked" | "notes" | "all">(
    quickParam === "Bookmarked" ? "bookmarked" : quickParam === "Personal notes" ? "notes" : "due");
  const [vaultSubject, setVaultSubject] = useState("ALL");
  const [search, setSearch] = useState("");
  const [items, setItems] = useState<VaultItem[]>([]);
  const [savedCards, setSavedCards] = useState<SavedFlashcard[]>([]);
  const [flippedCardIds, setFlippedCardIds] = useState<Record<string, boolean>>({});
  const [retests, setRetests] = useState<ScheduledRetest[]>([]);
  const [savingId, setSavingId] = useState("");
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
    if (!subjects.length) {
      api.getSettings().then(data => setSubjects(data.available_subjects || [])).catch(() => {});
    }
  }, [subjects.length]);
  const [daysWindow, setDaysWindow] = useState(14);
  const [synthBundle, setSynthBundle] = useState<Record<string, unknown> | null>(null);
  const [showNotes, setShowNotes] = useState(false);
  const [showAnki, setShowAnki] = useState(false);
  const [synthLoading, setSynthLoading] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    let active = true;
    api
      .getRevisionVault(tab === "Mistakes & Bookmarks" ? filterKind : "all", vaultSubject)
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setCounts(res.counts);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : "Failed to load revision queue");
      });

    api
      .getSavedFlashcards()
      .then((d) => { if (active && Array.isArray(d?.items)) setSavedCards(d.items); })
      .catch(() => {});

    api
      .getRetests()
      .then((d) => { if (active && Array.isArray(d?.items)) setRetests(d.items); })
      .catch(() => {});

    return () => { active = false; };
  }, [filterKind, tab, vaultSubject]);

  useEffect(() => {
    return load();
  }, [load]);

  const startRevision = async () => {
    setError("");
    try { setSession(await api.startSession({ pool: "REVISION", count: 30 })); }
    catch(e) { setError(e instanceof Error ? e.message : "Unable to start revision."); }
  };

  const markMastered = async (qid: string) => {
    setSavingId(qid);
    setError("");
    try {
      await api.upsertVault({ question_id: qid, mark_mastered: true });
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to mark mastered");
    } finally {
      setSavingId("");
    }
  };

  const saveNote = async (qid: string) => {
    setSavingId(qid);
    setError("");
    try {
      await api.upsertVault({ question_id: qid, personal_note: noteEdits[qid] ?? "" });
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save note");
    } finally {
      setSavingId("");
    }
  };

  const deleteSavedCard = async (cardId: string) => {
    setError("");
    try {
      await api.deleteSavedFlashcard(cardId);
      setSavedCards((prev) => prev.filter((c) => c.card_id !== cardId));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to remove flashcard");
    }
  };

  const exportSavedCardsApkg = async () => {
    if (!savedCards.length) return;
    setError("");
    try {
      const payload = savedCards.map((c) => ({
        card_id: c.card_id,
        card_type: c.card_type === "CLOZE" || c.card_type === "TRAP_ALERT" ? c.card_type : "CONTRAST_QA",
        front: c.front,
        back: c.back,
        tags: c.tags || [],
        source_question_id: c.source_question_id || "",
      }));
      const blob = await api.exportApkg("ExamForge Tutor Flashcards", payload);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "examforge-tutor-flashcards.apkg";
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to export saved flashcards.");
    }
  };

  const startRetest = async (rt: ScheduledRetest) => {
    if (!rt.question_ids?.length) return;
    setError("");
    try {
      const sess = await api.startSession({
        mode: "MISTAKE_REDRILL",
        question_ids: rt.question_ids,
        feedback: true,
      });
      setSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to start scheduled retest.");
    }
  };

  const completeRetest = async (rt: ScheduledRetest) => {
    setError("");
    try {
      await api.upsertRetest({ ...rt, status: "completed" });
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to update retest.");
    }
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
  const pool = tab === "2026-27 CA Update Hooks" ? caHooks : items;
  const term = search.trim().toLowerCase();
  const shownItems = term ? pool.filter(item =>
    [item.question_id, item.question?.subject_name, item.question?.stem_en, noteEdits[item.question_id] ?? item.personal_note]
      .some(value => value?.toLowerCase().includes(term))) : pool;
  const packet = (synthBundle?.packet as Record<string, unknown>) || null;
  const cards = (synthBundle?.cards as Record<string, string>[]) || [];

  return (
    <div className="space-y-5">
      <header className="ef-page-heading">
        <h1>Revision</h1>
        <p>Review missed questions, bookmarks and personal notes.</p>
      </header>

      <MemoryPanel />
      {/* Create notes and Anki cards Expander (exact match to _render_notes_anki_studio) */}
      <details className="ef-surface p-5 space-y-4">
        <summary className="ef-disclosure"><NotebookPen size={17}/>Create notes and Anki cards<ExpandStudio size={16}/></summary>
        <p className="text-xs text-[var(--ef-muted)]">
          Turn mistakes into linked study notes or short flashcards for Anki.
        </p>

        <div className="flex flex-wrap gap-2">
          {(["Recent Errors", "Overdue & Repeated", "By Subject"] as const).map((sc) => (
            <button
              key={sc}
              type="button"
              aria-pressed={studioScope===sc}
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
      <div className="ef-queue grid grid-cols-2 sm:grid-cols-4 gap-3 items-center">
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]"><AlarmClock size={16}/>Due now</div>
          <div className="text-2xl font-bold mt-0.5">{counts.due}</div>
        </div>
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]"><CircleX size={16}/>Open mistakes</div>
          <div className="text-2xl font-bold mt-0.5">{counts.unresolved}</div>
        </div>
        <div className="ef-metric-card">
          <div className="text-xs text-[var(--ef-muted)]"><Repeat2 size={16}/>Repeated errors</div>
          <div className="text-2xl font-bold mt-0.5">{counts.repeated}</div>
        </div>
        {counts.due ? <button
          onClick={startRevision}
          className="ef-btn-primary text-sm inline-flex items-center justify-center gap-1.5 h-full"
        >
          <Play className="w-4 h-4" />
          <span>Start revision</span>
        </button> : <Link className="ef-btn-secondary" href="/guide?mode=Flashcards">Make flashcards →</Link>}
      </div>

      {/* Tabs */}
      <div className="ef-sections" role="group" aria-label="Revision views">
        {(["Mistakes & Bookmarks", "2026-27 CA Update Hooks", "Saved Flashcards", "Scheduled Retests"] as const).map((t) => (
          <button
            key={t}
            type="button"
            aria-pressed={tab===t}
            onClick={() => setTab(t)}
            className={`pb-3 text-sm font-semibold whitespace-nowrap border-b-2 ${
              tab === t
                ? "border-[var(--st-primary-color)] text-[var(--st-primary-color)]"
                : "border-transparent text-[var(--ef-muted)]"
            }`}
          >
            {t==="2026-27 CA Update Hooks" ? "Current affairs" : t}
            {t === "Saved Flashcards" && savedCards.length > 0 ? ` (${savedCards.length})` : ""}
            {t === "Scheduled Retests" && retests.length > 0 ? ` (${retests.filter((r) => r.status !== "completed").length})` : ""}
          </button>
        ))}
      </div>

      {tab === "Mistakes & Bookmarks" && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="ef-choice-grid flex flex-wrap gap-2">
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
                type="button"
                aria-pressed={id===filterKind}
                onClick={() => {setFilterKind(id);setSearch("");}}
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
          {subjects.length > 0 && (
            <select
              aria-label="Filter vault by subject"
              value={vaultSubject}
              onChange={(e) => setVaultSubject(e.target.value)}
              className="rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-1.5 text-xs"
            >
              <option value="ALL">All subjects</option>
              {subjects.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          )}
        </div>
      )}

      {tab === "Saved Flashcards" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-[var(--ef-muted)]">
              Flashcards saved from Study Tutor or Notes Studio. Click any card to reveal its answer.
            </p>
            <button
              type="button"
              disabled={!savedCards.length}
              onClick={exportSavedCardsApkg}
              className="ef-btn-secondary text-xs inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export Saved Cards (.apkg)</span>
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {savedCards.map((c) => {
              const flipped = !!flippedCardIds[c.card_id];
              return (
                <div key={c.card_id} className="ef-surface p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="ef-badge ef-badge-accent">{c.card_type || "CARD"}</span>
                    <div className="flex items-center gap-2">
                      {c.source_question_id && (
                        <Link
                          href={`/guide?qid=${encodeURIComponent(c.source_question_id)}&mode=Auto`}
                          className="text-indigo-300 hover:underline"
                        >
                          Ask Tutor
                        </Link>
                      )}
                      <button
                        type="button"
                        aria-label="Delete saved flashcard"
                        onClick={() => deleteSavedCard(c.card_id)}
                        className="text-[var(--ef-muted)] hover:text-rose-400"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setFlippedCardIds((prev) => ({ ...prev, [c.card_id]: !prev[c.card_id] }))}
                    className="w-full text-left space-y-1.5"
                  >
                    <div className="text-sm font-semibold">{c.front}</div>
                    {flipped ? (
                      <div className="pt-2 border-t border-[var(--ef-line)] text-emerald-300">{c.back}</div>
                    ) : (
                      <div className="text-[var(--ef-muted)]">Click to reveal answer</div>
                    )}
                  </button>
                </div>
              );
            })}
            {savedCards.length === 0 && (
              <div className="ef-surface p-6 text-sm text-[var(--ef-muted)] md:col-span-2">
                No saved flashcards yet. <Link className="underline" href="/guide?mode=Flashcards">Create flashcards in Study Tutor</Link> and save them to your Vault.
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "Scheduled Retests" && (
        <div className="space-y-3">
          {retests.map((rt) => (
            <div key={rt.retest_id} className="ef-surface p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <Calendar className="w-3.5 h-3.5 text-indigo-300" />
                  <strong className="text-sm">{rt.topic_label}</strong>
                  <span className={`ef-badge ${rt.status === "completed" ? "ef-badge-success" : "ef-badge-accent"}`}>
                    {rt.status}
                  </span>
                </div>
                <div className="text-[var(--ef-muted)]">
                  Scheduled for <span className="font-mono">{rt.scheduled_for}</span> · {rt.question_ids?.length || 0} questions
                  {rt.source ? ` · Source: ${rt.source}` : ""}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!rt.question_ids?.length}
                  onClick={() => startRetest(rt)}
                  className="ef-btn-primary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>Start Retest</span>
                </button>
                {rt.status !== "completed" && (
                  <button
                    type="button"
                    onClick={() => completeRetest(rt)}
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                  >
                    Mark Done
                  </button>
                )}
              </div>
            </div>
          ))}
          {retests.length === 0 && (
            <div className="ef-surface p-6 text-sm text-[var(--ef-muted)]">
              No scheduled delayed retests yet. <Link className="underline" href="/guide?mode=My+progress">Review weak topics with Study Tutor</Link> to plan a retest.
            </div>
          )}
        </div>
      )}

      {/* Review Cards */}
      {(tab === "Mistakes & Bookmarks" || tab === "2026-27 CA Update Hooks") && (
      <div className="space-y-4">
        {pool.length > 0 && <div className="flex flex-wrap items-center gap-3">
          <input className="ef-vault-search flex-1" aria-label="Filter loaded revision items" type="search"
            placeholder="Search questions, subjects or notes…" value={search} onChange={e => setSearch(e.target.value)} />
          <span role="status" className="text-sm text-[var(--ef-muted)]">{shownItems.length} of {pool.length}</span>
          {term && <button className="ef-btn-secondary text-sm" onClick={() => setSearch("")}>Clear</button>}
        </div>}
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
              <div className="flex items-center gap-2">
                <Link
                  href={`/guide?qid=${encodeURIComponent(item.question_id)}&mode=Auto`}
                  className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Discuss with Tutor</span>
                </Link>
                <button
                  type="button"
                  disabled={savingId === item.question_id}
                  onClick={() => markMastered(item.question_id)}
                  className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
                >
                  <Check className="w-3.5 h-3.5" />
                  <span>{savingId === item.question_id ? "Saving…" : "Mark Mastered"}</span>
                </button>
              </div>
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
              <button
                type="button"
                disabled={savingId === item.question_id}
                onClick={() => saveNote(item.question_id)}
                className="ef-btn-secondary !min-h-8 !px-3 text-xs"
              >
                {savingId === item.question_id ? "Saving…" : "Save note"}
              </button>
            </div>
          </div>
        ))}
        {pool.length === 0 && (
          <div
            className="ef-surface p-8 space-y-2"
            data-empty="revision"
          >
            {!search.trim() && vaultSubject==="ALL" && filterKind==="due" && <CircleCheckBig size={31}/>}
            <h2 className="text-lg font-bold">{search.trim() || vaultSubject!=="ALL" ? "No matching questions" : filterKind==="notes" ? "No personal notes yet" : filterKind==="bookmarked" ? "No bookmarks yet" : "Your review queue is clear"}</h2>
            <p className="text-sm text-[var(--ef-muted)]">
              {search.trim() || vaultSubject!=="ALL" ? "Try another keyword or include all subjects." : "Save a question during practice or finish a test to collect mistakes here. Reviews are scheduled after 1, 3 and 7 days."}
            </p>
            {search.trim() || vaultSubject!=="ALL" ? <button className="ef-btn-secondary" onClick={()=>{setSearch("");setVaultSubject("ALL");}}>Clear filters</button>
              : <Link href="/practice" className="ef-btn-secondary inline-flex items-center text-sm mt-2">Go to practice →</Link>}
          </div>
        )}
      </div>
      )}
    </div>
  );
}

function RevisionRoute() {
  const params = useSearchParams();
  return <RevisionInner key={params.get("quick")} />;
}

export default function RevisionPage() {
  return (
    <Suspense fallback={<div className="text-sm text-[var(--ef-muted)]">Loading Revision…</div>}>
      <RevisionRoute />
    </Suspense>
  );
}
