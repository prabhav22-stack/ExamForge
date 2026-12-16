"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { BookmarkPlus, Check } from "lucide-react";
import { api } from "@/lib/api";
import type { AssessmentEvidence, AssessmentReport, TutorMode } from "@/lib/types";

export type Assessment = AssessmentReport;

const EMPTY_EVIDENCE: AssessmentEvidence = {
  seen: 0,
  n: 0,
  correct: 0,
  low: null,
  high: null,
  seconds: null,
  open: 0,
  repeated: 0,
  guessed: 0,
  sure: 0,
  skips: 0,
  blanks: 0,
  recovered: 0,
};

function accuracy(data: AssessmentEvidence) {
  return data.n ? Math.round((100 * data.correct) / data.n) + "%" : "No choices yet";
}

function pace(data: AssessmentEvidence) {
  return data.seconds == null ? "Pace unavailable" : Math.round(data.seconds) + "s median";
}

function advice(row: AssessmentReport["focus"][number]) {
  if (row.sure) return "You felt sure about an answer you missed. Check the rule and why the other choices fail.";
  if (row.repeated) return "You missed the same question more than once. Revisit the concept before retrying.";
  if (row.open) return `You have ${row.open} ${row.open === 1 ? "mistake" : "mistakes"} to revisit. Review the explanation, then try another question.`;
  if (row.guessed) return "You guessed correctly. Try explaining the answer before looking at the options.";
  if (row.skips || row.blanks) return "You left questions unanswered here. Try them without a timer.";

  return "Check what you remember with a short follow-up set.";
}

export function AssessmentPanel({
  data,
  submitted = false,
  practise,
  onRemediate,
  busy,
}: {
  data: AssessmentReport;
  submitted?: boolean;
  practise?: (ids: string[]) => void;
  onRemediate?: (req: { prompt: string; mode: TutorMode; ids?: string[] }) => void;
  busy?: boolean;
}) {
  const [vaultBusy, setVaultBusy] = useState(false);
  const [vaultMessage, setVaultMessage] = useState("");
  const [vaultError, setVaultError] = useState("");

  if (!data || !data.stats) {
    return (
      <div className="ef-metric-card space-y-2">
        <h2 className="text-lg font-bold">{data?.answer || "Diagnostic unavailable"}</h2>
        <p className="text-sm text-[var(--ef-muted)]">
          No scorable questions were found in this scope yet. Try another topic or switch bank source.
        </p>
      </div>
    );
  }

  const s = { ...EMPTY_EVIDENCE, ...data.stats };
  const groups = Array.isArray(data.groups) ? data.groups : [];
  const focus = Array.isArray(data.focus) ? data.focus : [];
  const cycles = Array.isArray(data.cycles) ? data.cycles : [];
  const ids = Array.isArray(data.ids) ? data.ids : [];
  const bySource = data.by_source ?? {};
  const timing = data.timing ?? {};
  const confidence = data.confidence ?? {};
  const subjects = data.subjects ?? {};
  const available = Number.isFinite(data.available) ? data.available : groups.length;

  const covered = groups.filter((row) => row.n > 0);
  const limited = available === 0 || covered.length * 2 < available || s.n < 5;

  const confidentErrorIds = Array.from(
    new Set(
      focus
        .filter((row) => row.sure > 0 || row.open > 0)
        .flatMap((row) => (Array.isArray(row.practice) ? row.practice : []))
    )
  ).slice(0, 25);

  const addConfidentErrorsToVault = async () => {
    if (vaultBusy || confidentErrorIds.length === 0) return;
    setVaultBusy(true);
    setVaultError("");
    setVaultMessage("");
    try {
      const res = await api.executeTutorAction({
        action_id: `vault-confident-errors-${Date.now()}`,
        type: "VAULT_ADD",
        label: "Add Confident Errors to Revision Vault",
        summary: `Save ${confidentErrorIds.length} weak/confident-error items for spaced review`,
        payload: {
          question_ids: confidentErrorIds,
          reason: "CONFIDENT_ERROR",
        },
      });
      if (!res.ok) {
        setVaultError(res.message || "Could not add items to Revision Vault.");
        return;
      }
      setVaultMessage(res.message || `Added ${confidentErrorIds.length} items to Revision Vault.`);
    } catch (e) {
      setVaultError(e instanceof Error ? e.message : "Could not add items to Revision Vault.");
    } finally {
      setVaultBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="space-y-2">
        <h2 className="text-xl font-bold">{data.answer || "Diagnostic"}</h2>
        <p className="leading-relaxed">
          {s.n === 0 ? (
            "You haven’t answered any questions here yet."
          ) : (
            <>
              You got <strong>{s.correct} of {s.n}</strong> right on your first try.{" "}
            </>
          )}
          {covered.length === 1 && <span> Your answers cover just one topic, {covered[0].topic}.</span>}
          {limited && !submitted && s.n > 0 && (
            <>
              {" "}
              {s.correct === s.n ? "Good start. " : ""}It’s too early to judge your overall strength in this area.
            </>
          )}
          {!limited && s.open > 0 && <> Focus first on the {s.open} questions you still need to review.</>}
          {!limited && !s.open && !s.guessed && s.n > 0 && <> Check retention later with a fresh set.</>}
        </p>
        {!submitted && (
          <div className="text-sm text-[var(--ef-muted)]">
            {available > 0 ? (
              <>
                {covered.length} of {available} topic groups attempted
                <progress
                  aria-label="Topic coverage"
                  className="w-full block mt-2 h-1.5 accent-violet-400"
                  max={available}
                  value={Math.min(covered.length, available)}
                />
              </>
            ) : (
              <span>No topic groups available in this scope.</span>
            )}
          </div>
        )}
      </div>

      <h3 className="font-semibold">{submitted ? "What to review" : "Where to focus next"}</h3>
      {focus.some((row) => !row.seen) && (
        <p className="text-sm">
          Start with a few questions on each untested topic. Revise the ones you miss.
        </p>
      )}
      {focus.length === 0 && (
        <p className="text-sm text-[var(--ef-muted)]">No priority focus topics flagged in this scope.</p>
      )}
      {focus.map((row, i) => {
        const practiceIds = Array.isArray(row.practice) ? row.practice : [];
        return (
          <article key={`${row.unit}-${row.topic}-${i}`} className="ef-metric-card space-y-2">
            <div className="text-xs font-semibold text-[var(--st-primary-color)]">{row.unit}</div>
            <h4 className="font-bold">{row.topic}</h4>
            {row.seen > 0 && <p className="text-sm leading-relaxed">{advice(row)}</p>}
            {row.appearances != null && cycles.length > 0 && (
              <p className="text-sm text-[var(--ef-muted)]">
                {!row.seen && "Untested · "}
                {row.historyLevel === "unit" ? "Unit" : "Topic"} appeared in {row.appearances} of {cycles.length} BPSC cycles.
              </p>
            )}
            <div className="flex flex-wrap gap-2 pt-1">
              {practise && (
                <button
                  type="button"
                  className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                  disabled={busy || practiceIds.length === 0}
                  onClick={() => practiceIds.length > 0 && practise(practiceIds)}
                >
                  {practiceIds.length > 0
                    ? `Remediation Drill (${practiceIds.length})`
                    : "No practice items"}
                </button>
              )}
              {onRemediate ? (
                <>
                  <button
                    type="button"
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                    disabled={busy}
                    onClick={() =>
                      onRemediate({
                        mode: "Notes",
                        prompt: `Give me 2-minute micro-notes and PYQ traps for ${row.topic} (${row.unit})`,
                      })
                    }
                  >
                    2-Min Micro-Notes
                  </button>
                  <button
                    type="button"
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                    disabled={busy}
                    onClick={() =>
                      onRemediate({
                        mode: "Teach back",
                        prompt: `Run a teach-back on ${row.topic} (${row.unit}), focusing on common mistakes`,
                      })
                    }
                  >
                    Teach-Back Weaknesses
                  </button>
                  <button
                    type="button"
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                    disabled={busy}
                    onClick={() =>
                      onRemediate({
                        mode: "Notes",
                        prompt: `Show an option-elimination autopsy and distractor traps for ${row.topic} (${row.unit})`,
                      })
                    }
                  >
                    Option-Elimination Autopsy
                  </button>
                </>
              ) : (
                <>
                  <Link
                    href={`/guide?mode=Notes&topic=${encodeURIComponent(row.topic)}&prompt=${encodeURIComponent(
                      `Give me 2-minute micro-notes and PYQ traps for ${row.topic}`
                    )}`}
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                  >
                    2-Min Micro-Notes
                  </Link>
                  <Link
                    href={`/guide?mode=${encodeURIComponent("Teach back")}&topic=${encodeURIComponent(row.topic)}&prompt=${encodeURIComponent(
                      `Run a teach-back on ${row.topic}`
                    )}`}
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                  >
                    Teach-Back Weaknesses
                  </Link>
                </>
              )}
            </div>
          </article>
        );
      })}

      {(s.sure > 0 || s.open > 0) && confidentErrorIds.length > 0 && (
        <div className="ef-metric-card space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-[var(--ef-muted)]">
              Lock in weak &amp; confident-error items ({confidentErrorIds.length}) for spaced review.
            </div>
            <button
              type="button"
              disabled={busy || vaultBusy || Boolean(vaultMessage)}
              onClick={() => void addConfidentErrorsToVault()}
              className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
            >
              {vaultMessage ? <Check size={13} /> : <BookmarkPlus size={13} />}
              <span>
                {vaultBusy
                  ? "Saving…"
                  : vaultMessage
                  ? "Added to Revision Vault"
                  : "Add Confident Errors to Revision Vault"}
              </span>
            </button>
          </div>
          {vaultError && (
            <p className="text-xs text-rose-300" role="alert">
              {vaultError}
            </p>
          )}
          {vaultMessage && (
            <p className="text-xs text-emerald-300" role="status">
              {vaultMessage}
            </p>
          )}
        </div>
      )}

      <details>
        <summary className="cursor-pointer text-sm">See scores, timing and how priorities are chosen</summary>
        <p className="text-sm my-3">
          Repeated and confident errors come first.
          {cycles.length > 0
            ? ` For untested areas, we use average question counts from the ${cycles[0]} through ${cycles.at(-1)} BPSC cycles where the topic matches the historical syllabus.`
            : ""}{" "}
          A missing history means we only have practice evidence.
        </p>
        <div className="grid grid-cols-2 gap-3">
          <div className="ef-metric-card">
            <b className="block text-xl">{accuracy(s)}</b>
            {s.correct} correct from {s.n} choices
          </div>
          <div className="ef-metric-card">
            <b className="block text-xl">{pace(s)}</b>
            {groups.length} of {available} topic groups seen
          </div>
        </div>
        <div className="text-sm space-y-2">
          {s.low != null && s.high != null && (
            <p>
              95% Wilson range for first choices · {Math.round(s.low * 100)}–{Math.round(s.high * 100)}%.
              Targeted practice can skew this range. It describes the sampled questions.
            </p>
          )}
          <p>
            {s.open} unresolved · {s.sure} confident errors · {s.guessed} guessed correct · {s.skips} skipped ·{" "}
            {s.blanks} blank
          </p>
          {submitted ? (
            <p>{data.retests ?? 0} previously seen questions</p>
          ) : (
            <p>
              {s.repeated} repeated mistakes · {s.recovered} recovered on a later day
            </p>
          )}
          {Object.entries(bySource)
            .filter(([, row]) => row && row.seen > 0)
            .map(([pool, stats]) => (
              <p key={pool}>
                <b>{pool}</b> · {stats.correct}/{stats.n} correct · {pace(stats)}
              </p>
            ))}
        </div>
        {s.n > 0 && (
          <details>
            <summary>Timing and confidence</summary>
            {Object.entries(timing).map(([type, row]) => (
              <p key={type}>
                {type === "WRONG" ? "Incorrect" : "Correct"} ·{" "}
                {row?.median == null
                  ? "No timing data"
                  : Math.round(row.median) + "s median across " + row.n + " choices"}
              </p>
            ))}
            {Object.entries(confidence).map(([tag, row]) => (
              <p key={tag}>
                {tag === "FIFTY_FIFTY" ? "50–50" : tag} · {row.correct}/{row.n} correct
              </p>
            ))}
            {!Object.keys(confidence).length && <p>Tag your confidence during practice to see calibration.</p>}
            <p>Time includes reading and revisiting each question. Interruptions can affect the result.</p>
          </details>
        )}
        {Object.keys(subjects).length > 1 && (
          <details open>
            <summary>Subject breakdown</summary>
            {Object.entries(subjects).map(([name, row]) => (
              <p className="py-1 text-sm" key={name}>
                <b>{name}</b> · {row.n ? row.correct + "/" + row.n + " correct" : "No choices yet"} · {row.open}{" "}
                unresolved
              </p>
            ))}
          </details>
        )}
        {groups.map((row, i) => (
          <p className="py-2 text-sm" key={`${row.topic}-${i}`}>
            {row.topic} · {row.n ? row.correct + "/" + row.n + " correct" : "No answers"} · {pace(row)}
          </p>
        ))}
        {!submitted && (
          <details className="text-sm">
            <summary>How the test is sized</summary>
            <p>
              For a starting estimate we aim for 39 distinct choices, about ±15 percentage points under simple random
              sampling at 50% accuracy. We subtract prior choices and aim for at least 10 new items and one per topic,
              capped at 50. This gives a study check, not an exam score forecast.
            </p>
            <p>
              Requested {data.planned ?? 0} · available for this test {ids.length}. We cycle through topics, starting
              with recurring errors. Skips and blanks are tracked separately. The mock pace reference is 48 seconds per
              question.
            </p>
          </details>
        )}
      </details>
    </div>
  );
}

export function SessionAssessment({ sessionId }: { sessionId: string }) {
  const [retryToken, setRetryToken] = useState(0);
  const [state, setState] = useState<{
    sessionId: string;
    retryToken: number;
    data: AssessmentReport | null;
    errorMsg: string;
  } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    api
      .assessment(sessionId, controller.signal)
      .then((value) => {
        if (!active) return;
        if (value && value.stats) {
          setState({ sessionId, retryToken, data: value, errorMsg: "" });
        } else {
          const fallback = (value as unknown as { answer?: string } | undefined)?.answer;
          setState({
            sessionId,
            retryToken,
            data: null,
            errorMsg: fallback || "Report unavailable. Check Performance for the saved results.",
          });
        }
      })
      .catch((err) => {
        if (!active || (err instanceof Error && err.name === "AbortError")) return;
        setState({
          sessionId,
          retryToken,
          data: null,
          errorMsg: err instanceof Error ? err.message : "Report unavailable. Check Performance for the saved results.",
        });
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [sessionId, retryToken]);

  const loading = !state || state.sessionId !== sessionId || state.retryToken !== retryToken;
  const data = loading ? null : state.data;
  const errorMsg = loading ? "" : state.errorMsg;

  return (
    <section className="ef-surface p-5 space-y-4">
      <h2 className="font-bold text-xl">Diagnostic report</h2>
      {data ? (
        <AssessmentPanel data={data} submitted />
      ) : loading ? (
        <p role="status">Analysing responses…</p>
      ) : (
        <div className="space-y-3" role="alert">
          <p className="text-sm text-[var(--ef-muted)]">
            {errorMsg || "Report unavailable. Check Performance for the saved results."}
          </p>
          <button
            type="button"
            className="ef-btn-secondary text-xs"
            onClick={() => setRetryToken((t) => t + 1)}
          >
            Retry report
          </button>
        </div>
      )}
    </section>
  );
}
