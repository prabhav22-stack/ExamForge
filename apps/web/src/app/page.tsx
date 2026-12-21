"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { tutorDestination } from "@/lib/tutorNavigation";
import Link from "next/link";
import { CalendarDays, ArrowUpRight, CheckCircle2, Play, Flame, BookOpen, ChartColumn, ListChecks, Crosshair, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession, WorkspaceOverview } from "@/lib/types";
import { ExamRunner } from "@/components/ExamRunner";
import { AreaLineChart, HorizontalBarChart } from "@/components/Charts";

export default function TodayPage() {
  const router = useRouter();
  const [data, setData] = useState<WorkspaceOverview | null>(null);
  const [day, setDay] = useState("");
  const [error, setError] = useState("");
  const [activeSession, setActiveSession] = useState<PracticeSession | null>(null);
  const [launching, setLaunching] = useState(false);
  const [progressTab, setProgressTab] = useState<"Accuracy" | "Subjects">("Accuracy");
  const [confirmDiscard, setConfirmDiscard] = useState(false);

  const load = () => {
    api
      .getOverview()
      .then(overview => { setData(overview); setError(""); })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load overview"));
  };

  useEffect(() => {
    // Wait until hydration before showing locally persisted progress.
    const cached = api.getCachedOverview();
    if (cached) queueMicrotask(() => setData(current => current ?? cached));
    load();
    const timer = setTimeout(() => api.prefetchPracticeFilters(), 350);
    return () => clearTimeout(timer);
  }, []);

  const launch = async (payload: Parameters<typeof api.startSession>[0]) => {
    setLaunching(true);
    setError("");
    try {
      const sess = await api.startSession(payload);
      setActiveSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start session");
    } finally {
      setLaunching(false);
    }
  };

  const launchDraft = async () => {
    setLaunching(true);
    try {
      setActiveSession(await api.resumeSession());
    } catch (error) {
      setError(error instanceof Error ? error.message : "Unable to resume");
    } finally {
      setLaunching(false);
    }
  };

  const discardDraft = async () => {
    const prevDraft = data?.active_draft ?? null;
    setConfirmDiscard(false);
    setData((prev) => (prev ? { ...prev, active_draft: null } : prev));
    try {
      await api.clearDraft();
    } catch (err) {
      setData((prev) => (prev ? { ...prev, active_draft: prevDraft } : prev));
      setError(err instanceof Error ? err.message : "Unable to discard draft");
    }
  };

  if (activeSession) {
    return (
      <ExamRunner key={activeSession.session_id}
        session={activeSession}
        onExit={() => {
          setActiveSession(null);
          load();
        }}
        onLaunchIds={(ids) => launch({ mode: "DAILY_SUBJECT_DRILL", question_ids: ids })}
      />
    );
  }

  if (!data && !error) {
    return (
      <div className="space-y-5 animate-pulse" aria-busy="true" aria-label="Loading your study plan">
        <div className="flex items-center justify-between gap-4">
          <div className="space-y-2">
            <div className="h-4 w-36 rounded bg-[var(--ef-line)]" />
            <div className="h-9 w-48 rounded-lg bg-[var(--ef-line)]" />
          </div>
          <div className="h-14 w-36 rounded-2xl bg-[var(--ef-line)]" />
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-[2.15fr_1fr] gap-5 items-start">
          <div className="space-y-5">
            <div className="ef-next-session h-48 opacity-80" />
            <div className="ef-surface p-6 h-56" />
          </div>
          <div className="space-y-5">
            <div className="ef-surface p-5 h-44" />
            <div className="ef-surface p-5 h-40" />
          </div>
        </div>
      </div>
    );
  }
  const pctGoal = data ? Math.min(100, Math.round((data.today_count * 100) / Math.max(1, data.daily_target))) : 0;
  const ceiling = Math.max(1, data?.daily_target || 50, ...(data?.activity_7d.map((d) => d.count) || [0]));
  const remainingSubject = data ? Math.max(0, data.routine_plan.same_day_target - data.split.same_day_done) : 0;
  const timedMixTarget = Math.max(50, data?.routine_plan.mixed_target || 50);
  const mixLeft = data ? Math.max(0, timedMixTarget - data.split.mixed_done) : timedMixTarget;
  const pending = Boolean(data?.active_draft);
  const accDaily = data?.trends?.accuracy_daily || [];
  const subjScores = data?.trends?.subject_scores || [];

  return (
    <div className="space-y-5">
      <header className="study-heading">
        <div>
          <div className="study-date"><CalendarDays size={16}/>{data?.today_pretty}</div>
          <h1>{data?.display_name ? `Welcome back, ${data.display_name}` : "Today"}</h1>
        </div>
        {data && (
          <Link href="/settings#target-date" className="exam-countdown"
            data-urgent={data.days_left <= 7} title="Edit your planning date">
            {data.days_left > 0 && <strong>{data.days_left}</strong>}
            <div>
              <b>{data.days_left < 0 ? "Update your target" : data.days_left === 0
                ? "Target day is here" : data.days_left === 1 ? "Day left" : "Days left"}</b>
              <span>Target &middot; {data.exam_date_pretty}</span>
            </div>
            <ArrowUpRight size={17} aria-hidden="true"/>
          </Link>
        )}
      </header>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
          {!data && <button className="ef-btn-secondary ml-3" onClick={load}>Retry loading plan</button>}
        </div>
      )}

      {/* 2-Column Main [2.15] + Side [1] */}
      <div className="grid grid-cols-1 lg:grid-cols-[2.15fr_1fr] gap-5 items-start">
        {/* Main Column */}
        <div className="space-y-5">
          {/* Active Draft Resume OR Next Session Hero */}
          {pending ? (
            <div className="ef-next-session ef-resume space-y-4">
              <div className="text-xs font-semibold uppercase tracking-wider text-[var(--st-primary-color)]">
                Continue studying
              </div>
              <h3 className="text-3xl font-bold tracking-tight">
                {String((data?.active_draft as Record<string, unknown>)?.mode || "Practice")
                  .toLowerCase()
                  .replaceAll("_", " ")
                  .replace(/\b\w/g, (c) => c.toUpperCase())
                  .replace("Ca ", "CA ")}
              </h3>
              <div className="text-xs text-[var(--ef-muted)]">
                Question {Number((data?.active_draft as Record<string, unknown>)?.current_index || 0) + 1} of{" "}
                {((data?.active_draft as Record<string, unknown>)?.question_ids as string[] | undefined)?.length || 0} ·{" "}
                {data?.save_status || "Saved"}
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <button onClick={launchDraft} disabled={launching} className="ef-btn-primary text-sm">
                  Resume session
                </button>
                {!confirmDiscard ? (
                  <button
                    onClick={() => setConfirmDiscard(true)}
                    className="text-sm text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
                  >
                    Discard session
                  </button>
                ) : (
                  <button onClick={discardDraft} className="ef-btn-secondary text-xs !border-rose-500/50 text-rose-300">
                    Confirm discard
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="ef-next-session space-y-4">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#c3c4ff]"><Sparkles size={15} className="inline mr-2"/>Recommended session</div>
              {data && data.due_revision_count > 0 ? (
                <>
                  <h3 className="text-[clamp(1.55rem,2.5vw,2.1rem)] font-bold tracking-[-0.04em] leading-tight max-w-[20ch]">
                    Review your mistakes
                  </h3>
                  <p className="text-sm text-[#e4e6ff] max-w-[36ch]">
                    {Math.min(30, data.due_revision_count)} due questions · Oldest first · Answers hidden until you check
                  </p>
                  <div className="flex flex-wrap gap-3 pt-1">
                    <button
                      disabled={launching}
                      onClick={() => launch({ pool: "REVISION", count: Math.min(30, data.due_revision_count) })}
                      className="px-4 py-2.5 rounded-xl bg-white text-[#282366] font-semibold text-sm hover:bg-[#e6eaff]"
                    >
                      Start revision
                    </button>
                    <button
                      disabled={launching}
                      onClick={() =>
                        launch({
                          mode: "DAILY_MIXED_CAPSULE",
                          pool: "PYQ",
                          count: mixLeft || timedMixTarget,
                          timed: true,
                          feedback: false,
                          enforce_blank_penalty: true,
                        })
                      }
                      className="px-4 py-2.5 rounded-xl bg-[#282366]/70 border border-white/40 text-white font-semibold text-sm hover:border-white"
                    >
                      Timed mix · {mixLeft || timedMixTarget} questions
                    </button>
                  </div>
                </>
              ) : remainingSubject > 0 && data ? (
                <>
                  <h3 className="text-[clamp(1.55rem,2.5vw,2.1rem)] font-bold tracking-[-0.04em] leading-tight">
                    {data.today_subjects.map((s,i) => <span className="block" key={s.id}>{i>0 && <span className="text-[var(--st-primary-color)]">+ </span>}{s.label}</span>)}
                  </h3>
                  <p className="text-sm text-[#e4e6ff]">
                    {remainingSubject} questions · About {Math.max(1, Math.round(remainingSubject * 0.85))} min
                  </p>
                  <div className="flex flex-wrap gap-3 pt-1">
                    <button
                      disabled={launching}
                      onClick={() =>
                        launch({
                          mode: "SAME_DAY_TWO_SUBJECT",
                          pool: "PYQ",
                          subjects: data.today_subjects.map((s) => s.id),
                          count: remainingSubject,
                        })
                      }
                      className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-white text-[#282366] font-semibold text-sm hover:bg-[#e6eaff]"
                    >
                      <Play className="w-4 h-4" />
                      <span>Start 2-Subject Check</span>
                    </button>
                    <button
                      disabled={launching}
                      onClick={() =>
                        launch({
                          mode: "DAILY_MIXED_CAPSULE",
                          pool: "PYQ",
                          count: mixLeft || timedMixTarget,
                          timed: true,
                          feedback: false,
                          enforce_blank_penalty: true,
                        })
                      }
                      className="px-4 py-2.5 rounded-xl bg-[#282366]/70 border border-white/40 text-white font-semibold text-sm hover:border-white"
                    >
                      Timed mix · {mixLeft || timedMixTarget} questions
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <h3 className="text-[clamp(1.55rem,2.5vw,2.1rem)] font-bold tracking-[-0.04em] leading-tight">
                    {mixLeft > 0 ? "Mixed practice" : "Daily plan complete"}
                  </h3>
                  <p className="text-sm text-[#e4e6ff]">
                    Timed practice across subjects · Review solutions after submission
                  </p>
                  <button
                    disabled={launching}
                    onClick={() =>
                      launch({
                        mode: "DAILY_MIXED_CAPSULE",
                        pool: "PYQ",
                        count: mixLeft || timedMixTarget,
                        timed: true,
                        feedback: false,
                        enforce_blank_penalty: true,
                      })
                    }
                    className="px-4 py-2.5 rounded-xl bg-white text-[#282366] font-semibold text-sm hover:bg-[#e6eaff]"
                  >
                    Timed mix · {mixLeft || timedMixTarget} questions
                  </button>
                </>
              )}
            </div>
          )}

          {/* Weekly Activity Card */}
          <section className="ef-desk ef-surface p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-bold flex items-center gap-2"><Sparkles size={18}/>Study Tutor</h2>
              <Link href="/guide" className="text-xs inline-flex items-center gap-1">All tools <ArrowUpRight size={14}/></Link>
            </div>
            <form className="flex items-center gap-2" onSubmit={event => {
              event.preventDefault();
              const prompt = new FormData(event.currentTarget).get("prompt");
              if (typeof prompt === "string" && prompt.trim()) router.push(tutorDestination(prompt));
            }}>
              <input name="prompt" maxLength={1200} required pattern=".*\S.*" aria-label="Ask Study Tutor"
                placeholder="Ask about BPSC…" className="flex-1 px-3"/>
              <button className="ef-btn-primary text-sm" type="submit">Ask <ArrowUpRight size={15}/></button>
            </form>
            <div className="flex flex-wrap gap-2 text-xs">
              <Link href="/guide?prompt=Explain+the+BPSC+exam+pattern">Exam pattern</Link>
              <Link href="/guide?prompt=Explain+negative+marking+and+Option+E">Marking rules</Link>
              <Link href="/guide?mode=My+progress&prompt=What+should+I+revise+next">My weak topics</Link>
              <Link href="/guide?prompt=I+have+30+minutes+for+Bihar+History">30 min sprint</Link>
            </div>
          </section>

          <div className="ef-surface p-5 sm:p-6 space-y-4">
            <div className="flex items-center justify-between text-xs text-[var(--ef-muted)]">
              <strong className="text-[1.15rem] text-[var(--st-text-color)]"><ChartColumn size={19} className="inline mr-2 text-[var(--st-primary-color)]"/>Study activity</strong>
              <span aria-live="polite">{day ? data?.activity_7d.filter(d=>d.date===day).map(d=> <span key={day}>{d.date_short || day} &middot; {d.count} questions</span>) : "Last 7 days"}</span>
            </div>
            <div className="text-sm text-[var(--ef-muted)]">
              <strong className="text-2xl text-[var(--st-text-color)] mr-1.5">
                {(data?.week_count ?? 0).toLocaleString()}
              </strong>
              question{data?.week_count === 1 ? "" : "s"} &middot; {data?.active_days_7d ?? 0} active day
              {data?.active_days_7d === 1 ? "" : "s"}
            </div>
            {data && data.week_count===0 ? <div className="ef-start"><p>Finish a set to start your weekly activity chart.</p><Link href="/practice">Choose a set →</Link></div> : <div className="ef-week pt-2">
              {(data?.activity_7d || []).map((d) => (
                <button type="button" aria-pressed={day===d.date} onClick={() => setDay(day===d.date ? "" : d.date)} key={d.date} title={`${d.date_short || d.date}: ${d.count} questions`}>
                  <b>{d.count}</b>
                  <div className="ef-track">
                    <i style={{ height: `${(d.count * 100) / ceiling}%` }} />
                  </div>
                  <span>{d.label}</span>
                </button>
              ))}
            </div>}
            <details className="pt-2 border-t border-[var(--ef-line)]">
              <summary className="cursor-pointer text-xs font-semibold text-[var(--ef-muted)] hover:text-[var(--st-text-color)]">
                12-week history
              </summary>
              <div className="mt-3 space-y-2">
                <div className="text-xs text-[var(--ef-muted)]">
                  Weekly goal {((data?.daily_target || 50) * 7).toLocaleString()} questions. Best day{" "}
                  {(data?.best_day_84d ?? 0).toLocaleString()} questions.
                </div>
                <div className="ef-calendar">
                  {(data?.activity_84d || []).map((d) => {
                    const lvl = d.count
                      ? Math.min(100, 28 + Math.floor((d.count * 72) / Math.max(1, data?.daily_target || 50)))
                      : 0;
                    return (
                      <span
                        key={d.date}
                        title={`${d.date_short || d.date} · ${d.count} questions`}
                        style={{ ["--level" as string]: `${lvl}%` }}
                      />
                    );
                  })}
                </div>
                <div className="text-xs text-[var(--ef-muted)]">
                  12 weeks · One column per week · Today is bottom right
                </div>
              </div>
            </details>
          </div>

          {/* Progress Trend Card */}
          {data && data.total_attempts > 0 && (
            <div className="ef-surface p-5 sm:p-6 space-y-4">
              <div className="flex items-center justify-between gap-3">
                <span className="text-sm font-semibold">Progress</span>
                <div className="flex gap-1.5">
                  {(["Accuracy", "Subjects"] as const).map((tab) => (
                    <button
                      key={tab}
                      onClick={() => setProgressTab(tab)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                        progressTab === tab
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                      }`}
                    >
                      {tab}
                    </button>
                  ))}
                </div>
              </div>
              {progressTab === "Accuracy" ? (
                accDaily.length > 0 ? (
                  <AreaLineChart
                    points={accDaily.map((p) => ({
                      label: p.day,
                      value: p.accuracy_pct,
                      note: `${p.count} answers`,
                    }))}
                  />
                ) : (
                  <div className="text-xs text-[var(--ef-muted)]">
                    Choose an answer and finish a session to see accuracy here.
                  </div>
                )
              ) : subjScores.length > 0 ? (
                <HorizontalBarChart
                  rows={subjScores.map((s) => ({
                    label: s.subject_name,
                    value: s.accuracy_pct,
                    note: `${s.count} answers`,
                  }))}
                />
              ) : (
                <div className="text-xs text-[var(--ef-muted)]">No subject answers yet.</div>
              )}
            </div>
          )}

          {/* Recent Sessions */}
          {data && data.recent_sessions.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-lg font-bold">Recent sessions</h3>
              <div className="space-y-1.5 text-sm">
                {data.recent_sessions.map((s) => (
                  <div key={s.session_id}>
                    <strong>{s.mode_label}</strong> &middot; {s.date} &middot; {s.correct} of {s.total_questions} correct
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right Side Column */}
        <div className="space-y-5">
          <Link href="/syllabus?tab=Score+plan" className="ef-surface p-4 flex items-center gap-3 hover:border-[var(--st-primary-color)]">
            <Crosshair className="text-[var(--st-primary-color)]" size={22}/>
            <div><strong className="block">100 / 110 score plan</strong>
              <span className="text-xs text-[var(--ef-muted)]">Check readiness and marks needed</span></div>
            <ArrowUpRight className="ml-auto" size={16}/>
          </Link>
          {/* Daily Goal Ring Card */}
          <div className="goal-summary ef-surface p-5 space-y-4">
            <div className="flex items-center gap-4">
              <div className="ef-ring" style={{ ["--fill" as string]: `${pctGoal}%` }}>
                <b>{pctGoal}%</b>
              </div>
              <div>
                <strong className="text-[1.15rem] block">Daily goal</strong>
                <div className="text-sm text-[var(--ef-muted)]">
                  {(data?.today_count ?? 0).toLocaleString()} / {(data?.daily_target ?? 50).toLocaleString()} questions
                </div>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3 pt-4 border-t border-[var(--ef-line)]">
              <div className="text-xs text-[var(--ef-muted)]">
                <Flame size={16} className="inline text-orange-400 mr-1"/> Study streak
                <strong className="block text-xl text-[var(--st-text-color)] mt-1">
                  {data?.streak_days ?? 0} day{data?.streak_days === 1 ? "" : "s"}
                </strong>
              </div>
              <div className="text-xs text-[var(--ef-muted)]">
                <BookOpen size={16} className="inline text-violet-400 mr-1"/> Due for review
                <strong className="block text-xl text-[var(--st-text-color)] mt-1">
                  {(data?.due_revision_count ?? 0).toLocaleString()}
                </strong>
              </div>
            </div>
            {pctGoal === 100 && (
              <div className="flex items-center gap-2 rounded-xl bg-emerald-500/15 border border-emerald-500/40 px-3 py-2 text-xs text-emerald-300 font-semibold">
                <CheckCircle2 className="w-4 h-4" />
                <span>Daily goal reached</span>
              </div>
            )}
          </div>

          {/* Daily Plan Breakdown Card */}
          <div className="ef-surface p-5 space-y-3.5">
            <h3 className="text-lg font-bold"><ListChecks size={19} className="inline mr-2 text-[var(--st-primary-color)]"/>Daily plan</h3>
            {data && (
              <>
                {[
                  {
                    name: "Subject practice",
                    done: data.split.same_day_done,
                    target: data.routine_plan.same_day_target,
                  },
                  {
                    name: "Timed practice",
                    done: data.split.mixed_done,
                    target: timedMixTarget,
                  },
                ]
                  .filter((x) => x.target > 0)
                  .map((item) => (
                    <div key={item.name} className="space-y-1">
                      <div className="flex justify-between text-sm font-medium pb-1">
                        {item.name}<span className="text-[var(--ef-muted)] tabular-nums">{item.done} / {item.target}</span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-[var(--ef-line)] overflow-hidden">
                        <div
                          className="h-full bg-[var(--st-primary-color)]"
                          style={{ width: `${Math.min(100, (item.done * 100) / Math.max(1, item.target))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                <div className="text-xs text-[var(--ef-muted)]">
                  {data.split.ca_lab_done} current affairs questions today &middot;{" "}
                  {data.seen_pyq_count.toLocaleString()} of {data.pyq_bank_size.toLocaleString()} questions seen
                </div>
                {data.mocks.past_count > 0 && (
                  <div className="ef-metric-card mt-2">
                    <div className="text-xs text-[var(--ef-muted)]">Last 5 past-paper mocks &middot; /150</div>
                    <div className="text-2xl font-bold mt-1">{data.mocks.past_avg_last5?.toFixed(1)}</div>
                    <div className="text-xs text-[var(--ef-muted)] mt-1">
                      Personal best (past papers) &middot; {data.mocks.past_best?.toFixed(1)} / 150
                    </div>
                  </div>
                )}
                {data.mocks.reconstructed_count > 0 && (
                  <div className="text-xs text-[var(--ef-muted)]">
                    Reconstructed mocks &middot; best {data.mocks.reconstructed_best?.toFixed(1)} / 150 over{" "}
                    {data.mocks.reconstructed_count} attempt(s) — mixed years, excluded from the past-paper average.
                  </div>
                )}
              </>
            )}
          </div>

          {/* CA Pattern Lab Quick Button */}
          {!pending && data && data.fresh_ca_count > 0 && (
            <button
              disabled={launching}
              onClick={() => launch({ mode: "CA_PATTERN_LAB", pool: "CA", count: 15 })}
              className="ef-btn-secondary w-full text-sm"
            >
              CA Pattern Lab &middot; {Math.min(15, data.fresh_ca_count)} updated questions
            </button>
          )}

          {/* Where to Focus */}
          {data && data.where_to_focus.length > 0 && (
            <div className="ef-surface p-5 space-y-3">
              <h3 className="text-lg font-bold"><Crosshair size={19} className="inline mr-2 text-[var(--st-primary-color)]"/>Where to focus</h3>
              {data.where_to_focus.map((u) => (
                <div key={u.unit_id} className="flex items-center justify-between gap-2 text-sm">
                  <div>
                    <strong>{u.unit_name}</strong> &middot; {u.missed} missed
                  </div>
                  <button
                    disabled={pending || launching}
                    onClick={() =>
                      launch({ mode: "DAILY_SUBJECT_DRILL", pool: "PYQ", units: [u.unit_id], count: 10 })
                    }
                    className="ef-btn-secondary !min-h-8 !px-3 text-xs shrink-0"
                  >
                    Practise
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
