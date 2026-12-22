"use client";

import { useEffect, useState } from "react";
import {
  Bot,
  Database,
  Download,
  RefreshCw,
  Save,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "@/lib/api";
import type { SettingsPayload } from "@/lib/types";

export default function SettingsPage() {
  function restore(s:SettingsPayload) {
        setDailyTarget(s.daily_target);
        setExamDate(s.exam_date);
        setDefaultUnseenFirst(s.default_unseen_first);
        setDefaultBlankPenalty(s.default_blank_penalty);
        setDefaultPaletteExpanded(s.default_palette_expanded);
        setShuffleOptions(s.shuffle_options);
        setTodaySubjects(s.today_subjects || []);
        setDisplayName(s.display_name || "");
        setFontScale(s.font_scale || "1.0");
        setStemLanguage(s.stem_language || "English");
        setReadingAppearance(s.reading_appearance || "System");
        setExamDensity(s.exam_density || "Comfortable");
        setShortcuts(s.shortcuts);
        setPracticePace(s.practice_pace);
        setFocusMode(s.focus_mode);
        setAiDeepModel(s.ai_deep_model || "gemini-4-hydrogen");
        setAiFastModel(s.ai_fast_model || "gemini-3.5-flash-lite");
  }
  const [settings, setSettings] = useState<SettingsPayload | null>(null);

  // Form state matching ui/page_settings.py
  const [dailyTarget, setDailyTarget] = useState(50);
  const [examDate, setExamDate] = useState("2027-01-17");
  const [defaultUnseenFirst, setDefaultUnseenFirst] = useState(true);
  const [defaultBlankPenalty, setDefaultBlankPenalty] = useState(false);
  const [defaultPaletteExpanded, setDefaultPaletteExpanded] = useState(true);
  const [shuffleOptions, setShuffleOptions] = useState(false);
  const [todaySubjects, setTodaySubjects] = useState<string[]>([]);

  const [displayName, setDisplayName] = useState("");
  const [fontScale, setFontScale] = useState("1.0");
  const [stemLanguage, setStemLanguage] = useState("English");
  const [readingAppearance, setReadingAppearance] = useState("System");
  const [examDensity, setExamDensity] = useState("Comfortable");
  const [shortcuts, setShortcuts] = useState(true);
  const [practicePace, setPracticePace] = useState(false);
  const [focusMode, setFocusMode] = useState(false);

  const [aiDeepModel, setAiDeepModel] = useState("gemini-4-hydrogen");
  const [aiFastModel, setAiFastModel] = useState("gemini-3.5-flash-lite");

  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");
  const [error, setError] = useState("");

  const [loadAttempt, setLoadAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    api
      .getSettings()
      .then((s) => {
        if (!active) return;
        setError("");
        setSettings(s);
        restore(s);
      })
      .catch((e) => { if (active) setError(e instanceof Error ? e.message : "Failed to load settings"); });
    return () => { active = false; };
  }, [loadAttempt]);

  const applyReadingPrefs = (appearance: string, scale: string) => {
    if (typeof document === "undefined") return;
    if (appearance === "Warm reading" || appearance === "High contrast") {
      document.documentElement.setAttribute("data-reading", appearance);
    } else {
      document.documentElement.removeAttribute("data-reading");
    }
    const px = (16 * (Number(scale) || 1)) + "px";
    document.documentElement.style.fontSize = px;
  };

  const toggleTodaySubject = (id: string) => {
    setTodaySubjects((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const changes = {
        daily_target: dailyTarget,
        exam_date: examDate,
        default_unseen_first: defaultUnseenFirst,
        default_blank_penalty: defaultBlankPenalty,
        default_palette_expanded: defaultPaletteExpanded,
        shuffle_options: shuffleOptions,
        today_subjects: todaySubjects,
        display_name: displayName,
        font_scale: fontScale,
        stem_language: stemLanguage,
        reading_appearance: readingAppearance,
        exam_density: examDensity,
        shortcuts,
        practice_pace: practicePace,
        focus_mode: focusMode,
        ai_deep_model: aiDeepModel,
        ai_fast_model: aiFastModel,
      };
  const dirty = !!settings && Object.entries(changes).some(([k,v])=>
    JSON.stringify(settings[k as keyof SettingsPayload]) !== JSON.stringify(v));
  useEffect(()=>{
    if(!dirty) return;
    const warn = (event:BeforeUnloadEvent)=>{ event.preventDefault(); event.returnValue=""; };
    function checkLink(event: MouseEvent) {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
      const link = event.target instanceof Element ? event.target.closest("a") : null;
      if (!link || link.target === "_blank" || link.hasAttribute("download") || link.pathname === location.pathname) return;
      if (!window.confirm("Leave settings and discard your unsaved changes?")) {
        event.preventDefault();
        event.stopPropagation();
      }
    }
    function saveShortcut(event:KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==="s" && document.documentElement.dataset.shortcuts!=="off") {
        event.preventDefault();
        if(!document.querySelector("dialog[open]")) document.getElementById("save-settings")?.click();
      }
    }
    window.addEventListener("beforeunload",warn);
    document.addEventListener("click",checkLink,true);
    document.addEventListener("keydown",saveShortcut);
    return ()=>{
      window.removeEventListener("beforeunload",warn);
      document.removeEventListener("click",checkLink,true);
      document.removeEventListener("keydown",saveShortcut);
    };
  },[dirty]);

  const handleSave = async () => {
    if (!settings || saving) return;
    if (!Number.isInteger(dailyTarget) || dailyTarget < 5 || dailyTarget > 300 || !examDate) {
      setSavedMsg("");
      setError("Choose a daily target between 5 and 300 questions and enter an exam date.");
      return;
    }
    setSaving(true);
    setSavedMsg("");
    setError("");
    try {
      const updated = await api.updateSettings(changes);
      setSettings(updated);
      applyReadingPrefs(readingAppearance, fontScale);
      document.documentElement.dataset.density = examDensity;
      document.documentElement.dataset.shortcuts = shortcuts ? "on" : "off";
      setSavedMsg("Settings saved across your workspace.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Save failed");
    } finally {
      setSaving(false);
    }
  };

  const handleSync = async () => {
    setSavedMsg("");
    setError("");
    try {
      const res = await api.syncLedger();
      setSavedMsg(`Ledger synced (${res.status} · ${res.last_sync_at})`);
      const fresh = await api.getSettings();
      setSettings(fresh);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sync failed");
    }
  };

  const handleClearCache = async () => {
    setSavedMsg("");
    setError("");
    try {
      await api.clearAiCache();
      setSavedMsg("AI Coach response cache cleared.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to clear AI cache");
    }
  };

  const ready = !!settings;
  useEffect(() => {
    if (ready && location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView({block:"center"});
  }, [ready]);

  if (!settings) return <div className="ef-settings space-y-5">
    <h1>Settings</h1>
    {error ? <div role="alert" className="ef-review-alert">
      {error}<button onClick={()=>{setError("");setLoadAttempt(n=>n+1);}}>Retry loading settings</button>
    </div> : <div role="status" className="ef-surface p-6 space-y-4">
      <p>Loading your preferences…</p>
      <div className="h-24 rounded-xl animate-pulse bg-[var(--ef-line)]"/>
    </div>}
  </div>;

  const opt = settings.opt_pacing;

  return (
    <div className="space-y-6 max-w-5xl ef-settings">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[2.15rem] font-extrabold tracking-tight leading-tight">Settings</h1>
          <p className="text-sm text-[var(--ef-muted)] mt-1">
            Set your daily goal, exam defaults and reading preferences.
          </p>
        </div>
        <button
          type="button"
          id="save-settings" title="Save settings (Ctrl or ⌘ S)" onClick={handleSave}
          disabled={saving || !settings}
          className="ef-btn-primary inline-flex items-center gap-2 text-sm"
        >
          <Save className="w-4 h-4" />
          {saving ? "Saving…" : "Save settings"}
        </button>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}
      {savedMsg && !dirty && (
        <div role="status" className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-sm text-emerald-200">
          {savedMsg}
        </div>
      )}

      <nav className="ef-sections" aria-label="Settings sections">
        <a href="#pacing">Daily goal</a><a href="#exam-defaults">Exam defaults</a>
        <a href="#reading">Reading &amp; profile</a><a href="#coach">AI coach</a><a href="#storage">Storage</a>
      </nav>
      {/* 2. Daily Pacing & Bank Progress */}
      <div className="ef-surface p-6 space-y-5">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal className="w-5 h-5 text-emerald-300" />
          <h2 id="pacing" className="text-lg font-bold">Daily goal and progress</h2>
        </div>

        {opt && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="ef-metric-card">
              <div className="text-[var(--ef-muted)]">Unique solved</div>
              <div className="text-base font-extrabold mt-1 tabular-nums">
                {opt.unique_solved} / {opt.total_bank}
              </div>
              <div className="text-[var(--ef-muted)] mt-0.5">{opt.pct_cleared.toFixed(1)}% cleared</div>
            </div>
            <div className="ef-metric-card">
              <div className="text-[var(--ef-muted)]">Days to exam</div>
              <div className="text-base font-extrabold mt-1 tabular-nums">{opt.days_remaining}d</div>
            </div>
            <div className="ef-metric-card">
              <div className="text-[var(--ef-muted)]">Due for review</div>
              <div className="text-base font-extrabold text-amber-300 mt-1 tabular-nums">
                {opt.due_review_count}
              </div>
            </div>
            <div className="ef-metric-card">
              <div className="text-[var(--ef-muted)]">Recommended pace</div>
              <div className="text-base font-extrabold text-indigo-300 mt-1 tabular-nums">
                {opt.recommended_daily_qs} Q/day
              </div>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <div className="flex items-center justify-between text-xs text-[var(--ef-muted)] mb-1.5">
              <label htmlFor="daily-goal">Daily practice goal (questions/day)</label>
              {settings?.recommended_daily_qs && (
                <button
                  type="button"
                  onClick={() => setDailyTarget(settings.recommended_daily_qs)}
                  className="text-indigo-300 hover:underline font-semibold"
                >
                  Use recommended ({settings.recommended_daily_qs})
                </button>
              )}
            </div>
            <input
              id="daily-goal" aria-label="Daily question goal" type="number"
              min={5}
              max={300}
              value={dailyTarget}
              onChange={(e) => setDailyTarget(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
            />
          </div>

          <div>
            <label htmlFor="target-date" className="block text-xs text-[var(--ef-muted)] mb-1.5">Target exam date</label>
            <input
              id="target-date" type="date"
              value={examDate}
              onChange={(e) => setExamDate(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
            />
          </div>
        </div>
      </div>

      {/* 3. Practice defaults */}
      <div className="ef-surface p-6 space-y-5">
        <div className="flex items-center gap-2.5">
          <ShieldCheck className="w-5 h-5 text-indigo-300" />
          <h2 id="exam-defaults" className="text-lg font-bold">Practice defaults</h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
          {[
            {
              label: "Prioritise unseen questions first",
              checked: defaultUnseenFirst,
              onChange: setDefaultUnseenFirst,
            },
            {
              label: "Enforce -1/3 negative marking on blanks",
              checked: defaultBlankPenalty,
              onChange: setDefaultBlankPenalty,
            },
            {
              label: "Expand question palette by default",
              checked: defaultPaletteExpanded,
              onChange: setDefaultPaletteExpanded,
            },
            {
              label: "Shuffle answer options (A-D)",
              checked: shuffleOptions,
              onChange: setShuffleOptions,
            },
          ].map((item) => (
            <label
              key={item.label}
              className="flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)]/50 cursor-pointer"
            >
              <input
                type="checkbox"
                checked={item.checked}
                onChange={(e) => item.onChange(e.target.checked)}
                className="rounded border-[var(--ef-line)] accent-[var(--st-primary-color)]"
              />
              <span>{item.label}</span>
            </label>
          ))}
        </div>

        {settings?.available_subjects && settings.available_subjects.length > 0 && (
          <div>
            <label className="block text-xs font-semibold text-[var(--ef-muted)] mb-2">
              Same-day two-subject drill (select up to 2 subjects)
            </label>
            <div className="flex flex-wrap gap-2">
              {settings.available_subjects.map((subj) => {
                const active = todaySubjects.includes(subj.id);
                return (
                  <button
                    key={subj.id} aria-pressed={active}
                    type="button"
                    onClick={() => toggleTodaySubject(subj.id)}
                    className={`px-3 py-1.5 rounded-full text-xs font-semibold border transition-colors ${
                      active
                        ? "bg-[var(--st-primary-color)] text-[#082c25] border-[var(--st-primary-color)]"
                        : "border-[var(--ef-line)] text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
                    }`}
                  >
                    {subj.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* 4. Profile, Reading & Exam Comfort + AI Coach */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="ef-surface p-6 space-y-4">
          <div className="flex items-center gap-2.5">
            <Sparkles className="w-5 h-5 text-indigo-300" />
            <h2 id="reading" className="text-lg font-bold">Profile and reading</h2>
          </div>

          <div>
            <label htmlFor="profile-name" className="block text-xs text-[var(--ef-muted)] mb-1.5">Display name</label>
            <input id="profile-name"
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="Optional name in sidebar"
              className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
            />
          </div>

          <div>
            <label className="block text-xs text-[var(--ef-muted)] mb-1.5">Text size</label>
            <div className="grid grid-cols-3 gap-1.5">
              {[
                { val: "0.9", label: "Compact" },
                { val: "1.0", label: "Standard" },
                { val: "1.15", label: "Large" },
              ].map((optScale) => (
                <button
                  key={optScale.val} aria-pressed={fontScale === optScale.val}
                  type="button"
                  onClick={() => {
                    setFontScale(optScale.val);
                    applyReadingPrefs(readingAppearance, optScale.val);
                  }}
                  className={`py-2 rounded-xl text-xs font-semibold border ${
                    fontScale === optScale.val
                      ? "bg-[var(--st-primary-color)] text-[#082c25] border-[var(--st-primary-color)]"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  {optScale.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs text-[var(--ef-muted)] mb-1.5">Reading appearance</label>
            <div className="grid grid-cols-3 gap-1.5">
              {["System", "Warm reading", "High contrast"].map((appMode) => (
                <button
                  key={appMode} aria-pressed={readingAppearance === appMode}
                  type="button"
                  onClick={() => {
                    setReadingAppearance(appMode);
                    applyReadingPrefs(appMode, fontScale);
                  }}
                  className={`py-2 rounded-xl text-xs font-semibold border ${
                    readingAppearance === appMode
                      ? "bg-[var(--st-primary-color)] text-[#082c25] border-[var(--st-primary-color)]"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  {appMode}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs text-[var(--ef-muted)] mb-1.5">Exam runner spacing</label>
            <div className="grid grid-cols-2 gap-1.5">
              {["Comfortable", "Compact"].map((d) => (
                <button
                  key={d} aria-pressed={examDensity === d}
                  type="button"
                  onClick={() => setExamDensity(d)}
                  className={`py-2 rounded-xl text-xs font-semibold border ${
                    examDensity === d
                      ? "bg-[var(--st-primary-color)] text-[#082c25] border-[var(--st-primary-color)]"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-2 pt-1 text-xs">
            {[
              { label: "Keyboard shortcuts (1-4, N, P, M, B)", val: shortcuts, set: setShortcuts },
              { label: "Show live practice pace chip", val: practicePace, set: setPracticePace },
              { label: "Focus mode during active exam", val: focusMode, set: setFocusMode },
            ].map((t) => (
              <label key={t.label} className="flex items-center gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={t.val}
                  onChange={(e) => t.set(e.target.checked)}
                  className="accent-[var(--st-primary-color)]"
                />
                <span>{t.label}</span>
              </label>
            ))}
          </div>
        </div>

        {/* AI coach · Gemini */}
        <div className="ef-surface p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Bot id="coach" className="w-5 h-5 text-emerald-300" />
              <h2 className="text-lg font-bold">AI coach · Gemini</h2>
            </div>
            <span className={`ef-badge ${settings?.gemini_connected ? "ef-badge-success" : "ef-badge-danger"}`}>
              {settings?.gemini_connected ? "Gemini Connected" : "Key Missing"}
            </span>
          </div>

          <div>
            <label htmlFor="deep-model" className="block text-xs text-[var(--ef-muted)] mb-1.5">Deep reasoning model</label>
            <select id="deep-model"
              value={aiDeepModel}
              onChange={(e) => setAiDeepModel(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
            >
              <option value="gemini-4-hydrogen">gemini-4-hydrogen</option>
              <option value="gemini-2.5-pro">gemini-2.5-pro</option>
              <option value="gemini-2.5-flash">gemini-2.5-flash</option>
            </select>
          </div>

          <div>
            <label htmlFor="fast-model" className="block text-xs text-[var(--ef-muted)] mb-1.5">Fast model</label>
            <select id="fast-model"
              value={aiFastModel}
              onChange={(e) => setAiFastModel(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
            >
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
              <option value="gemini-2.5-flash-lite">gemini-2.5-flash-lite</option>
              <option value="gemini-2.5-flash">gemini-2.5-flash</option>
            </select>
          </div>

          <div className="ef-metric-card flex items-center justify-between text-xs">
            <span className="text-[var(--ef-muted)]">AI Coach calls logged today</span>
            <strong className="text-base tabular-nums">{settings?.ai_usage_today ?? 0}</strong>
          </div>

          <button
            type="button"
            onClick={handleClearCache}
            className="ef-btn-secondary w-full inline-flex items-center justify-center gap-2 text-xs"
          >
            <Trash2 className="w-3.5 h-3.5" /> Clear AI response cache
          </button>
        </div>
      </div>

      {/* 1. Storage & GitHub Sync */}
      <div className="ef-surface p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Database className="w-5 h-5 text-indigo-300" />
            <h2 id="storage" className="text-lg font-bold">Storage and GitHub sync</h2>
          </div>
          <span className={`ef-badge ${settings?.is_postgres ? "ef-badge-success" : "ef-badge-warn"}`}>
            {settings?.backend_mode || "Loading…"}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="ef-metric-card">
            <div className="text-[var(--ef-muted)]">Save status</div>
            <div className="text-sm font-bold mt-1 truncate">{settings?.save_status || "—"}</div>
          </div>
          <div className="ef-metric-card">
            <div className="text-[var(--ef-muted)]">Last synced</div>
            <div className="text-sm font-bold mt-1 truncate">{settings?.last_sync_at || "—"}</div>
          </div>
          <div className="ef-metric-card">
            <div className="text-[var(--ef-muted)]">Recorded sessions</div>
            <div className="text-sm font-bold mt-1 tabular-nums">{settings?.sessions_count ?? 0}</div>
          </div>
          <div className="ef-metric-card">
            <div className="text-[var(--ef-muted)]">Total attempts</div>
            <div className="text-sm font-bold mt-1 tabular-nums">{settings?.attempts_count ?? 0}</div>
          </div>
        </div>

        {settings?.pg_error && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            Postgres note: {settings.pg_error}
          </div>
        )}

        <div className="flex flex-wrap gap-2.5">
          <button
            type="button"
            onClick={handleSync}
            className="ef-btn-secondary inline-flex items-center gap-2 text-xs"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Sync Ledger Now
          </button>
          <a
            href="/api/v1/settings/export-ledger-json"
            download="examforge_ledger.json"
            className="ef-btn-secondary inline-flex items-center gap-2 text-xs"
          >
            <Download className="w-3.5 h-3.5" /> Export Ledger JSON
          </a>
          <a
            href="/api/v1/settings/export-ledger-csv"
            download="examforge_attempts.csv"
            className="ef-btn-secondary inline-flex items-center gap-2 text-xs"
          >
            <Download className="w-3.5 h-3.5" /> Export Attempts CSV
          </a>
        </div>
      </div>

      {/* 5. Advanced: question-bank quality checks */}
      <details className="ef-surface p-5">
        <summary className="text-sm font-semibold cursor-pointer text-[var(--ef-muted)] hover:text-[var(--st-text-color)]">
          Advanced: question-bank quality checks (reference only)
        </summary>
        <div className="mt-4 space-y-3 text-xs">
          <div className="text-[var(--ef-muted)]">
            Saved classification overrides: <strong>{settings?.classification_overrides_count ?? 0}</strong>
          </div>
          {settings?.bank_quality ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
              {Object.entries(settings.bank_quality).map(([k, v]) => (
                <div key={k} className="ef-metric-card">
                  <div className="text-[var(--ef-muted)] truncate" title={k}>
                    {k.replaceAll("_", " ")}
                  </div>
                  <div className="text-sm font-bold mt-1 font-mono truncate">
                    {typeof v === "object" && v !== null ? JSON.stringify(v) : String(v)}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-[var(--ef-muted)]">No bank quality summary available.</div>
          )}
        </div>
      </details>
      {dirty && settings && <div className="ef-dirty">
        <strong role="status">{error || "Unsaved changes"}</strong>
        <button type="button" className="ef-btn-secondary" disabled={saving} onClick={()=>{
          restore(settings); applyReadingPrefs(settings.reading_appearance,settings.font_scale);
          setError(""); setSavedMsg("");
        }}>Undo changes</button>
        <button type="button" className="ef-btn-primary" disabled={saving} onClick={handleSave}>{saving?"Saving…":"Save"}</button>
      </div>}
    </div>
  );
}
