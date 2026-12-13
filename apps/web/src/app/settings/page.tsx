"use client";

import { useEffect, useState } from "react";
import { RefreshCw, Save } from "lucide-react";
import { api } from "@/lib/api";
import type { SettingsPayload } from "@/lib/types";

export default function SettingsPage() {
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [dailyTarget, setDailyTarget] = useState(50);
  const [examDate, setExamDate] = useState("2027-01-17");
  const [shuffleOptions, setShuffleOptions] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .getSettings()
      .then((s) => {
        setSettings(s);
        setDailyTarget(s.daily_target);
        setExamDate(s.exam_date);
        setShuffleOptions(s.shuffle_options);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load settings"));
  }, []);

  const handleSave = async () => {
    setSavedMsg("");
    setError("");
    try {
      const updated = await api.updateSettings({
        daily_target: dailyTarget,
        exam_date: examDate,
        shuffle_options: shuffleOptions,
      });
      setSettings(updated);
      setSavedMsg("Settings saved.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Save failed");
    }
  };

  const handleSync = async () => {
    setSavedMsg("");
    try {
      const res = await api.syncLedger();
      setSavedMsg(`Ledger synced: ${res.status}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sync failed");
    }
  };

  return (
    <div className="space-y-6 max-w-2xl">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Settings & Ledger</h1>
        <p className="text-sm text-slate-400">
          Active backend: <strong className="text-indigo-300">{settings?.backend_mode || "Loading…"}</strong>
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}
      {savedMsg && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-sm text-emerald-200">
          {savedMsg}
        </div>
      )}

      <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-6 space-y-5">
        <div>
          <label className="block text-xs text-slate-400 mb-1.5">Daily Practice Goal (questions/day)</label>
          <input
            type="number"
            min={5}
            max={300}
            value={dailyTarget}
            onChange={(e) => setDailyTarget(Number(e.target.value))}
            className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
          />
        </div>

        <div>
          <label className="block text-xs text-slate-400 mb-1.5">Target Exam Date</label>
          <input
            type="date"
            value={examDate}
            onChange={(e) => setExamDate(e.target.value)}
            className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
          />
        </div>

        <label className="flex items-center gap-2.5 text-sm text-slate-200 cursor-pointer">
          <input
            type="checkbox"
            checked={shuffleOptions}
            onChange={(e) => setShuffleOptions(e.target.checked)}
          />
          <span>Shuffle options by default in Learn/QB sessions</span>
        </label>

        <div className="pt-2 flex flex-wrap gap-3 border-t border-slate-800">
          <button
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium"
          >
            <Save className="w-4 h-4" />
            <span>Save Preferences</span>
          </button>
          <button
            onClick={handleSync}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl border border-slate-700 hover:bg-slate-800 text-slate-200 text-sm"
          >
            <RefreshCw className="w-4 h-4" />
            <span>Push Sync Now</span>
          </button>
        </div>
      </div>
    </div>
  );
}
