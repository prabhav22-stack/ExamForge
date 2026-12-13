"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import type { QuestionCard } from "@/lib/types";

type Variant = {
  stem: string;
  option_a: string;
  option_b: string;
  option_c: string;
  option_d: string;
  correct_option: string;
  explanation: string;
};

export function ReviewTools({ q, session, language, answer }: {
  q: QuestionCard; session: string; language: string; answer: string;
}) {
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [variants, setVariants] = useState<Variant[]>([]);
  const [update, setUpdate] = useState<Record<string, unknown>>();
  async function run(action: () => Promise<void>) {
    setBusy(true);
    setStatus("");
    try { await action(); }
    catch (e) { setStatus(e instanceof Error ? e.message : "Please try again."); }
    finally { setBusy(false); }
  }
  function record(values: Record<string,string>) {
    return run(async () => {
      await api.reflect({question_id: q.question_id, session_id: session, language, order: q.option_order, ...values});
      setStatus("Saved to your ledger");
    });
  }
  return <div className="space-y-3 text-sm">
    {!answer && <label className="flex flex-wrap gap-2 items-center">Why left blank?
      <select disabled={busy} className="ef-btn-secondary" defaultValue="" onChange={e => record({reason:e.target.value})}>
        <option value="" disabled>Choose a reason</option>
        <option>Ran out of time</option><option>Couldn’t find the pattern</option><option>Left for later</option>
      </select>
    </label>}
    <div className="flex gap-2 flex-wrap">
      <button className="ef-btn-secondary" disabled={busy} onClick={() => run(async () => {
        const pick = answer === q.correct_option || answer === "SKIP" ? "" : answer;
        const data = await api.aiTrapTwins(q.question_id, pick ? (q.option_order["ABCD".indexOf(pick)] || pick) : "");
        setVariants(data.variants as Variant[]);
      })}>Generate similar questions</button>
      {q.subject_id === "CURRENT_AFFAIRS" && <button className="ef-btn-secondary" disabled={busy}
        onClick={() => run(async () => setUpdate(await api.aiCaUpdate(q.question_id)))}>Check current facts</button>}
      <button className="ef-btn-secondary" disabled={busy} onClick={() => run(async () => {
        await api.upsertVault({question_id:q.question_id, bookmarked:true});
        setStatus("Saved for revision");
      })}>Save for revision</button>
    </div>
    {variants.map((v,i) => <article key={i} className="ef-metric-card space-y-2">
      <strong>{v.stem}</strong>
      <ol className="list-[upper-alpha] pl-6">{[v.option_a,v.option_b,v.option_c,v.option_d].map((option,n) => <li key={n}>{option}</li>)}</ol>
      <details><summary>Show generated answer</summary>{v.correct_option}. {v.explanation}</details>
    </article>)}
    {update && <div className="ef-metric-card">
      <strong>{update.confidence_note === "VERIFIED_SEARCH" ? "Search result" : "Check against the original source"}</strong>
      <p>{String(update.updated_2026_27_fact)}</p>
      {((update.sources || []) as {url:string;title:string}[]).map(source => /^https:\/\//.test(source.url) &&
        <a className="block underline" key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.title}</a>)}
    </div>}
    <details><summary className="cursor-pointer">Report a problem</summary>
      <form className="flex gap-2 flex-wrap py-3" onSubmit={event => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        record({problem:String(form.get("problem")),field:String(form.get("field"))});
      }}>
        <select className="ef-btn-secondary" name="problem" aria-label="Problem">
          <option>Garbled text</option><option>Wrong key</option><option>Conflicting explanation</option><option>Missing figure or table</option>
        </select>
        <select className="ef-btn-secondary" name="field" aria-label="Affected field">
          <option>Question</option>{Object.keys(q.options).map(key => <option key={key}>Option {key}</option>)}
          <option>Answer key</option><option>Explanation</option>
        </select>
        <button className="ef-btn-primary" disabled={busy}>Save report</button>
      </form>
    </details>
    <p role="status">{busy ? "Working…" : status}</p>
  </div>;
}

export function Debrief({ session }: { session:string }) {
  const [data, setData] = useState<Record<string,string>>();
  const [status,setStatus] = useState("");
  const [busy,setBusy] = useState(false);
  return <section className="ef-surface p-4 space-y-2">
    {data ? <><strong>{data.headline_verdict}</strong><p>{data.biggest_leak}</p><p>{data.pacing_and_guessing_note}</p>
      <p><b>Next 15 minutes</b> · {data.next_15min_action}</p></> :
      <button className="ef-btn-secondary" disabled={busy} onClick={async () => {
        setBusy(true);
        setStatus("");
        try {setData(await api.debrief(session));}
        catch (e) {setStatus(e instanceof Error ? e.message : "Please retry.");}
        finally {setBusy(false);}
      }}>{busy ? "Reviewing your session…" : "Get Gemini feedback"}</button>}
    {status && <p role="status">{status}</p>}
  </section>;
}
