"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import { BookmarkPlus, Check, Download, Volume2, VolumeX } from "lucide-react";
import { api } from "@/lib/api";
import type { TutorCard, TutorLanguage } from "@/lib/types";

const subscribeNoop = () => () => {};

export function FlashcardDeckPanel({
  cards,
  busy = false,
  language = "both",
  topicHint = "Study Tutor",
  onExportApkg,
}: {
  cards: TutorCard[];
  busy?: boolean;
  language?: TutorLanguage;
  topicHint?: string;
  onExportApkg: () => void;
}) {
  const isClient = useSyncExternalStore(
    subscribeNoop,
    () => true,
    () => false
  );
  const ttsSupported = isClient && typeof window !== "undefined" && "speechSynthesis" in window;

  const [round, setRound] = useState<number[] | null>(null);
  const [position, setPosition] = useState(0);
  const [missed, setMissed] = useState<number[]>([]);
  const [revealed, setRevealed] = useState(false);
  const activeCard = round ? cards[round[position]] : undefined;

  function startRound(indices: number[]) {
    if (ttsSupported) window.speechSynthesis.cancel();
    setRound(indices);
    setPosition(0);
    setMissed([]);
    setRevealed(false);
  }

  function rateCard(remembered: boolean) {
    if (!round || !revealed || !activeCard) return;
    if (!remembered) setMissed(prev => [...prev, round[position]]);
    setRevealed(false);
    setPosition(prev => prev + 1);
  }

  const [savingVault, setSavingVault] = useState(false);
  const [vaultSavedMsg, setVaultSavedMsg] = useState("");
  const [vaultError, setVaultError] = useState("");
  const [speakingIdx, setSpeakingIdx] = useState<number | null>(null);

  useEffect(() => {
    return () => {
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  if (!cards?.length) return null;

  const saveToVault = async () => {
    if (savingVault) return;
    setSavingVault(true);
    setVaultError("");
    setVaultSavedMsg("");
    try {
      const res = await api.executeTutorAction({
        action_id: `save-flashcards-${Date.now()}`,
        type: "SAVE_FLASHCARDS",
        label: `Save ${cards.length} flashcards`,
        summary: `Save ${cards.length} generated flashcards to Revision Vault`,
        payload: {
          topic: topicHint,
          cards: cards.map((c, idx) => ({
            card_id: c.card_id || `tutor-card-${Date.now()}-${idx}`,
            card_type: c.card_type || "CONTRAST_QA",
            front: c.front,
            back: c.back,
            tags: c.tags?.length ? c.tags : ["ExamForge", "Tutor"],
          })),
        },
      });
      if (!res.ok) {
        setVaultError(res.message || "Could not save flashcards to Revision Vault.");
        return;
      }
      setVaultSavedMsg(res.message || `Saved ${cards.length} flashcards to Revision Vault.`);
    } catch (e) {
      setVaultError(e instanceof Error ? e.message : "Could not save flashcards.");
    } finally {
      setSavingVault(false);
    }
  };

  const speakCard = (idx: number, card: TutorCard) => {
    if (!ttsSupported) return;
    const synth = window.speechSynthesis;
    if (speakingIdx === idx) {
      synth.cancel();
      setSpeakingIdx(null);
      return;
    }
    synth.cancel();
    const utter = new SpeechSynthesisUtterance(`${card.front}. Answer: ${card.back}`);
    utter.lang = language === "hi" ? "hi-IN" : "en-IN";
    utter.onend = () => setSpeakingIdx(null);
    utter.onerror = () => setSpeakingIdx(null);
    setSpeakingIdx(idx);
    synth.speak(utter);
  };

  return (
    <section className="space-y-3">
      <div className="flex flex-wrap gap-2">
        {round ? (
          <button type="button" className="ef-btn-secondary" onClick={() => setRound(null)}>Browse all cards</button>
        ) : (
          <button type="button" disabled={busy} className="ef-btn-primary" onClick={() => startRound(cards.map((_, i) => i))}>Practise recall</button>
        )}
      </div>
      {round && (
        <div className="ef-metric-card space-y-3">
          {activeCard ? <>
            <p className="text-sm text-[var(--ef-muted)]">Card {position + 1} of {round.length}</p>
            <h3 className="font-semibold">{activeCard.front}</h3>
            {revealed ? <>
              <p>{activeCard.back}</p>
              <div className="flex gap-2 flex-wrap">
                <button className="ef-btn-secondary" onClick={() => rateCard(false)}>Review again</button>
                <button className="ef-btn-primary" onClick={() => rateCard(true)}>Remembered</button>
              </div>
            </> : <button className="ef-btn-secondary" onClick={() => setRevealed(true)}>Reveal answer</button>}
          </> : <>
            <p role="status">Round complete. You recalled {round.length - missed.length} of {round.length} cards.</p>
            {missed.length > 0
              ? <button className="ef-btn-primary" onClick={() => startRound(missed)}>Practise missed cards ({missed.length})</button>
              : <button className="ef-btn-secondary" onClick={() => startRound(cards.map((_, i) => i))}>Practise the full deck again</button>}
          </>}
        </div>
      )}
      {!round && <div className="space-y-2">
        {cards.map((card, index) => (
          <details key={`${card.card_id || card.front}-${index}`} className="ef-metric-card">
            <summary className="cursor-pointer flex items-center justify-between gap-2">
              <span className="font-medium">{card.front}</span>
              {ttsSupported && (
                <button
                  type="button"
                  aria-label={speakingIdx === index ? "Stop reading card" : "Read card aloud"}
                  onClick={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    speakCard(index, card);
                  }}
                  className="text-[var(--ef-muted)] hover:text-[var(--st-primary-color)] p-1 shrink-0"
                >
                  {speakingIdx === index ? <VolumeX size={14} /> : <Volume2 size={14} />}
                </button>
              )}
            </summary>
            <p className="mt-3 text-sm leading-relaxed">{card.back}</p>
            {card.tags && card.tags.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {card.tags.map((tag) => (
                  <span key={tag} className="ef-badge text-[10px]">
                    {tag}
                  </span>
                ))}
              </div>
            )}
          </details>
        ))}
      </div>}

      {vaultError && (
        <p className="text-xs text-rose-300" role="alert">
          {vaultError}
        </p>
      )}
      {vaultSavedMsg && (
        <p className="text-xs text-emerald-300 inline-flex items-center gap-1" role="status">
          <Check size={13} /> {vaultSavedMsg}
        </p>
      )}

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          className="ef-btn-primary text-sm inline-flex items-center gap-1.5"
          disabled={busy || savingVault || Boolean(vaultSavedMsg)}
          onClick={() => void saveToVault()}
        >
          <BookmarkPlus size={15} />
          <span>{savingVault ? "Saving…" : vaultSavedMsg ? "Saved to Vault" : "Save to Revision Vault"}</span>
        </button>
        <button
          type="button"
          className="ef-btn-secondary text-sm inline-flex items-center gap-1.5"
          disabled={busy}
          onClick={onExportApkg}
        >
          <Download size={15} /> Download Anki deck
        </button>
      </div>
    </section>
  );
}
