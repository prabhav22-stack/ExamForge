"use client";

import { useRef, useState } from "react";
import { tutorDestination } from "@/lib/tutorNavigation";
import { useRouter } from "next/navigation";
import { ArrowUpRight, BookOpen, Bookmark, Clock, Home, ListChecks, Search, Settings, Sparkles, TrendingUp, X } from "lucide-react";

const destinations = [
  { label: "Today's plan", href: "/", icon: Home },
  { label: "Practice questions", href: "/practice", icon: ListChecks },
  { label: "Start a mock test", href: "/practice?quick=Mock+tests", icon: Clock },
  { label: "Study Tutor", href: "/guide", icon: Sparkles },
  { label: "Revision vault", href: "/revision", icon: Bookmark },
  { label: "Bookmarks", href: "/revision?quick=Bookmarked", icon: Bookmark },
  { label: "Personal notes", href: "/revision?quick=Personal+notes", icon: BookOpen },
  { label: "Score plan · 100 / 110 marks", href: "/syllabus?tab=Score+plan", icon: TrendingUp },
  { label: "Syllabus · Unit priorities", href: "/syllabus", icon: BookOpen },
  { label: "Forecast lab", href: "/syllabus?tab=72nd+forecast", icon: TrendingUp },
  { label: "Study planner", href: "/syllabus?tab=Study+planner", icon: ListChecks },
  { label: "Past papers", href: "/practice?quick=Past+papers", icon: Clock },
  { label: "Performance", href: "/performance", icon: TrendingUp },
  { label: "Settings", href: "/settings", icon: Settings },
];

export function WorkspaceSearch() {
  const ref = useRef<HTMLDialogElement>(null);
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const term = query.trim();
  const words = term.toLowerCase().split(/\s+/);
  const matches = destinations.filter(item => words.every(word =>
    (item.label+" "+item.href).toLowerCase().includes(word)));
  const actions = term ? [
    ...matches,
    ...(term.length > 1 ? [{ label: "Find questions about “" + term + "”", href: "/practice?q=" + encodeURIComponent(term), icon: Search }] : []),
    { label: "Ask Study Tutor about “" + term + "”", href: "ask", icon: Sparkles },
    { label: "Get revision notes on “" + term + "”", href: "notes", icon: BookOpen },
    { label: "Search syllabus for “" + term + "”", href: "/syllabus?q=" + encodeURIComponent(term), icon: ListChecks },
  ] : destinations;
  function open(href: string) {
    ref.current?.close();
    router.push(href === "notes" ? tutorDestination(term)+"&mode=Notes" : href === "ask" ? tutorDestination(term) : href);
  }
  return <>
    <button id="workspace-search" type="button" className="ef-search" aria-haspopup="dialog"
      aria-label="Search questions, ask Study Tutor or go to a page"
      onClick={() => {
        setQuery(""); setIndex(0);
        ref.current?.showModal();
        ref.current?.querySelector("input")?.focus();
        ref.current?.querySelector("[role=listbox]")?.scrollTo(0,0);
      }}>
      <Search size={16}/><span className="hidden sm:inline">Search or jump to…</span>
      <span className="sm:hidden">Search</span><kbd className="ef-keys hidden sm:block ml-auto">Ctrl K</kbd>
    </button>
    <dialog className="ef-commands" aria-label="Quick search" ref={ref}
      onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
      <div>
        <div className="flex items-center gap-3 p-4 border-b border-[var(--ef-line)]">
          <Search size={20}/>
          <input role="combobox" aria-expanded="true" aria-controls="results" aria-activedescendant={"result-" + index}
            aria-label="Search the workspace" className="flex-1" placeholder="Enter a topic, question or page…" maxLength={250}
            value={query} onChange={e => { setQuery(e.target.value); setIndex(0); ref.current?.querySelector("[role=listbox]")?.scrollTo(0,0); }}
            onKeyDown={e => {
              if (e.nativeEvent.isComposing) return;
              if (e.key === "Enter") open(actions[index].href);
              if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                e.preventDefault();
                const next = (index + (e.key === "ArrowDown" ? 1 : -1) + actions.length) % actions.length;
                setIndex(next);
                document.getElementById("result-" + next)?.scrollIntoView({ block: "nearest" });
              }
            }}/>
          <button aria-label="Close search" onClick={() => ref.current?.close()}><X size={18}/></button>
        </div>
        <div id="results" role="listbox" aria-label="Suggestions">
          {actions.map(({ label, href, icon: Icon }, i) =>
            <button key={href} type="button" id={"result-" + i} role="option" aria-selected={i === index} tabIndex={-1}
              onMouseMove={() => setIndex(i)} onClick={() => open(href)}>
              <Icon size={17}/><span className="truncate">{label}</span><ArrowUpRight className="ml-auto" size={15}/>
            </button>)}
        </div>
        <p className="hidden sm:block px-5 py-3 text-xs text-[var(--ef-muted)]">↑ ↓ Navigate　 Enter Open　 Esc Close</p>
      </div>
    </dialog>
  </>;
}
