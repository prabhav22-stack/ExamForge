"use client";

import { WorkspaceSearch } from "./WorkspaceSearch";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  ArrowUp, Crosshair, Sparkles,
  Bookmark,
  BookmarkCheck,
  BookOpen,
  History,
  Home,
  MoreHorizontal,
  PanelLeftClose,
  PanelLeftOpen,
  PenSquare,
  StickyNote,
  Timer,
  TrendingUp,
  SlidersHorizontal,
} from "lucide-react";
import { api } from "@/lib/api";

function subscribeSidebar(refresh: () => void) {
  window.addEventListener("storage", refresh);
  const tablet = window.matchMedia("(min-width: 768px) and (max-width: 1023px)");
  tablet.addEventListener("change", refresh);
  return () => {
    window.removeEventListener("storage", refresh);
    tablet.removeEventListener("change", refresh);
  };
}
function savedCompact() {
  const tablet = window.matchMedia("(min-width: 768px) and (max-width: 1023px)").matches;
  try {
    const preference = localStorage.getItem("examforge.sidebar.compact");
    return preference === null ? tablet : preference === "true";
  } catch { return tablet; }
}

function BookMark() {
  return <svg aria-hidden="true" width="34" height="34" viewBox="0 0 36 36" fill="none">
    <path d="M3 7l13 5v19L3 26z" fill="#57d5bd"/>
    <path d="M19 12l14-5v19l-14 5z" fill="#b2f5df"/>
    <path d="M8 3l10 4 10-4M8 14l4 1.5M8 19l4 1.5M24 15l5-2M24 20l5-2" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
  </svg>;
}

function BackToTop() {
  const [visible,show] = useState(false);
  useEffect(()=>{
    const update = () => show(window.scrollY > window.innerHeight);
    update();
    window.addEventListener("scroll",update,{passive:true});
    return ()=>window.removeEventListener("scroll",update);
  },[]);
  return visible ? <button type="button" className="ef-top" aria-label="Back to top" title="Back to top"
    onClick={()=>{document.getElementById("workspace-content")?.focus({preventScroll:true});window.scrollTo(0,0);}}>
    <ArrowUp size={19}/></button> : null;
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const saved = useSyncExternalStore(subscribeSidebar, savedCompact, () => false);
  const [override, setCompact] = useState<boolean>();
  const compact = override ?? saved;
  const [moreOpen, setMoreOpen] = useState(false);
  const [dueCount, setDueCount] = useState(0);
  const [displayName, setDisplayName] = useState("");
  const [examRunning, setExamRunning] = useState(false);

  const mobileNav = useRef<HTMLElement>(null);
  const moreButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!moreOpen) return;
    const dismiss = (event: PointerEvent) => {
      if (!mobileNav.current?.contains(event.target as Node)) setMoreOpen(false);
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [moreOpen]);

  useEffect(() => {
    let active = true;
    api
      .getSettings()
      .then((s) => {
        if (!active) return;
        setDueCount(s.opt_pacing.due_review_count);
        setDisplayName(s.display_name);
        const doc = document.documentElement;
        doc.style.fontSize = (16 * (Number(s.font_scale) || 1)) + "px";
        doc.dataset.density = s.exam_density;
        doc.dataset.shortcuts = s.shortcuts ? "on" : "off";
        if (s.reading_appearance && s.reading_appearance !== "System") {
          document.documentElement.setAttribute("data-reading", s.reading_appearance);
        } else {
          document.documentElement.removeAttribute("data-reading");
        }
      })
      .catch(() => {});

    return () => { active = false; };
  }, [pathname]);

  useEffect(() => {
    const onExamState = (ev: Event) => {
      const detail = (ev as CustomEvent<{ active: boolean }>).detail;
      setExamRunning(Boolean(detail?.active));
    };
    window.addEventListener("examforge:runner-state", onExamState);
    return () => window.removeEventListener("examforge:runner-state", onExamState);
  }, []);

  useEffect(() => {
    const shortcuts = (e: KeyboardEvent) => {
      if (e.key === "Escape" && moreOpen) { setMoreOpen(false); moreButton.current?.focus(); }
      if (document.documentElement.dataset.shortcuts !== "off" && !examRunning && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        document.getElementById("workspace-search")?.click();
      }
    };
    window.addEventListener("keydown", shortcuts);
    return () => window.removeEventListener("keydown", shortcuts);
  }, [examRunning, moreOpen]);
  const primary = [
    { href: "/", label: "Today", icon: Home },
    { href: "/practice", label: "Practice", icon: PenSquare },
    { href: "/performance", label: "Performance", icon: TrendingUp },
    { href: "/revision", label: dueCount > 0 ? `Revision · ${dueCount}` : "Revision", icon: BookmarkCheck },
  ];

  const isMoreActive = pathname === "/guide" || pathname.startsWith("/syllabus") || pathname.startsWith("/settings");

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[var(--st-background-color)] text-[var(--st-text-color)]">
      <a href="#workspace-content" className="ef-skip-link">Skip to content</a>
      {/* Desktop Sidebar — matches .st-key-study_nav */}
      <aside aria-label="Study navigation" data-compact={compact}
        className={`${examRunning ? "hidden" : "hidden md:flex"} md:flex-col md:fixed md:inset-y-0 border-r border-[var(--ef-line)] bg-[var(--ef-panel)] transition-all duration-150 z-30 ${
          compact ? "w-20 px-2.5 py-3" : "w-60 px-4 py-5"
        }`}
      >
        {/* Brand */}
        <div className={`flex items-center gap-2.5 mb-5 ${compact ? "justify-center" : "px-2"}`}>
          <Link href="/" aria-label="ExamForge home" className="flex items-center gap-2.5">
            <BookMark/>{!compact && <span className="font-bold text-[1.22rem] tracking-tight">ExamForge</span>}
          </Link>
        </div>

        {/* Primary Links */}
        <nav className="space-y-1">
          {primary.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || (href !== "/" && pathname.startsWith(href));
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                aria-label={label} title={label}
                className={`flex items-center gap-3 px-3 py-2 rounded-xl text-sm transition-colors ${
                  compact ? "justify-center px-0" : ""
                } ${
                  active
                    ? "bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-bold"
                    : "text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] font-medium"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!compact && <span className="truncate">{href === "/revision" ? "Revision" : label}</span>}
                {!compact && href === "/revision" && dueCount > 0 && <span className="due-pill">{dueCount}</span>}
              </Link>
            );
          })}

          <Link href="/guide" aria-label="Study Tutor" title="Study Tutor" aria-current={pathname === "/guide" ? "page" : undefined}
            className={`flex items-center gap-3 rounded-xl py-2 text-sm ${compact ? "justify-center" : "px-3"}`}>
            <Sparkles size={16} className="text-current"/>{!compact && "Study Tutor"}
          </Link>
          <Link href="/syllabus" aria-label="Syllabus" title="Syllabus"
            aria-current={pathname.startsWith("/syllabus") ? "page" : undefined}
            className={`flex items-center gap-3 rounded-xl py-2 text-sm ${compact ? "justify-center" : "px-3"}`}>
            <BookOpen size={16}/>{!compact && "Syllabus"}
          </Link>
        </nav>

        {/* QUICK ACCESS */}
        <div className="rail-shortcuts mt-6 pt-4 border-t border-[var(--ef-line)] space-y-1 flex-1">
          {!compact && (
            <div className="px-3 pb-1 text-[0.7rem] font-semibold tracking-wider text-[var(--ef-muted)] uppercase">
              QUICK ACCESS
            </div>
          )}
          {[
            { href: "/syllabus?tab=Score+plan", label: "Score plan", icon: Crosshair },
            { href: "/practice?quick=Mock+tests", label: "Mock tests", icon: Timer },
            { href: "/practice?quick=Past+papers", label: "Past papers", icon: History },
            { href: "/revision?quick=Bookmarked", label: "Bookmarked", icon: Bookmark },
            { href: "/revision?quick=Personal+notes", label: "Personal notes", icon: StickyNote },
          ].map(({ href, label, icon: Icon }) => (
            <Link
              key={label}
              href={href}
              aria-label={label} title={label}
              className={`flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] transition-colors ${
                compact ? "justify-center px-0" : ""
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              {!compact && <span>{label}</span>}
            </Link>
          ))}
        </div>

        <div className="rail-footer">
          <Link href="/settings" title="Settings" aria-current={pathname === "/settings" ? "page" : undefined}>
            <SlidersHorizontal size={17}/>
            {!compact && <span className="truncate">{displayName || "Settings"}</span>}
          </Link>
          <button type="button" aria-label={compact ? "Expand sidebar" : "Collapse sidebar"}
            onClick={() => {
              setCompact(!compact);
              try { localStorage.setItem("examforge.sidebar.compact", String(!compact)); } catch {}
            }}>
            {compact ? <PanelLeftOpen size={17}/> : <PanelLeftClose size={17}/>}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main
        className={examRunning ? "flex-1 min-w-0" : `flex-1 min-w-0 pb-24 md:pb-12 transition-all duration-150 ${
          compact ? "md:pl-20" : "md:pl-60"
        }`}
      >
        {!examRunning && <header className="ef-toolbar">
          <Link href="/" className="flex gap-2 items-center font-bold"><span className="md:hidden"><BookMark/></span>
            <span className="md:hidden">ExamForge</span><span className="hidden md:inline">72nd BPSC Prelims</span>
          </Link>
          <WorkspaceSearch />
          {pathname !== "/guide" && <Link className="ef-tutor-link" aria-label={pathname.startsWith("/performance") ? "Get advice" : pathname.startsWith("/revision") ? "Quiz me" : "Ask tutor"} href={
            pathname.startsWith("/performance") ? "/guide?mode=My+progress&prompt=Which+topics+cost+me+marks" :
            pathname.startsWith("/revision") ? "/guide?prompt=Quiz+me+on+due+questions" :
            pathname.startsWith("/syllabus") ? "/guide?prompt=Explain+the+BPSC+Prelims+syllabus" :
            "/guide"
          }><Sparkles size={16}/><span>{pathname.startsWith("/performance") ? "Get advice" : pathname.startsWith("/revision") ? "Quiz me" : "Ask tutor"}</span></Link>}
          <Link className="hidden sm:flex gap-2 items-center" href="/settings" aria-label="Settings"><SlidersHorizontal size={18}/></Link>
        </header>}
        <div id="workspace-content" tabIndex={-1} className={examRunning ? "max-w-6xl mx-auto px-3 sm:px-6 py-3" : "max-w-[1180px] mx-auto px-4 sm:px-8 pt-5 md:pt-6"}>{children}</div>
        {!examRunning && <BackToTop key={pathname}/>}
      </main>

      {/* Mobile Bottom Nav */}
      <nav ref={mobileNav} aria-label="Mobile study navigation" hidden={examRunning} className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-[var(--ef-line)] bg-[var(--ef-panel)]/95 backdrop-blur grid grid-cols-5 py-1.5">
        {primary.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(href));
          return (
            <Link
              key={href}
              href={href}
              aria-current={active ? "page" : undefined}
              onClick={() => setMoreOpen(false)}
              className={`flex flex-col items-center justify-center gap-0.5 py-1 text-[11px] ${
                active ? "text-[var(--st-primary-color)] font-bold" : "text-[var(--ef-muted)]"
              }`}
            >
              <Icon className="w-4 h-4" />
              <span className="truncate max-w-[64px]">{href === "/performance" ? "Stats" : label.split(" · ")[0]}</span>
            </Link>
          );
        })}
        <button ref={moreButton} aria-expanded={moreOpen} onClick={() => setMoreOpen(v => !v)}
          className={`flex flex-col items-center justify-center text-xs ${isMoreActive ? "font-bold" : ""}`}>
          <MoreHorizontal size={18} />More
        </button>
        {moreOpen && <div className="ef-more absolute bottom-full right-2 ef-surface p-2 grid min-w-48">
          <Link className="p-3" href="/guide" onClick={() => setMoreOpen(false)}><Sparkles size={17}/>Study Tutor</Link>
          <Link className="p-3" href="/syllabus?tab=Score+plan" onClick={() => setMoreOpen(false)}><Crosshair size={17}/>Score plan</Link>
          <Link className="p-3" href="/practice?quick=Past+papers" onClick={() => setMoreOpen(false)}><History size={17}/>Past papers</Link>
          <Link className="p-3" href="/practice?quick=Mock+tests" onClick={() => setMoreOpen(false)}><Timer size={17}/>Mock tests</Link>
          <Link className="p-3" href="/revision?quick=Bookmarked" onClick={() => setMoreOpen(false)}><Bookmark size={17}/>Bookmarks</Link>
          <Link className="p-3" href="/revision?quick=Personal+notes" onClick={() => setMoreOpen(false)}><StickyNote size={17}/>Personal notes</Link>
          <Link className="p-3" href="/syllabus" onClick={() => setMoreOpen(false)}><BookOpen size={17}/>Syllabus</Link>
          <Link className="p-3" href="/settings" onClick={() => setMoreOpen(false)}><SlidersHorizontal size={17}/>Settings</Link>
        </div>}
      </nav>
    </div>
  );
}
