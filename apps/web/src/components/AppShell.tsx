"use client";

import { WorkspaceSearch } from "./WorkspaceSearch";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  CalendarDays, ArrowUp, Crosshair, Sparkles, X, ChevronRight,
  Bookmark,
  BookmarkCheck,
  BookOpen,
  History,
  LayoutGrid, GraduationCap, Settings2,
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
    <path d="M2 8 17 14v19L2 26Z" fill="#8374ff"/>
    <path d="m34 8-15 6v19l15-7Z" fill="#bcb5ff"/>
    <path d="m7 2 10 5v5L7 7zm22 0L19 7v5l10-5Z" fill="#e3dfff"/>
    <path d="m19 21 15-7v4l-15 7Z" fill="#7665f4"/>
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
  const menu = useRef<HTMLDialogElement>(null);
  const [dueCount, setDueCount] = useState(0);
  const [displayName, setDisplayName] = useState("");
  const [examRunning, setExamRunning] = useState(false);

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
      if (document.querySelector("dialog[open]")) return;
      if (document.documentElement.dataset.shortcuts !== "off" && !examRunning && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        document.getElementById("workspace-search")?.click();
      }
    };
    window.addEventListener("keydown", shortcuts);
    return () => window.removeEventListener("keydown", shortcuts);
  }, [examRunning]);
  useEffect(()=>{
    const desktop=window.matchMedia("(min-width: 768px)");
    const close=()=>menu.current?.close();
    desktop.addEventListener("change",close);
    return ()=>desktop.removeEventListener("change",close);
  },[]);
  const plan = { href: "/plan", label: "24-day plan", icon: CalendarDays };
  const ledger = { href: "/ledger", label: "Test ledger", icon: History };
  const primary = [
    { href: "/", label: "Today", icon: LayoutGrid },
    { href: "/practice", label: "Practice", icon: PenSquare },
    { href: "/performance", label: "Performance", icon: TrendingUp },
    { href: "/revision", label: dueCount > 0 ? `Revision · ${dueCount}` : "Revision", icon: BookmarkCheck },
  ];

  const syllabus = {href:"/syllabus",label:"Syllabus",icon:BookOpen};
  const mobile = [primary[0], primary[1], syllabus, primary[3]];
  const sections = [
    {href:"/guide",label:"Study Tutor",icon:Sparkles},
    primary[2], plan, ledger,
    {href:"/settings",label:"Settings",icon:SlidersHorizontal},
  ];
  const isMoreActive = sections.some(item=>pathname===item.href);
  const shortcuts = [
    { href: "/syllabus?tab=Score+plan", label: "Score plan", icon: Crosshair },
    { href: "/practice?quick=Mock+tests", label: "Mock tests", icon: Timer },
    { href: "/practice?quick=Past+papers", label: "Past papers", icon: History },
    { href: "/revision?quick=Bookmarked", label: "Bookmarked", icon: Bookmark },
    { href: "/revision?quick=Personal+notes", label: "Personal notes", icon: StickyNote },
  ];
  const current = [...sections, ...mobile].find(item=>item.href===pathname);
  useEffect(()=>{
    document.title = (current?.label || "Study") + " · ExamForge — 72nd BPSC Prelims";
  },[current?.label]);

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[var(--st-background-color)] text-[var(--st-text-color)]">
      <a href="#workspace-content" className="ef-skip-link">Skip to content</a>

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
        {!compact && <div className="rail-label">Workspace</div>}
        <nav className="space-y-1">
          {[primary[0], plan, ...primary.slice(1), ledger].map(({ href, label, icon: Icon }) => {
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

        {/* Quick access */}
        <div className="rail-shortcuts mt-6 pt-4 border-t border-[var(--ef-line)] space-y-1 flex-1">
          {!compact && (
            <div className="rail-label">
              Quick access
            </div>
          )}
          {shortcuts.map(({ href, label, icon: Icon }) => (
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
          <Link href="/settings" title="Settings" aria-label="Settings" aria-current={pathname === "/settings" ? "page" : undefined}>
            {compact || !displayName ? <Settings2 size={18}/> : <b className="rail-avatar">{displayName.charAt(0).toUpperCase()}</b>}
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
            <span className="md:hidden">ExamForge</span><GraduationCap className="hidden md:block" size={21}/><span className="hidden md:inline">72nd BPSC Prelims</span>
          </Link>
          <span className="ef-path"><ChevronRight size={15}/>{current?.label}</span>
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
      <nav aria-label="Mobile study navigation" hidden={examRunning} className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-[var(--ef-line)] bg-[var(--ef-panel)]/95 backdrop-blur grid grid-cols-5 py-1.5">
        {mobile.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(href));
          return (
            <Link
              key={href}
              href={href}
              aria-current={active ? "page" : undefined}

              className={`flex flex-col items-center justify-center gap-0.5 py-1 text-[11px] ${
                active ? "text-[var(--st-primary-color)] font-bold" : "text-[var(--ef-muted)]"
              }`}
            >
              <Icon className="w-4 h-4" />
              <span className="truncate max-w-[64px]">{href === "/performance" ? "Stats" : label.split(" · ")[0]}</span>
            </Link>
          );
        })}
        <button type="button" aria-haspopup="dialog" aria-controls="study-menu" onClick={() => menu.current?.showModal()}
          className="flex flex-col items-center justify-center gap-0.5 text-xs" data-active={isMoreActive}>
          <MoreHorizontal size={18}/>More
        </button>
        <dialog ref={menu} id="study-menu" aria-label="More study tools" className="ef-sheet"
          onClick={e=>{if(e.currentTarget===e.target) menu.current?.close();}}>
          <div>
            <header><strong>More study tools</strong><button aria-label="Close menu" onClick={()=>menu.current?.close()}><X size={19}/></button></header>
            {[sections,shortcuts].map((group,i)=><div key={i}>
              {group.map(({href,label,icon:Icon})=>
                <Link key={href} href={href} aria-current={pathname===href?"page":undefined} onClick={()=>menu.current?.close()}>
                  <Icon size={19}/>{label}<ChevronRight size={15}/>
                </Link>)}
            </div>)}
          </div>
        </dialog>
      </nav>
    </div>
  );
}
