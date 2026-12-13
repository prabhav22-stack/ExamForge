"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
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

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [compact, setCompact] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [dueCount, setDueCount] = useState(0);
  const [displayName, setDisplayName] = useState("");
  const [examRunning, setExamRunning] = useState(false);

  useEffect(() => {
    api
      .getOverview()
      .then((ov) => {
        setDueCount(ov.due_revision_count || 0);
        setDisplayName(ov.display_name || "");
      })
      .catch(() => {});
    api
      .getSettings()
      .then((s) => {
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

    const onExamState = (ev: Event) => {
      const detail = (ev as CustomEvent<{ active: boolean }>).detail;
      setExamRunning(Boolean(detail?.active));
    };
    window.addEventListener("examforge:runner-state", onExamState);
    return () => window.removeEventListener("examforge:runner-state", onExamState);
  }, [pathname]);

  const primary = [
    { href: "/", label: "Today", icon: Home },
    { href: "/practice", label: "Practice", icon: PenSquare },
    { href: "/performance", label: "Performance", icon: TrendingUp },
    { href: "/revision", label: dueCount > 0 ? `Revision · ${dueCount}` : "Revision", icon: BookmarkCheck },
  ];

  const isMoreActive = pathname.startsWith("/syllabus") || pathname.startsWith("/settings");

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[var(--st-background-color)] text-[var(--st-text-color)]">
      {/* Desktop Sidebar — matches .st-key-study_nav */}
      <aside
        className={`${examRunning ? "hidden" : "hidden md:flex"} md:flex-col md:fixed md:inset-y-0 border-r border-[var(--ef-line)] bg-[var(--ef-panel)] transition-all duration-150 z-30 ${
          compact ? "w-20 px-2.5 py-3" : "w-60 px-4 py-5"
        }`}
      >
        {/* Brand */}
        <div className={`flex items-center gap-2.5 mb-5 ${compact ? "justify-center" : "px-2"}`}>
          <div className="h-8 w-8 rounded-lg bg-[#5549d9] flex items-center justify-center text-white font-bold text-sm shadow-sm shrink-0">
            EF
          </div>
          {!compact && <span className="font-bold text-[1.28rem] tracking-tight">ExamForge</span>}
        </div>

        {/* Primary Links */}
        <nav className="space-y-1">
          {primary.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || (href !== "/" && pathname.startsWith(href));
            return (
              <Link
                key={href}
                href={href}
                title={label}
                className={`flex items-center gap-3 px-3 py-2 rounded-xl text-sm transition-colors ${
                  compact ? "justify-center px-0" : ""
                } ${
                  active
                    ? "bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-bold"
                    : "text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] font-medium"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!compact && <span className="truncate">{label}</span>}
              </Link>
            );
          })}

          {/* More Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setMoreOpen((v) => !v)}
              title="More"
              className={`w-full flex items-center gap-3 px-3 py-2 rounded-xl text-sm transition-colors ${
                compact ? "justify-center px-0" : ""
              } ${
                isMoreActive
                  ? "bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-bold"
                  : "text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] font-medium"
              }`}
            >
              <MoreHorizontal className="w-4 h-4 shrink-0" />
              {!compact && (
                <span className="truncate">
                  {pathname.startsWith("/syllabus")
                    ? "More · Syllabus"
                    : pathname.startsWith("/settings")
                    ? "More · Settings"
                    : "More"}
                </span>
              )}
            </button>
            {moreOpen && (
              <div className="mt-1 rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] p-1.5 shadow-lg space-y-1">
                <Link
                  href="/syllabus"
                  onClick={() => setMoreOpen(false)}
                  className="flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)]"
                >
                  <BookOpen className="w-4 h-4" />
                  {!compact && <span>Syllabus</span>}
                </Link>
                <Link
                  href="/settings"
                  onClick={() => setMoreOpen(false)}
                  className="flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)]"
                >
                  <SlidersHorizontal className="w-4 h-4" />
                  {!compact && <span>Settings</span>}
                </Link>
              </div>
            )}
          </div>
        </nav>

        {/* QUICK ACCESS */}
        <div className="mt-6 pt-4 border-t border-[var(--ef-line)] space-y-1 flex-1">
          {!compact && (
            <div className="px-3 pb-1 text-[0.7rem] font-semibold tracking-wider text-[var(--ef-muted)] uppercase">
              QUICK ACCESS
            </div>
          )}
          {[
            { href: "/practice?quick=Mock+tests", label: "Mock tests", icon: Timer },
            { href: "/practice?quick=Past+papers", label: "Past papers", icon: History },
            { href: "/revision?quick=Bookmarked", label: "Bookmarked", icon: Bookmark },
            { href: "/revision?quick=Personal+notes", label: "Personal notes", icon: StickyNote },
          ].map(({ href, label, icon: Icon }) => (
            <Link
              key={label}
              href={href}
              title={label}
              className={`flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] transition-colors ${
                compact ? "justify-center px-0" : ""
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              {!compact && <span>{label}</span>}
            </Link>
          ))}
        </div>

        {/* Collapse + Exam label */}
        <div className="pt-3 border-t border-[var(--ef-line)] space-y-2">
          <button
            type="button"
            onClick={() => setCompact((v) => !v)}
            className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-[var(--ef-muted)] hover:bg-[var(--ef-wash)] hover:text-[var(--st-text-color)] ${
              compact ? "justify-center px-0" : ""
            }`}
          >
            {compact ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
            {!compact && <span>Collapse</span>}
          </button>
          {!compact && (
            <div className="px-3 text-xs text-[var(--ef-muted)] truncate">
              {displayName || "72nd BPSC Prelims"}
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main
        className={examRunning ? "flex-1 min-w-0" : `flex-1 min-w-0 pb-24 md:pb-12 transition-all duration-150 ${
          compact ? "md:pl-20" : "md:pl-60"
        }`}
      >
        <div className={examRunning ? "max-w-6xl mx-auto px-3 sm:px-6 py-3" : "max-w-[1180px] mx-auto px-4 sm:px-8 pt-6 md:pt-10"}>{children}</div>
      </main>

      {/* Mobile Bottom Nav */}
      <nav hidden={examRunning} className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-[var(--ef-line)] bg-[var(--ef-panel)]/95 backdrop-blur grid grid-cols-5 py-1.5">
        {primary.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(href));
          return (
            <Link
              key={href}
              href={href}
              className={`flex flex-col items-center justify-center gap-0.5 py-1 text-[11px] ${
                active ? "text-[var(--st-primary-color)] font-bold" : "text-[var(--ef-muted)]"
              }`}
            >
              <Icon className="w-4 h-4" />
              <span className="truncate max-w-[64px]">{label.split(" · ")[0]}</span>
            </Link>
          );
        })}
        <button aria-expanded={moreOpen} onClick={() => setMoreOpen(v => !v)}
          className={`flex flex-col items-center justify-center text-xs ${isMoreActive ? "font-bold" : ""}`}>
          <MoreHorizontal size={18} />More
        </button>
        {moreOpen && <div className="absolute bottom-full right-2 ef-surface p-2 grid min-w-48">
          <Link className="p-3" href="/syllabus" onClick={() => setMoreOpen(false)}>Syllabus</Link>
          <Link className="p-3" href="/settings" onClick={() => setMoreOpen(false)}>Settings</Link>
        </div>}
      </nav>
    </div>
  );
}
