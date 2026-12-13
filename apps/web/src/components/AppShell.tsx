"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  BarChart3,
  BookOpen,
  CalendarCheck,
  Layers,
  PlayCircle,
  Settings,
} from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Today", icon: CalendarCheck },
  { href: "/practice", label: "Practice", icon: PlayCircle },
  { href: "/performance", label: "Performance", icon: BarChart3 },
  { href: "/revision", label: "Revision", icon: BookOpen },
  { href: "/syllabus", label: "Syllabus", icon: Layers },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[#0b1120] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-60 md:flex-col md:fixed md:inset-y-0 border-r border-slate-800/80 bg-[#0f172a] px-4 py-5">
        <div className="flex items-center gap-2.5 px-2 mb-6">
          <div className="h-8 w-8 rounded-lg bg-indigo-500/20 border border-indigo-400/40 flex items-center justify-center text-indigo-300 font-bold text-sm">
            EF
          </div>
          <div>
            <div className="font-semibold text-sm tracking-tight text-white">ExamForge</div>
            <div className="text-[11px] text-slate-400">72nd BPSC Prelims</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || (href !== "/" && pathname.startsWith(href));
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? "bg-indigo-500/15 text-indigo-300 border border-indigo-500/30"
                    : "text-slate-300 hover:bg-slate-800/70 hover:text-white border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="pt-4 border-t border-slate-800/80 px-2 text-[11px] text-slate-500">
          Next.js + FastAPI · Zero-rerun CBT
        </div>
      </aside>

      {/* Mobile Top Header */}
      <header className="md:hidden flex items-center justify-between px-4 py-3 border-b border-slate-800 bg-[#0f172a]">
        <div className="flex items-center gap-2">
          <div className="h-7 w-7 rounded-md bg-indigo-500/20 border border-indigo-400/40 flex items-center justify-center text-indigo-300 font-bold text-xs">
            EF
          </div>
          <span className="font-semibold text-sm text-white">ExamForge</span>
        </div>
        <span className="text-xs text-slate-400">72nd BPSC</span>
      </header>

      {/* Main Content */}
      <main className="flex-1 md:pl-60 pb-20 md:pb-8">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6">{children}</div>
      </main>

      {/* Mobile Bottom Nav */}
      <nav className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-slate-800 bg-[#0f172a]/95 backdrop-blur flex justify-around py-2">
        {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(href));
          return (
            <Link
              key={href}
              href={href}
              className={`flex flex-col items-center gap-0.5 px-2 py-1 text-[11px] ${
                active ? "text-indigo-300 font-medium" : "text-slate-400"
              }`}
            >
              <Icon className="w-4 h-4" />
              <span>{label}</span>
            </Link>
          );
        })}
      </nav>
    </div>
  );
}
