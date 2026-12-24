import {Toaster} from "sonner";
import type { Metadata } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans, Inter, Lora } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import "./workspace.css";
import "./daily.css";
import "./study.css";
import { AppShell } from "@/components/AppShell";

const display = Lora({variable:"--font-display",subsets:["latin"],weight:["600"]});

const inter = Inter({variable:"--font-workspace",subsets:["latin"]});

const plusJakarta = Plus_Jakarta_Sans({
  variable: "--font-plus-jakarta",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: "ExamForge — 72nd BPSC Prelims",
  description: "ExamForge 72nd BPSC Prelims Practice, Diagnostics, Revision & Syllabus Studio",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      data-theme="dark"
      className={`${display.variable} ${inter.variable} ${plusJakarta.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <body className="min-h-full">
        <AppShell>{children}</AppShell><Toaster position="top-center" closeButton/>
      </body>
    </html>
  );
}
