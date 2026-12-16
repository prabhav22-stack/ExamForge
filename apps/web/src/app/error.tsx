"use client";

import Link from "next/link";

export default function AppError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="ef-surface p-6 max-w-xl mx-auto my-8 space-y-4" role="alert">
      <h2 className="text-xl font-bold">Unable to display this page</h2>
      <p className="text-sm text-[var(--ef-muted)]">
        {error?.message || "An unexpected client error occurred."}
      </p>
      <div className="flex flex-wrap gap-3">
        <button type="button" onClick={reset} className="ef-btn-primary text-sm">
          Try again
        </button>
        <Link href="/" className="ef-btn-secondary text-sm">
          Go to Today
        </Link>
      </div>
    </div>
  );
}
