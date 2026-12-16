"use client";

import React from "react";
import Link from "next/link";

interface ErrorBoundaryProps {
  children: React.ReactNode;
  title?: string;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "Something went wrong while rendering this panel.",
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error("ExamForge ErrorBoundary caught error:", error, info.componentStack);
  }

  handleReset = () => {
    this.setState({ hasError: false, message: "" });
    this.props.onReset?.();
  };

  render() {
    if (this.state.hasError) {
      return (
        <section className="ef-surface p-6 space-y-3" role="alert">
          <h2 className="text-lg font-bold">{this.props.title || "Something went wrong"}</h2>
          <p className="text-sm text-[var(--ef-muted)]">{this.state.message}</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="ef-btn-primary text-sm" onClick={this.handleReset}>
              Try again
            </button>
            <Link href="/" className="ef-btn-secondary text-sm">
              Go to Today
            </Link>
          </div>
        </section>
      );
    }
    return this.props.children;
  }
}
