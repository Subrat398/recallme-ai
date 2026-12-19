"use client";

import React from "react";
import { AlertTriangle, LucideIcon } from "lucide-react";

export function PageHeader({
  eyebrow,
  title,
  subtitle,
  rightSlot,
}: {
  eyebrow: string;
  title: string;
  subtitle: string;
  rightSlot?: React.ReactNode;
}) {
  return (
    <header className="mb-6 flex flex-col gap-3 border-b border-[rgba(156,163,184,0.14)] pb-5 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#9B7BFF]">
          {eyebrow}
        </p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#F4F5FA] sm:text-[1.7rem]">
          {title}
        </h1>
        <p className="mt-1 max-w-2xl text-sm leading-relaxed text-[#9CA3B8]">{subtitle}</p>
      </div>
      {rightSlot && <div className="flex shrink-0 flex-wrap items-center gap-2">{rightSlot}</div>}
    </header>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="ns-surface flex flex-col items-center justify-center px-6 py-12 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-full border border-[rgba(155,123,255,0.28)] bg-[rgba(155,123,255,0.08)]">
        <Icon className="h-5 w-5 text-[#9B7BFF]" />
      </div>
      <h3 className="mt-4 text-base font-medium text-[#F4F5FA]">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm leading-relaxed text-[#9CA3B8]">{description}</p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-2 rounded-[10px] border border-[rgba(243,185,105,0.38)] bg-[rgba(243,185,105,0.08)] px-4 py-3 text-sm text-[#F4F5FA] sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#F3B969]" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="self-start rounded-md border border-[rgba(243,185,105,0.35)] px-3 py-1 text-xs font-medium text-[#F3B969] hover:bg-[rgba(243,185,105,0.12)] sm:self-auto"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function SkeletonGrid({ count = 3 }: { count?: number }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {Array.from({ length: count }).map((_, idx) => (
        <div
          key={idx}
          className="ns-surface animate-pulse space-y-3 p-5"
          aria-hidden="true"
        >
          <div className="h-3 w-20 rounded bg-[#151C2C]" />
          <div className="h-5 w-3/4 rounded bg-[#151C2C]" />
          <div className="h-3 w-full rounded bg-[#151C2C]" />
          <div className="h-3 w-2/3 rounded bg-[#151C2C]" />
        </div>
      ))}
    </div>
  );
}

export function ToneBadge({
  children,
  tone = "neutral",
}: {
  children: React.ReactNode;
  tone?: "violet" | "cyan" | "amber" | "blue" | "neutral";
}) {
  const palette: Record<string, string> = {
    violet: "border-[rgba(155,123,255,0.32)] bg-[rgba(155,123,255,0.10)] text-[#C4B5FD]",
    cyan: "border-[rgba(85,214,232,0.32)] bg-[rgba(85,214,232,0.10)] text-[#8CE7F3]",
    amber: "border-[rgba(243,185,105,0.35)] bg-[rgba(243,185,105,0.10)] text-[#F6CB8A]",
    blue: "border-[rgba(71,123,255,0.34)] bg-[rgba(71,123,255,0.10)] text-[#93B4FF]",
    neutral: "border-[rgba(156,163,184,0.20)] bg-[#151C2C] text-[#9CA3B8]",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium ${palette[tone]}`}
    >
      {children}
    </span>
  );
}
