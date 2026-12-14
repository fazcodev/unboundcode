"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import Link from "next/link";
import { Check, ChevronDown, CornerDownLeft, Cpu, Search, Server } from "lucide-react";

import { cn } from "@/lib/utils";
import { ScrollArea } from "@/components/ui/scroll-area";

export interface ProviderOption {
  name: string;
  label: string;
  models: string[];
  defaultModel: string;
  envVar: string | null;
  docsUrl?: string | null;
  baseUrl?: string | null;
  custom: boolean;
  hasKey: boolean;
}

/** The same status note the terminal provider menu shows (session_models). */
export function providerNote(p: ProviderOption): string {
  if (p.custom) return "custom OpenAI-compatible endpoint";
  if (p.envVar === null) return "local, no key needed";
  if (p.hasKey) return "key available";
  return "key needed — add one in Settings";
}

function keyDotClass(p: ProviderOption): string {
  if (p.custom || p.envVar === null || p.hasKey) return "bg-emerald-400";
  return "bg-amber-400";
}

const triggerClass =
  "group flex h-9 max-w-full items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] pl-3 pr-2.5 text-sm transition-colors hover:border-white/20 hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/40";
const labelClass =
  "text-[10px] font-semibold uppercase tracking-[0.12em] text-zinc-500";
const panelClass =
  "absolute bottom-full left-0 z-50 mb-2 w-[min(24rem,calc(100vw-2rem))] overflow-hidden rounded-xl border border-white/10 bg-zinc-950/95 shadow-[0_24px_70px_-24px_rgba(0,0,0,0.95)] backdrop-blur-xl";
const searchBoxClass =
  "h-8 w-full rounded-lg border border-white/10 bg-white/[0.04] pl-8 pr-2 text-sm text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-brand/50";

function useDismiss(
  ref: RefObject<HTMLDivElement | null>,
  open: boolean,
  close: () => void,
) {
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!ref.current?.contains(event.target as Node)) close();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [ref, open, close]);
}

export function ProviderPicker({
  providers,
  value,
  onChange,
}: {
  providers: ProviderOption[];
  value: string;
  onChange: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const hostRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const activeProvider = providers.find((p) => p.name === value);
  const needle = query.trim().toLowerCase();
  const matches = providers.filter(
    (p) =>
      !needle ||
      p.label.toLowerCase().includes(needle) ||
      p.name.toLowerCase().includes(needle),
  );

  const close = () => {
    setOpen(false);
    setQuery("");
    setActive(0);
  };
  useDismiss(hostRef, open, close);

  useEffect(() => {
    const row = listRef.current?.querySelector<HTMLElement>(
      `[data-provider-index="${active}"]`,
    );
    row?.scrollIntoView({ block: "nearest" });
  }, [active]);

  const choose = (name: string) => {
    onChange(name);
    close();
  };

  return (
    <div ref={hostRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="listbox"
        title={
          activeProvider
            ? `${activeProvider.label} — ${providerNote(activeProvider)}`
            : "Choose a provider"
        }
        className={triggerClass}
      >
        {activeProvider ? (
          <span
            className={cn("h-2 w-2 shrink-0 rounded-full", keyDotClass(activeProvider))}
          />
        ) : (
          <Server className="h-3.5 w-3.5 text-zinc-500" />
        )}
        <span className={labelClass}>Provider</span>
        <span className="max-w-[10rem] truncate font-medium text-zinc-100">
          {activeProvider?.label || value || "Choose"}
        </span>
        <ChevronDown
          className={cn(
            "h-3.5 w-3.5 text-zinc-500 transition-transform",
            open && "rotate-180",
          )}
        />
      </button>

      {open && (
        <div className={panelClass} role="listbox" aria-label="Providers">
          <div className="border-b border-white/[0.06] p-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
              <input
                autoFocus
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setActive(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setActive((i) => Math.min(i + 1, Math.max(matches.length - 1, 0)));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setActive((i) => Math.max(i - 1, 0));
                  } else if (e.key === "Enter") {
                    e.preventDefault();
                    if (matches[active]) choose(matches[active].name);
                  }
                }}
                placeholder="Search providers…"
                className={searchBoxClass}
              />
            </div>
          </div>
          <ScrollArea className="h-64">
            <div ref={listRef} className="p-1">
              {matches.length === 0 && (
                <p className="px-3 py-6 text-center text-xs text-zinc-500">
                  No provider matches “{query}”.
                </p>
              )}
              {matches.map((p, index) => {
                const selected = p.name === value;
                return (
                  <button
                    key={p.name}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    data-provider-index={index}
                    onMouseEnter={() => setActive(index)}
                    onClick={() => choose(p.name)}
                    title={`${p.label} — ${providerNote(p)}`}
                    className={cn(
                      "flex w-full items-start gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors",
                      index === active ? "bg-white/[0.08]" : "hover:bg-white/[0.05]",
                    )}
                  >
                    <span
                      className={cn(
                        "mt-1.5 h-2 w-2 shrink-0 rounded-full",
                        keyDotClass(p),
                      )}
                    />
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center gap-1.5">
                        <span className="truncate text-sm font-medium text-zinc-100">
                          {p.label}
                        </span>
                        {p.custom && (
                          <span className="rounded-full border border-brand/30 bg-brand/10 px-1.5 py-px text-[10px] text-brand-2">
                            custom
                          </span>
                        )}
                      </span>
                      <span className="block truncate text-[11px] text-zinc-500">
                        {providerNote(p)} · {p.models.length} models
                      </span>
                    </span>
                    {selected && <Check className="mt-0.5 h-4 w-4 shrink-0 text-brand-2" />}
                  </button>
                );
              })}
            </div>
          </ScrollArea>
          <div className="border-t border-white/[0.06] px-3 py-2 text-[11px] text-zinc-500">
            <Link href="/?page=settings" className="text-brand-2 hover:underline">
              Manage providers, keys and custom models in Settings
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}

export function ModelPicker({
  models,
  value,
  defaultModel,
  providerLabel,
  onChange,
}: {
  models: string[];
  value: string;
  defaultModel: string;
  providerLabel: string;
  onChange: (model: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const hostRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const needle = query.trim().toLowerCase();
  const typed = query.trim();
  const filtered = needle
    ? models.filter((m) => m.toLowerCase().includes(needle))
    : models;
  const exact = filtered.some((m) => m.toLowerCase() === needle);
  const entries = typed && !exact ? [typed, ...filtered] : filtered;
  const shown = entries.slice(0, 300);

  const close = () => {
    setOpen(false);
    setQuery("");
    setActive(0);
  };
  useDismiss(hostRef, open, close);

  useEffect(() => {
    const row = listRef.current?.querySelector<HTMLElement>(
      `[data-model-index="${active}"]`,
    );
    row?.scrollIntoView({ block: "nearest" });
  }, [active]);

  const choose = (model: string) => {
    if (!model) return;
    onChange(model);
    close();
  };

  return (
    <div ref={hostRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="listbox"
        title={value ? `${value} · ${providerLabel}` : "Choose a model"}
        className={triggerClass}
      >
        <Cpu className="h-3.5 w-3.5 text-zinc-500" />
        <span className={labelClass}>Model</span>
        <span className="max-w-[17rem] truncate font-medium text-zinc-100">
          {value || "Choose a model"}
        </span>
        <ChevronDown
          className={cn(
            "h-3.5 w-3.5 text-zinc-500 transition-transform",
            open && "rotate-180",
          )}
        />
      </button>

      {open && (
        <div
          className={cn(panelClass, "w-[min(28rem,calc(100vw-2rem))]")}
          role="listbox"
          aria-label={`Models for ${providerLabel}`}
        >
          <div className="space-y-1 border-b border-white/[0.06] p-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
              <input
                autoFocus
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setActive(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setActive((i) => Math.min(i + 1, Math.max(shown.length - 1, 0)));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setActive((i) => Math.max(i - 1, 0));
                  } else if (e.key === "Enter") {
                    e.preventDefault();
                    if (shown[active]) choose(shown[active]);
                  }
                }}
                placeholder={`Search ${providerLabel} models…`}
                className={searchBoxClass}
              />
            </div>
            <p className="px-1 text-[11px] text-zinc-500">
              Only models from {providerLabel}. Type an exact id to use one that
              is not listed.
            </p>
          </div>
          <ScrollArea className="h-72">
            <div ref={listRef} className="p-1">
              {shown.length === 0 && (
                <p className="px-3 py-6 text-center text-xs text-zinc-500">
                  No models listed for {providerLabel}. Type a model id and press
                  Enter.
                </p>
              )}
              {shown.map((m, index) => {
                const selected = m === value;
                const isCustom = Boolean(typed) && !exact && index === 0;
                const isDefault = m === defaultModel;
                return (
                  <button
                    key={`${m}-${index}`}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    data-model-index={index}
                    onMouseEnter={() => setActive(index)}
                    onClick={() => choose(m)}
                    title={m}
                    className={cn(
                      "flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left transition-colors",
                      index === active ? "bg-white/[0.08]" : "hover:bg-white/[0.05]",
                    )}
                  >
                    {isCustom ? (
                      <CornerDownLeft className="h-3.5 w-3.5 shrink-0 text-brand-2" />
                    ) : (
                      <span className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span className="min-w-0 flex-1 truncate text-sm text-zinc-100">
                      {m}
                    </span>
                    {isCustom && (
                      <span className="shrink-0 text-[10px] uppercase tracking-wide text-brand-2">
                        custom id
                      </span>
                    )}
                    {!isCustom && isDefault && (
                      <span className="shrink-0 rounded-full border border-brand/30 bg-brand/10 px-1.5 py-px text-[10px] text-brand-2">
                        default
                      </span>
                    )}
                    {selected && (
                      <Check className="h-4 w-4 shrink-0 text-brand-2" />
                    )}
                  </button>
                );
              })}
            </div>
          </ScrollArea>
          <div className="border-t border-white/[0.06] px-3 py-2 text-[11px] text-zinc-500">
            {filtered.length === 0
              ? "No catalog match — press Enter to use this exact model id"
              : `${filtered.length.toLocaleString()} ${filtered.length === 1 ? "model" : "models"} for ${providerLabel}`}
            {entries.length > shown.length
              ? ` · first ${shown.length} shown, type to narrow`
              : ""}
          </div>
        </div>
      )}
    </div>
  );
}
