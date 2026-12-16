"use client";
import { apiFetch } from "@/lib/api";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ImgHTMLAttributes } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  FileText,
  GitBranch,
  Globe,
  Loader2,
  MessageSquare,
  Search,
  Send,
  ShieldAlert,
  Square,
  ShieldCheck,
  Sparkles,
  Terminal,
  User,
  Wrench,
  XCircle,
} from "lucide-react";
import { BrandMark } from "@/components/BrandMark";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  ModelPicker,
  ProviderPicker,
  type ProviderOption,
} from "@/components/ProviderModelPicker";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Streamdown } from "streamdown";

type ToolStatus = "running" | "waiting" | "success" | "error";
type TurnStatus =
  | "thinking"
  | "running"
  | "streaming"
  | "waiting"
  | "done"
  | "error"
  | "cancelled";

interface ToolDisplay {
  tool?: string;
  title?: string;
  detail?: string;
  code?: string;
  language?: string;
  kind?: string;
}

interface ToolRun {
  id: string;
  // The id the agent used; provider fallbacks can repeat it across steps.
  wireId: string;
  name: string;
  display: ToolDisplay;
  status: ToolStatus;
  output?: string;
  error?: string;
  truncated?: boolean;
}

interface Approval {
  id: string;
  tool: string;
  display: ToolDisplay;
  reason: string;
  decision?: "approved" | "denied" | "expired" | "cancelled";
}

interface Turn {
  id: string;
  user: string;
  thinking: string;
  content: string;
  tools: ToolRun[];
  approval: Approval | null;
  status: TurnStatus;
  error?: string;
}

// One frame from the agent event stream (see agent/events.py).
interface ChatEvent {
  type?: string;
  conversation_id?: string;
  text?: string;
  id?: string;
  name?: string;
  success?: boolean;
  output?: string;
  error?: string;
  truncated?: boolean;
  tool?: string;
  display?: ToolDisplay;
  reason?: string;
  content?: string;
  approved?: boolean;
  expired?: boolean;
  cancelled?: boolean;
}

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function ToolIcon({ kind, className }: { kind?: string; className?: string }) {
  switch (kind) {
    case "command":
      return <Terminal className={className} />;
    case "file":
      return <FileText className={className} />;
    case "search":
      return <Search className={className} />;
    case "web":
      return <Globe className={className} />;
    case "git":
      return <GitBranch className={className} />;
    default:
      return <Wrench className={className} />;
  }
}

function TurnStatusPill({ status }: { status: TurnStatus }) {
  const label: Record<TurnStatus, string> = {
    thinking: "Thinking",
    running: "Working",
    streaming: "Responding",
    waiting: "Waiting for permission",
    done: "Done",
    error: "Stopped",
    cancelled: "Cancelled",
  };
  const styles: Record<TurnStatus, string> = {
    thinking: "border-violet-500/30 bg-violet-500/10 text-violet-300",
    running: "border-cyan-500/30 bg-cyan-500/10 text-cyan-300",
    streaming: "border-blue-500/30 bg-blue-500/10 text-blue-300",
    waiting: "border-amber-500/40 bg-amber-500/10 text-amber-300",
    done: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    error: "border-red-500/30 bg-red-500/10 text-red-300",
    cancelled: "border-zinc-700 bg-zinc-800/60 text-zinc-300",
  };

  return (
    <Badge className={`${styles[status]} gap-1.5 border px-2 py-0.5`}>
      {(status === "thinking" || status === "running" || status === "streaming") && (
        <Loader2 className="h-3 w-3 animate-spin" />
      )}
      {status === "waiting" && <ShieldAlert className="h-3 w-3" />}
      {status === "done" && <CheckCircle2 className="h-3 w-3" />}
      {status === "error" && <XCircle className="h-3 w-3" />}
      {status === "cancelled" && <Square className="h-2.5 w-2.5" />}
      {label[status]}
    </Badge>
  );
}

function ThinkingPanel({ text, live }: { text: string; live: boolean }) {
  const boxRef = useRef<HTMLDivElement>(null);
  // React state owns the toggle, so a click always opens or closes this same
  // panel. The old <details open={live}> let the browser and React fight over
  // the open attribute, which reopened the box on the next streamed delta.
  // The reader's choice wins; until they pick one, the panel follows `live`.
  const [choice, setChoice] = useState<boolean | null>(null);
  const open = choice ?? live;

  // Follow the newest reasoning while the panel is open and the model thinks.
  useEffect(() => {
    if (!live || !open || !boxRef.current) return;
    boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [text, live, open]);

  if (!text && !live) return null;

  const toggle = () => setChoice(!open);

  // Closed shows a short preview of the newest reasoning, and it keeps
  // updating as new lines stream in.
  const preview = text
    .split("\n")
    .filter((line) => line.trim().length > 0)
    .slice(-3)
    .join("\n");

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-950/60">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        className="flex w-full select-none items-center gap-2 px-3 py-2 text-left text-xs text-zinc-400 transition-colors hover:text-zinc-200"
      >
        <Brain
          className={`h-3.5 w-3.5 shrink-0 ${live ? "animate-pulse text-violet-400" : ""}`}
        />
        <span>{live ? "Thinking…" : "Thought process"}</span>
        <span className="ml-auto text-[10px] uppercase tracking-wide text-zinc-500">
          {open ? "Hide" : "Show"}
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open ? (
        <div
          ref={boxRef}
          className="max-h-56 overflow-y-auto border-t border-zinc-800/80 px-3 py-2"
        >
          <pre className="whitespace-pre-wrap break-words font-mono text-[11.5px] leading-relaxed text-zinc-400">
            {text || "Waiting for the model…"}
          </pre>
        </div>
      ) : (
        <div className="border-t border-zinc-800/80 px-3 py-2">
          <pre className="whitespace-pre-wrap break-words font-mono text-[11.5px] leading-relaxed text-zinc-500">
            {preview || "Waiting for the model…"}
          </pre>
        </div>
      )}
    </div>
  );
}

function ToolCard({ tool }: { tool: ToolRun }) {
  const display = tool.display || {};
  const statusStyle: Record<ToolStatus, string> = {
    running: "border-cyan-500/30 bg-cyan-500/10 text-cyan-300",
    waiting: "border-amber-500/40 bg-amber-500/10 text-amber-300",
    success: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    error: "border-red-500/30 bg-red-500/10 text-red-300",
  };
  const statusLabel: Record<ToolStatus, string> = {
    running: "Running",
    waiting: "Waiting",
    success: "Done",
    error: "Failed",
  };

  return (
    <Card className="border-zinc-800 bg-zinc-950/40 p-3">
      <div className="flex items-start gap-3">
        <div className="mt-0.5 flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-md border border-zinc-800 bg-zinc-900">
          <ToolIcon kind={display.kind} className="h-3.5 w-3.5 text-zinc-400" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium text-zinc-200">
              {display.title || tool.name}
            </span>
            <Badge className={`${statusStyle[tool.status]} gap-1 border px-1.5 py-0 text-[10px]`}>
              {tool.status === "running" || tool.status === "waiting" ? (
                <Loader2 className="h-2.5 w-2.5 animate-spin" />
              ) : tool.status === "success" ? (
                <CheckCircle2 className="h-2.5 w-2.5" />
              ) : (
                <XCircle className="h-2.5 w-2.5" />
              )}
              {statusLabel[tool.status]}
            </Badge>
          </div>

          {display.code && (
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words rounded-md border border-zinc-800 bg-black/40 px-2.5 py-1.5 font-mono text-xs text-cyan-300">
              {display.language === "bash" ? "$ " : ""}
              {display.code}
            </pre>
          )}
          {display.detail && display.detail !== display.code && (
            <p className="mt-1 truncate text-xs text-zinc-500">{display.detail}</p>
          )}

          {tool.error && (
            <p className="mt-2 whitespace-pre-wrap break-words rounded-md bg-red-950/30 px-2 py-1.5 text-xs text-red-300">
              {tool.error}
            </p>
          )}

          {tool.output && (
            <details className="group/output mt-2">
              <summary className="cursor-pointer text-xs text-zinc-500 hover:text-zinc-300">
                Output
              </summary>
              <pre className="mt-1 max-h-52 overflow-auto rounded-md border border-zinc-800/60 bg-black/40 p-2 font-mono text-[11px] leading-relaxed text-zinc-400">
                {tool.output}
                {tool.truncated ? "\n… (truncated)" : ""}
              </pre>
            </details>
          )}
        </div>
      </div>
    </Card>
  );
}

function approvalLead(approval: Approval): string {
  switch (approval.display?.kind) {
    case "command":
      return "The model wants to run this command.";
    case "file":
      return "The model wants to access this file.";
    case "search":
      return "The model wants to search your project.";
    case "web":
      return "The model wants to use the web.";
    case "git":
      return "The model wants to run a git command.";
    default:
      return `The model wants to use ${approval.tool}.`;
  }
}

function ApprovalCard({
  approval,
  onRespond,
}: {
  approval: Approval;
  onRespond: (approved: boolean) => void;
}) {
  const command = approval.display?.code || "";
  const language = approval.display?.language;

  if (approval.decision) {
    const approved = approval.decision === "approved";
    const cancelled = approval.decision === "cancelled";
    const expired = approval.decision === "expired";
    return (
      <div
        className={`flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
          approved
            ? "border-emerald-500/25 bg-emerald-500/5 text-emerald-300"
            : expired || cancelled
              ? "border-zinc-700 bg-zinc-900/40 text-zinc-400"
              : "border-red-900/40 bg-red-950/20 text-red-300"
        }`}
      >
        {approved ? (
          <ShieldCheck className="h-3.5 w-3.5" />
        ) : (
          <XCircle className="h-3.5 w-3.5" />
        )}
        <span className="font-medium">
          Permission{" "}
          {cancelled
            ? "cancelled"
            : expired
              ? "expired"
              : approved
                ? "approved"
                : "denied"}
        </span>
        <span className="font-mono text-[11px] text-zinc-500">
          {approval.tool}
        </span>
      </div>
    );
  }

  return (
    <Card className="border-amber-500/40 bg-amber-950/20 p-4">
      <div className="flex items-start gap-3">
        <div className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg bg-amber-500/15">
          <ShieldAlert className="h-4 w-4 text-amber-300" />
        </div>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-amber-200">Permission required</p>
          <p className="mt-1 text-xs leading-relaxed text-amber-100/70">
            {approvalLead(approval)}
          </p>
          <p className="mt-0.5 text-[11px] leading-relaxed text-amber-100/45">
            {approval.reason && approval.reason !== "manual approval required"
              ? approval.reason
              : "Your permission settings require approval for this action."}
          </p>

          {command && (
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words rounded-md border border-amber-500/20 bg-black/40 px-2.5 py-1.5 font-mono text-xs text-amber-100">
              {language === "bash" ? "$ " : ""}
              {command}
            </pre>
          )}

          {approval.display?.detail &&
            approval.display.detail !== command && (
              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words rounded-md border border-amber-500/10 bg-black/20 px-2.5 py-1.5 font-mono text-[11px] text-amber-100/70">
                {approval.display.detail}
              </pre>
            )}

          <div className="mt-3 flex items-center gap-2">
            <Button
              size="sm"
              onClick={() => onRespond(true)}
              className="h-8 bg-amber-500 text-amber-950 hover:bg-amber-400"
            >
              <ShieldCheck className="mr-1.5 h-3.5 w-3.5" />
              Allow once
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => onRespond(false)}
              className="h-8 border-zinc-700 text-zinc-300 hover:bg-zinc-800"
            >
              <XCircle className="mr-1.5 h-3.5 w-3.5" />
              Deny
            </Button>
          </div>
        </div>
      </div>
    </Card>
  );
}

const CHAT_STORAGE_KEY = "unboundcode-chat-state-v1";

// L1: markdown images stay on the dashboard origin; remote images would leak
// prompt data in their URL before the user can click.
function SafeMarkdownImage({ src, ...props }: ImgHTMLAttributes<HTMLImageElement>) {
  const value = typeof src === "string" ? src : "";
  const origin =
    typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1";
  const safeRelative =
    value.startsWith("/") && !value.startsWith("//") && !value.startsWith("/\\");
  const allowed =
    !value ||
    safeRelative ||
    value.startsWith("data:") ||
    value === origin ||
    value.startsWith(`${origin}/`);
  if (!allowed) return null;
  return <img {...props} src={value} />;
}

const SAFE_MARKDOWN_COMPONENTS = { img: SafeMarkdownImage };
const MAX_PERSISTED_TURNS = 50;

interface PersistedChatState {
  provider?: string;
  model?: string;
  conversationId?: string | null;
  turns?: Turn[];
}

function loadPersistedChat(): PersistedChatState {
  try {
    const raw = window.localStorage.getItem(CHAT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as PersistedChatState;
    return {
      provider: typeof parsed.provider === "string" ? parsed.provider : undefined,
      model: typeof parsed.model === "string" ? parsed.model : undefined,
      conversationId:
        typeof parsed.conversationId === "string" ? parsed.conversationId : null,
      turns: Array.isArray(parsed.turns) ? parsed.turns.slice(-MAX_PERSISTED_TURNS) : [],
    };
  } catch {
    return {};
  }
}

export default function ChatPage() {
  // Restore the last provider/model/conversation so reopening the dashboard
  // resumes where the user left off — no gemini flash, no refetch dance.
  // Server settings win only when the user has never picked here (guarded
  // in the catalog effect below via userPickedRef).
  const [persisted] = useState<PersistedChatState>(loadPersistedChat);
  const [turns, setTurns] = useState<Turn[]>(persisted.turns ?? []);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [provider, setProvider] = useState(persisted.provider || "gemini");
  const [model, setModel] = useState(persisted.model || "");
  const [providerOptions, setProviderOptions] = useState<ProviderOption[]>([
    {
      name: "gemini",
      label: "Gemini",
      models: [],
      defaultModel: "",
      envVar: "GEMINI_API_KEY",
      custom: false,
      hasKey: false,
    },
    {
      name: "openai",
      label: "OpenAI",
      models: [],
      defaultModel: "",
      envVar: "OPENAI_API_KEY",
      custom: false,
      hasKey: false,
    },
    {
      name: "anthropic",
      label: "Anthropic",
      models: [],
      defaultModel: "",
      envVar: "ANTHROPIC_API_KEY",
      custom: false,
      hasKey: false,
    },
    {
      name: "ollama",
      label: "Ollama",
      models: [],
      defaultModel: "",
      envVar: null,
      custom: false,
      hasKey: false,
    },
  ]);
  const [notice, setNotice] = useState<string | null>(null);
  const [folderTrusted, setFolderTrusted] = useState<boolean | null>(null);
  const [trustBusy, setTrustBusy] = useState(false);
  const [showScrollButton, setShowScrollButton] = useState(false);
  const scrollHostRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const activeTurnRef = useRef<string | null>(null);
  const conversationIdRef = useRef<string | null>(persisted.conversationId ?? null);
  // True once the user (or a previous session) picked provider/model here;
  // the catalog effect must not override that with server defaults.
  const userPickedRef = useRef(Boolean(persisted.provider || persisted.model));

  // Persist selection + conversation (bounded) on every change.
  useEffect(() => {
    try {
      const state: PersistedChatState = {
        provider,
        model,
        conversationId: conversationIdRef.current,
        turns: turns.slice(-MAX_PERSISTED_TURNS),
      };
      window.localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Storage full/blocked: chat still works, just without restore.
    }
  }, [provider, model, turns]);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, []);

  // C4: show the folder-trust notice and the Trust button for this project.
  useEffect(() => {
    (async () => {
      try {
        const res = await apiFetch("/api/project/trust");
        if (!res.ok) return;
        const data = await res.json();
        setFolderTrusted(Boolean(data.trusted));
      } catch {
        /* trust state is optional on older backends */
      }
    })();
  }, []);

  const toggleFolderTrust = async () => {
    if (folderTrusted === null || trustBusy) return;
    setTrustBusy(true);
    try {
      const res = await apiFetch("/api/project/trust", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trusted: !folderTrusted }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setFolderTrusted(Boolean(data.trusted));
      // C4: keep-alive pages (Skills) refetch project sources after a toggle.
      window.dispatchEvent(new Event("unboundcode:trust-changed"));
    } catch {
      setNotice("Could not change folder trust.");
    } finally {
      setTrustBusy(false);
    }
  };

  // The backend owns the provider catalog, so new providers and custom
  // OpenAI-compatible endpoints appear in the picker automatically — with
  // the same detail the terminal menu shows: each provider's models,
  // default model, and whether a key is available.
  useEffect(() => {
    (async () => {
      try {
        const [catalogRes, settingsRes] = await Promise.all([
          apiFetch("/api/settings/providers"),
          apiFetch("/api/settings"),
        ]);
        const catalog = await catalogRes.json();
        const settings = settingsRes.ok ? await settingsRes.json() : {};
        const keyed = settings.providers || {};
        const list: ProviderOption[] = (catalog.providers || []).map(
          (p: {
            name: string;
            display_name?: string;
            models?: string[];
            default_model?: string;
            env_var?: string | null;
            docs_url?: string | null;
            base_url?: string | null;
            custom?: boolean;
          }) => ({
            name: p.name,
            label: p.display_name || p.name,
            models: p.models || [],
            defaultModel: p.default_model || "",
            envVar: p.env_var ?? null,
            docsUrl: p.docs_url,
            baseUrl: p.base_url,
            custom: Boolean(p.custom),
            hasKey: Boolean(keyed[p.name]?.has_key),
          }),
        );
        if (!list.length) return;
        setProviderOptions(list);
        // A restored/user pick wins over server defaults — this is what
        // caused the visible gemini→openrouter flash on every mount.
        if (userPickedRef.current) return;
        // Start from the saved default provider/model, like the terminal.
        const savedProvider = settings.default_provider;
        const initial =
          list.find((p) => p.name === savedProvider) || list[0];
        setProvider(initial.name);
        // Keep a saved custom model id even when the catalog does not list it.
        const savedModel = String(
          keyed[initial.name]?.model || initial.defaultModel || "",
        );
        setModel(savedModel || initial.defaultModel || initial.models[0] || "");
      } catch {
        /* keep the built-in fallback list */
      }
    })();
  }, []);

  const activeProvider = providerOptions.find((p) => p.name === provider);
  const modelOptions = activeProvider?.models || [];
  const activeModel =
    model || activeProvider?.defaultModel || modelOptions[0] || "";

  const chooseProvider = (name: string) => {
    userPickedRef.current = true;
    setProvider(name);
    const next = providerOptions.find((p) => p.name === name);
    setModel(next?.defaultModel || next?.models[0] || "");
  };

  const chooseModel = (next: string) => {
    userPickedRef.current = true;
    setModel(next);
  };

  // Track whether the reader is at the bottom. Streaming deltas must not
  // yank the viewport while someone is reading an earlier tool result.
  useEffect(() => {
    const viewport = scrollHostRef.current?.querySelector<HTMLElement>(
      '[data-slot="scroll-area-viewport"]',
    );
    if (!viewport) return;
    const onScroll = () => {
      const distance =
        viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight;
      stickToBottomRef.current = distance < 96;
      setShowScrollButton(distance >= 240);
    };
    viewport.addEventListener("scroll", onScroll, { passive: true });
    return () => viewport.removeEventListener("scroll", onScroll);
  }, []);

  // Auto-scroll while dragging a text selection near the top or bottom of the
  // chat viewport, so a copy selection can continue past what is on screen.
  // The browser does not reliably edge-scroll this nested scroll area itself.
  useEffect(() => {
    const viewport = scrollHostRef.current?.querySelector<HTMLElement>(
      '[data-slot="scroll-area-viewport"]',
    );
    if (!viewport) return;

    const EDGE = 64; // px from an edge where auto-scroll starts
    const MAX_SPEED = 1200; // px per second at the edge and beyond
    let dragging = false;
    let pointerX = 0;
    let pointerY = 0;
    let rafId = 0;
    let lastTime = 0;
    let position = 0;

    // While the pointer sits at the edge, keep the browser selection attached
    // to the caret under the (clamped) pointer as new content scrolls in.
    const extendSelection = () => {
      const selection = window.getSelection();
      if (!selection || selection.rangeCount === 0 || selection.isCollapsed) {
        return;
      }
      const rect = viewport.getBoundingClientRect();
      const x = Math.min(Math.max(pointerX, rect.left + 4), rect.right - 16);
      const y = Math.min(Math.max(pointerY, rect.top + 4), rect.bottom - 4);
      let range: Range | null = null;
      if (typeof document.caretRangeFromPoint === "function") {
        range = document.caretRangeFromPoint(x, y);
      } else {
        const caretPositionFromPoint = (
          document as Document & {
            caretPositionFromPoint?: (
              clientX: number,
              clientY: number,
            ) => { offsetNode: Node; offset: number } | null;
          }
        ).caretPositionFromPoint;
        const caret = caretPositionFromPoint?.(x, y);
        if (caret) {
          range = document.createRange();
          range.setStart(caret.offsetNode, caret.offset);
          range.collapse(true);
        }
      }
      if (!range) return;
      try {
        selection.extend(range.startContainer, range.startOffset);
      } catch {
        // The caret can fall outside the selection's tree (for example in a
        // nested output box); keep the browser's own selection in that case.
      }
    };

    const stop = () => {
      dragging = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
    };

    const tick = (now: number) => {
      rafId = 0;
      if (!dragging) return;
      const rect = viewport.getBoundingClientRect();
      let speed = 0;
      if (pointerY < rect.top + EDGE) {
        speed = -Math.min((rect.top + EDGE - pointerY) / EDGE, 1) * MAX_SPEED;
      } else if (pointerY > rect.bottom - EDGE) {
        speed =
          Math.min((pointerY - (rect.bottom - EDGE)) / EDGE, 1) * MAX_SPEED;
      }
      if (speed === 0) {
        lastTime = 0;
        return;
      }
      const dt = lastTime ? Math.min((now - lastTime) / 1000, 0.05) : 0;
      lastTime = now;
      const maxScroll = viewport.scrollHeight - viewport.clientHeight;
      if (maxScroll > 0) {
        position = Math.min(Math.max(position + speed * dt, 0), maxScroll);
        viewport.scrollTop = position;
        extendSelection();
      }
      rafId = requestAnimationFrame(tick);
    };

    const ensureLoop = () => {
      if (!dragging || rafId) return;
      position = viewport.scrollTop;
      lastTime = 0;
      rafId = requestAnimationFrame(tick);
    };

    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0) return;
      if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
      const target = event.target as Element | null;
      if (
        target?.closest?.(
          '[data-slot="scroll-area-scrollbar"], [data-slot="scroll-area-thumb"]',
        )
      ) {
        return;
      }
      dragging = true;
      pointerX = event.clientX;
      pointerY = event.clientY;
    };

    const onPointerMove = (event: PointerEvent) => {
      if (!dragging) return;
      if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
      if (event.buttons === 0) {
        stop();
        return;
      }
      pointerX = event.clientX;
      pointerY = event.clientY;
      ensureLoop();
    };

    const onPointerUp = () => stop();
    const onBlur = () => stop();

    viewport.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    window.addEventListener("blur", onBlur);
    return () => {
      stop();
      viewport.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  useEffect(() => {
    if (!stickToBottomRef.current) return;
    const viewport = scrollHostRef.current?.querySelector<HTMLElement>(
      '[data-slot="scroll-area-viewport"]',
    );
    if (viewport) viewport.scrollTop = viewport.scrollHeight;
  }, [turns]);

  const patchTurn = useCallback(
    (id: string | null, updater: (turn: Turn) => Partial<Turn>) => {
      if (!id) return;
      setTurns((prev) =>
        prev.map((turn) => (turn.id === id ? { ...turn, ...updater(turn) } : turn)),
      );
    },
    [],
  );

  const applyEvent = useCallback(
    (data: ChatEvent) => {
      const turnId = activeTurnRef.current;
      switch (data.type) {
        case "start":
          if (data.conversation_id) conversationIdRef.current = data.conversation_id;
          break;
        case "thinking_start":
          patchTurn(turnId, () => ({ status: "thinking" }));
          break;
        case "thinking_delta":
          patchTurn(turnId, (turn) => ({
            thinking: turn.thinking + (data.text || ""),
            status: "thinking",
          }));
          break;
        case "thinking_end":
          patchTurn(turnId, (turn) =>
            turn.status === "thinking" ? { status: "running" } : {},
          );
          break;
        case "stream_reset":
          patchTurn(turnId, () => ({ thinking: "", content: "" }));
          break;
        case "content_delta":
          patchTurn(turnId, (turn) => ({
            content: turn.content + (data.text || ""),
            status: "streaming",
          }));
          break;
        case "tool_call": {
          // Tool ids such as call_0 repeat in every loop iteration, so keep
          // the wire id for matching and give each card a unique React key.
          const wireId = String(data.id || "");
          patchTurn(turnId, (turn) => ({
            status: "running",
            // Text streamed before a tool call belongs to that intermediate
            // step, not the final answer; do not concatenate the next step.
            content: "",
            tools: [
              ...turn.tools,
              {
                id: `${wireId || "tool"}-${newId()}`,
                wireId,
                name: String(data.name || "tool"),
                display: data.display || {},
                status: "running",
              },
            ],
          }));
          break;
        }
        case "tool_result":
          patchTurn(turnId, (turn) => ({
            tools: turn.tools.map((tool) =>
              tool.wireId === String(data.id) &&
              (tool.status === "running" || tool.status === "waiting")
                ? {
                    ...tool,
                    status: data.success ? "success" : "error",
                    output: data.output || "",
                    error: data.error || undefined,
                    truncated: Boolean(data.truncated),
                  }
                : tool,
            ),
          }));
          break;
        case "approval_request":
          patchTurn(turnId, (turn) => ({
            status: "waiting",
            approval: {
              id: String(data.id || ""),
              tool: String(data.tool || "tool"),
              display: data.display || {},
              reason: String(data.reason || ""),
            },
            tools: turn.tools.map((tool) =>
              tool.status === "running" ? { ...tool, status: "waiting" } : tool,
            ),
          }));
          break;
        case "approval_result":
          // Ignore a late result for an approval from an earlier step.
          patchTurn(turnId, (turn) =>
            turn.approval && turn.approval.id === String(data.id)
              ? {
                  status: "running",
                  approval: {
                    ...turn.approval,
                    decision: data.cancelled
                      ? "cancelled"
                      : data.expired
                        ? "expired"
                        : data.approved
                          ? "approved"
                          : "denied",
                  },
                  tools: turn.tools.map((tool) =>
                    tool.status === "waiting"
                      ? { ...tool, status: "running" }
                      : tool,
                  ),
                }
              : {},
          );
          break;
        case "response":
          if (data.conversation_id) conversationIdRef.current = data.conversation_id;
          patchTurn(turnId, () => ({
            content: data.content || "",
            status: "done",
            approval: null,
          }));
          break;
        case "error":
          // An error frame always ends the turn, including pre-turn failures
          // such as rate limits, so never leave the composer disabled.
          patchTurn(turnId, (turn) => ({
            error: data.content || "Something went wrong.",
            status:
              data.content === "Turn cancelled." ? "cancelled" : "error",
            tools: turn.tools.map((tool) =>
              tool.status === "running" || tool.status === "waiting"
                ? { ...tool, status: "error" as const }
                : tool,
            ),
            approval:
              turn.approval && !turn.approval.decision
                ? { ...turn.approval, decision: "denied" }
                : turn.approval,
          }));
          activeTurnRef.current = null;
          setIsLoading(false);
          break;
        case "done":
          patchTurn(turnId, (turn) => {
            const inFlight =
              turn.status === "thinking" ||
              turn.status === "running" ||
              turn.status === "streaming" ||
              turn.status === "waiting";
            const pendingApproval = Boolean(
              turn.approval && !turn.approval.decision,
            );
            if (!inFlight && !pendingApproval) return {};
            return {
              ...(inFlight
                ? {
                    status: "error" as const,
                    error: turn.error || "The turn ended without a response.",
                    tools: turn.tools.map((tool) =>
                      tool.status === "running" || tool.status === "waiting"
                        ? { ...tool, status: "error" as const }
                        : tool,
                    ),
                  }
                : {}),
              ...(pendingApproval
                ? {
                    approval: {
                      ...turn.approval!,
                      decision: "expired" as const,
                    },
                  }
                : {}),
            };
          });
          activeTurnRef.current = null;
          setIsLoading(false);
          break;
        default:
          break;
      }
    },
    [patchTurn],
  );

  const failActiveTurn = useCallback(
    (message: string) => {
      const turnId = activeTurnRef.current;
      activeTurnRef.current = null;
      if (!turnId) return;
      // A dropped socket must never leave a spinner running forever.
      patchTurn(turnId, (turn) => {
        if (
          turn.status === "done" ||
          turn.status === "error" ||
          turn.status === "cancelled"
        ) {
          return {};
        }
        return {
          status: "error" as const,
          error: turn.error || message,
          tools: turn.tools.map((tool) =>
            tool.status === "running" || tool.status === "waiting"
              ? { ...tool, status: "error" as const }
              : tool,
          ),
          approval:
            turn.approval && !turn.approval.decision
              ? { ...turn.approval, decision: "denied" }
              : turn.approval,
        };
      });
    },
    [patchTurn],
  );

  const connect = useCallback((): WebSocket => {
    // In dev the API runs on the backend port while the UI is on :3000;
    // rewrites do not proxy WebSocket upgrades. Production is same-origin.
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host =
      process.env.NODE_ENV === "development"
        ? `${window.location.hostname}:8765`
        : window.location.host;
    const ws = new WebSocket(`${scheme}//${host}/api/chat`);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      try {
        applyEvent(JSON.parse(event.data));
      } catch {
        // Ignore malformed frames; a dropped event never closes the chat.
      }
    };

    ws.onerror = () => {
      setIsLoading(false);
      setNotice("Connection error. Please try again.");
      wsRef.current = null;
      failActiveTurn("Connection error before the turn finished.");
    };

    ws.onclose = (event) => {
      wsRef.current = null;
      setIsLoading(false);
      failActiveTurn("Connection closed before the turn finished.");
      if (event.code === 4401) {
        setNotice(
          "Dashboard session expired. Reopen the URL printed by `unboundcode web`.",
        );
      }
    };

    return ws;
  }, [applyEvent, failActiveTurn]);

  // Auto-grow the composer up to its max height, then scroll internally.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input]);

  const scrollToBottom = useCallback(() => {
    stickToBottomRef.current = true;
    setShowScrollButton(false);
    const viewport = scrollHostRef.current?.querySelector<HTMLElement>(
      '[data-slot="scroll-area-viewport"]',
    );
    viewport?.scrollTo({ top: viewport.scrollHeight, behavior: "smooth" });
  }, []);

  const sendMessage = async () => {
    if (!input.trim() || isLoading) return;

    const userMessage = input.trim();
    const turnId = newId();
    setInput("");
    setNotice(null);
    stickToBottomRef.current = true;
    setTurns((prev) => [
      ...prev,
      {
        id: turnId,
        user: userMessage,
        thinking: "",
        content: "",
        tools: [],
        approval: null,
        status: "thinking",
      },
    ]);
    activeTurnRef.current = turnId;
    setIsLoading(true);

    const payload = JSON.stringify({
      message: userMessage,
      provider,
      model: activeModel || undefined,
      conversation_id: conversationIdRef.current,
      stream: true,
    });

    const existing = wsRef.current;
    if (existing?.readyState === WebSocket.OPEN) {
      existing.send(payload);
      return;
    }

    try {
      const ws = connect();
      ws.onopen = () => ws.send(payload);
    } catch (error) {
      setIsLoading(false);
      patchTurn(turnId, () => ({ status: "error", error: String(error) }));
    }
  };

  const cancelTurn = () => {
    const ws = wsRef.current;
    if (ws?.readyState !== WebSocket.OPEN) {
      setNotice("Connection lost; this turn can no longer be stopped.");
      return;
    }
    ws.send(JSON.stringify({ type: "cancel" }));
  };

  const respondToApproval = (approvalId: string, approved: boolean) => {
    const ws = wsRef.current;
    if (ws?.readyState !== WebSocket.OPEN) {
      setNotice(
        "Connection lost; the permission request can no longer be answered.",
      );
      return;
    }
    ws.send(JSON.stringify({ type: "approval", id: approvalId, approved }));
    patchTurn(activeTurnRef.current, (turn) => ({
      status: "running",
      approval: turn.approval
        ? { ...turn.approval, decision: approved ? "approved" : "denied" }
        : null,
    }));
  };

  return (
    <div className="flex h-full flex-col">
      {/* Header */}
      <div className="app-header">
        <h1 className="flex items-center gap-2 text-xl font-semibold tracking-tight">
          <MessageSquare className="h-5 w-5 text-brand-2" /> Chat
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Watch the model think, run commands, and ask for permission.
        </p>
      </div>

      {folderTrusted === false && (
        <div className="flex items-center justify-between gap-3 border-b border-amber-900/40 bg-amber-950/20 px-6 py-2 text-xs text-amber-200">
          <span>
            This folder is not trusted. Its instructions, skills, memory, hooks,
            and LSP are not loaded.
          </span>
          <Button
            size="sm"
            variant="outline"
            onClick={toggleFolderTrust}
            disabled={trustBusy}
          >
            Trust
          </Button>
        </div>
      )}
      {folderTrusted === true && (
        <div className="flex items-center justify-end border-b border-border bg-card/40 px-6 py-1.5 text-[11px] text-muted-foreground">
          <Button
            size="sm"
            variant="ghost"
            onClick={toggleFolderTrust}
            disabled={trustBusy}
          >
            Trusted (click to remove)
          </Button>
        </div>
      )}

      {/* Messages */}
      <ScrollArea ref={scrollHostRef} className="min-h-0 flex-1">
        <div className="px-6 py-4">
          {turns.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-20 text-center">
              <motion.div
                animate={{ y: [0, -10, 0] }}
                transition={{ repeat: Infinity, duration: 3 }}
                className="mb-5"
              >
                <BrandMark className="h-16 w-16" />
              </motion.div>
              <h3 className="text-lg font-medium text-foreground">Start a conversation</h3>
              <p className="mt-2 max-w-md text-sm text-muted-foreground">
                Ask UnboundCode to help with coding, debugging, or any development
                task. Thinking, tool calls, and approvals appear here live.
              </p>
              <div className="mt-6 flex max-w-lg flex-wrap items-center justify-center gap-2">
                {[
                  "Explain this codebase",
                  "Find and fix failing tests",
                  "Review my recent changes",
                  "Add tests for the utils module",
                ].map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    onClick={() => {
                      setInput(suggestion);
                      textareaRef.current?.focus();
                    }}
                    className="rounded-full border border-border bg-card/60 px-3.5 py-1.5 text-xs text-muted-foreground shadow-sm transition-all hover:border-brand/50 hover:text-foreground hover:shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6">
              {turns.map((turn) => {
                return (
                  <div key={turn.id} className="space-y-3">
                    {/* User */}
                    <motion.div
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      className="flex justify-end gap-3"
                    >
                      <div className="max-w-[85%] rounded-2xl rounded-br-md border border-brand/30 bg-brand/15 px-4 py-2.5 text-sm text-foreground">
                        <p className="whitespace-pre-wrap break-words">{turn.user}</p>
                      </div>
                      <div className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg bg-accent ring-1 ring-border">
                        <User className="h-4 w-4 text-muted-foreground" />
                      </div>
                    </motion.div>

                    {/* Assistant */}
                    <motion.div
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      className="flex gap-3"
                    >
                      <div
                        className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg bg-accent ring-1 ring-border"
                        aria-hidden="true"
                      >
                        <BrandMark plain className="h-5 w-5" />
                      </div>
                      <div className="min-w-0 flex-1 space-y-2 rounded-2xl rounded-tl-md border border-border bg-card p-4">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-medium text-muted-foreground">
                            UnboundCode
                          </span>
                          <TurnStatusPill status={turn.status} />
                        </div>

                        <ThinkingPanel
                          text={turn.thinking}
                          live={turn.status === "thinking"}
                        />

                        {turn.tools.length > 0 && (
                          <div className="space-y-2">
                            {turn.tools.map((tool) => (
                              <ToolCard key={tool.id} tool={tool} />
                            ))}
                          </div>
                        )}

                        {turn.approval && (
                          <ApprovalCard
                            approval={turn.approval}
                            onRespond={(approved) =>
                              respondToApproval(turn.approval!.id, approved)
                            }
                          />
                        )}

                        {(turn.content || turn.status === "streaming") && (
                          <div className="text-sm text-zinc-100">
                            <Streamdown
                              isAnimating={turn.status === "streaming"}
                              components={SAFE_MARKDOWN_COMPONENTS}
                            >
                              {turn.content || " "}
                            </Streamdown>
                          </div>
                        )}

                        {turn.status === "thinking" && !turn.thinking && (
                          <div className="flex items-center gap-2 text-xs text-zinc-500">
                            <Sparkles className="h-3.5 w-3.5 animate-pulse text-violet-400" />
                            Thinking about your request…
                          </div>
                        )}

                        {turn.error && (
                          <div
                            className={`rounded-lg border px-3 py-2 text-xs ${
                              turn.status === "cancelled"
                                ? "border-zinc-800 bg-zinc-900/60 text-zinc-400"
                                : "border-red-900/50 bg-red-950/30 text-red-300"
                            }`}
                          >
                            {turn.error}
                          </div>
                        )}
                      </div>
                    </motion.div>
                  </div>
                );
              })}

            </div>
          )}
        </div>
      </ScrollArea>

      {/* Scroll to bottom (appears while reading history) */}
      <AnimatePresence>
        {showScrollButton && (
          <motion.button
            type="button"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 6 }}
            onClick={scrollToBottom}
            aria-label="Scroll to latest message"
            title="Scroll to latest"
            className="absolute bottom-36 left-1/2 z-20 flex h-9 w-9 -translate-x-1/2 items-center justify-center rounded-full border border-border bg-card/90 text-muted-foreground shadow-xl backdrop-blur-xl transition-colors hover:border-brand/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60"
          >
            <ChevronDown className="h-4 w-4" />
          </motion.button>
        )}
      </AnimatePresence>

      {/* Input */}
      <div className="border-t border-border bg-card/60 p-4 backdrop-blur-xl">
        <div className="mx-auto max-w-3xl">
          <AnimatePresence>
            {notice && (
              <motion.div
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="mb-3 rounded-lg border border-red-900/50 bg-red-950/30 px-3 py-2 text-xs text-red-300"
              >
                {notice}
              </motion.div>
            )}
          </AnimatePresence>
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <ProviderPicker
              providers={providerOptions}
              value={provider}
              onChange={chooseProvider}
            />
            <ModelPicker
              models={modelOptions}
              value={activeModel}
              defaultModel={activeProvider?.defaultModel || ""}
              providerLabel={activeProvider?.label || provider}
              onChange={chooseModel}
            />
            <span className="text-xs text-muted-foreground">
              Commands ask for approval before running.
            </span>
          </div>
          <div className="flex gap-2">
            <Textarea
              ref={textareaRef}
              placeholder="Ask UnboundCode anything..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              className="max-h-[200px] min-h-[48px] flex-1 resize-none overflow-y-auto"
              rows={1}
              aria-label="Message UnboundCode"
            />
            <Button
              onClick={isLoading ? cancelTurn : sendMessage}
              disabled={!isLoading && !input.trim()}
              aria-label={isLoading ? "Stop this turn" : "Send message"}
              title={isLoading ? "Stop this turn" : "Send message"}
              className={
                isLoading
                  ? "h-12 w-12 bg-accent text-foreground hover:bg-accent/70"
                  : "h-12 w-12 bg-gradient-to-br from-brand-2 via-brand to-brand-3 shadow-[0_12px_30px_-12px_var(--primary)] hover:brightness-110"
              }
            >
              {isLoading ? (
                <Square className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Send className="h-4 w-4" />
              )}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
