"use client";
import { apiFetch } from "@/lib/api";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Archive,
  Brain,
  Check,
  ChevronRight,
  ChevronsUpDown,
  Database,
  FileText,
  GitBranch,
  History,
  RefreshCw,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

interface Project {
  id: string;
  name: string;
  root: string;
  missing: boolean;
  last_used: string | null;
  session_count: number;
  fact_count: number;
  pending: number;
  archived: number;
  repo_state: "none" | "initialized" | "stale" | string;
  worktree_count: number;
  sources: string[];
}

interface Worktree {
  id: string;
  path: string;
  branch: string | null;
  is_main: boolean;
  exists: boolean;
}

interface ProjectDetail extends Project {
  worktrees: Worktree[];
  last_sync: string | null;
  this_worktree_id: string | null;
}

interface Presence {
  this: boolean;
  other: boolean;
}

interface PresenceWorktree {
  id: string | null;
  branch: string | null;
  is_main: boolean;
  present: boolean;
}

interface Fact {
  uid: string;
  type: string;
  scope: string;
  status: string;
  subject: string;
  predicate: string | null;
  content: string;
  tags: string[];
  updated_at: string;
  source_count: number;
  needs_review: boolean;
  review_reason?: string | null;
  superseded_by: number | null;
  presence: Presence;
  file_path: string | null;
  created_by: string;
}

interface Source {
  path: string;
  line_start: number;
  line_end: number;
  last_seen_hash: string | null;
  last_seen_at: string | null;
  worktree_id: string | null;
  worktree_branch: string | null;
}

interface FactLink {
  source_uid: string | null;
  target_uid: string | null;
  rel: string;
  strength: number;
}

interface FactDetail extends Fact {
  rationale: string | null;
  origin: string;
  repo_path: string | null;
  confidence: number;
  importance: number;
  created_at: string;
  valid_to: string | null;
  superseded_by_uid: string | null;
  review_reason: string | null;
  presence_worktrees: PresenceWorktree[];
  sources: Source[];
  links: FactLink[];
  events: Array<Record<string, unknown>>;
}

interface Counts {
  total: number;
  by_status: Record<string, number>;
  by_type: Record<string, number>;
  by_scope: Record<string, number>;
  pending: number;
  needs_review: number;
  stale_sources?: number;
  repo_facts: number;
}

interface Stats {
  project: Counts;
  global: Counts;
  index: { db_bytes: number; total: number };
}

interface Health {
  ok: boolean;
  repo_state: string;
  failed_jobs: number;
  last_job_error: string | null;
  last_fallback?: string | null;
  jobs: Record<string, number>;
  extraction: string;
  light_model: string | null;
  last_hosted_job_at: string | null;
  hosted_available: boolean;
  missing?: Record<string, boolean>;
}

interface ExtractionSettings {
  mode: "off" | "local" | "hosted";
  model: string | null;
  provider: string | null;
  hosted_available: boolean;
  any_provider_ready: boolean;
  unavailable_reason: string | null;
  last_hosted_job_at: string | null;
  applies_to: string;
  can_hard_delete?: boolean;
}

interface DecisionSettings {
  configured: boolean;
  model: string | null;
  provider: string | null;
  available: boolean;
  key_set: boolean;
  stages: string[];
  data_leaves: boolean;
  destination: string | null;
  thresholds: { review: number; act: number };
  bypassed: string[];
  fallbacks?: Record<string, string>;
  rerank_allowed: boolean;
  cost_today_usd: number;
}

const DECISION_MODELS = [
  "openrouter:typesafe/jev-1.14",
  "gemini:gemini-decision-1",
];

interface Job {
  id: number;
  kind: string;
  status: string;
  tries: number;
  max_tries: number;
  last_error: string | null;
  estimated_tokens?: number | null;
  fallback?: string | null;
  created_at: string;
}

async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body) headers.set("Content-Type", "application/json");
  const response = await apiFetch(path, {
    ...init,
    headers,
    credentials: "same-origin",
  });
  const data = await response.json().catch(() => ({}));
  if (response.status === 401) {
    // The shell owns the reconnect screen; a page that outlives the 12-hour
    // cookie must not keep showing stale memory data behind an error banner.
    window.dispatchEvent(new Event("unboundcode:unauthorized"));
  }
  if (!response.ok) {
    throw new Error(data.error || data.detail?.error || `Request failed (${response.status})`);
  }
  return data as T;
}

const STATUSES = ["active", "needs_review", "pending", "archived", "superseded"];
const TYPES = ["decision", "convention", "gotcha", "fact", "preference"];

interface UrlState {
  project: string;
  scope: "project" | "global";
  status: string;
  type: string;
  q: string;
  worktree: string;
}

function readUrlState(): UrlState {
  if (typeof window === "undefined") {
    return { project: "", scope: "project", status: "active", type: "", q: "", worktree: "this" };
  }
  const params = new URLSearchParams(window.location.search);
  const scope = params.get("scope") === "global" ? "global" : "project";
  const status = STATUSES.includes(params.get("status") || "") ? params.get("status")! : "active";
  const type = TYPES.includes(params.get("type") || "") ? params.get("type")! : "";
  return {
    project: params.get("project") || "",
    scope,
    status,
    type,
    q: params.get("q") || "",
    worktree: params.get("worktree") || "this",
  };
}

function shortDate(value: string | null | undefined) {
  if (!value) return "—";
  return value.replace("T", " ").replace("Z", "").slice(0, 16);
}

function repoDot(state: string) {
  if (state === "initialized") return "bg-emerald-500";
  if (state === "stale") return "bg-amber-500";
  return "bg-zinc-600";
}

function repoLabel(state: string) {
  if (state === "initialized") return "Repo memory ready";
  if (state === "stale") return "Sources changed; sync needed";
  return "No repo memory yet";
}

interface MemoryPageProps {
  onNavigate?: (page: string) => void;
}

const MEMORY_STORAGE_KEY = "unboundcode-memory-state-v1";

function loadPersistedMemory(): { projectId: string; scope: "project" | "global" } {
  try {
    const raw = window.localStorage.getItem(MEMORY_STORAGE_KEY);
    if (!raw) return { projectId: "", scope: "project" };
    const parsed = JSON.parse(raw) as { projectId?: unknown; scope?: unknown };
    return {
      projectId: typeof parsed.projectId === "string" ? parsed.projectId : "",
      scope: parsed.scope === "global" ? "global" : "project",
    };
  } catch {
    return { projectId: "", scope: "project" };
  }
}

export default function MemoryPage({ onNavigate }: MemoryPageProps = {}) {
  const [persistedMemory] = useState(loadPersistedMemory);
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState<string>(persistedMemory.projectId);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [scope, setScope] = useState<"project" | "global">(persistedMemory.scope);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        MEMORY_STORAGE_KEY,
        JSON.stringify({ projectId, scope }),
      );
    } catch {
      // Storage unavailable: page still works without restore.
    }
  }, [projectId, scope]);
  const [status, setStatus] = useState("active");
  const [type, setType] = useState("");
  const [worktree, setWorktree] = useState("this");
  const [searchInput, setSearchInput] = useState("");
  const [query, setQuery] = useState("");
  const [facts, setFacts] = useState<Fact[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [settings, setSettings] = useState<ExtractionSettings | null>(null);
  const [decision, setDecision] = useState<DecisionSettings | null>(null);
  const [decisionModel, setDecisionModel] = useState("");
  const [decisionStages, setDecisionStages] = useState<string[]>([]);
  const [decisionKey, setDecisionKey] = useState("");
  const [decisionBusy, setDecisionBusy] = useState(false);
  const [decisionMessage, setDecisionMessage] = useState("");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState<FactDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [factsLoading, setFactsLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [settingsModel, setSettingsModel] = useState("");
  const [providerLabels, setProviderLabels] = useState<Record<string, string>>({});
  const [modelProvider, setModelProvider] = useState("");
  const [modelSuggestions, setModelSuggestions] = useState<string[]>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerQuery, setPickerQuery] = useState("");
  const [replaceTarget, setReplaceTarget] = useState<Fact | null>(null);
  const [replaceContent, setReplaceContent] = useState("");
  const [replaceReason, setReplaceReason] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<Fact | null>(null);
  const [deleteTyped, setDeleteTyped] = useState("");

  const urlReady = useRef(false);
  const skipUrlWrite = useRef(false);
  const previousUrl = useRef<{ project: string; scope: string } | null>(null);
  const factsAbort = useRef<AbortController | null>(null);
  const projectPoll = useRef(0);
  const searchRef = useRef<HTMLInputElement>(null);

  const projectQuery = projectId ? `project=${encodeURIComponent(projectId)}` : "";

  // Live search: debounce typing so the list filters as you type instead of
  // only on Enter/Search. URL writes stay replaceState (handled below).
  useEffect(() => {
    if (searchInput === query) return;
    const timer = window.setTimeout(() => setQuery(searchInput), 300);
    return () => window.clearTimeout(timer);
  }, [searchInput, query]);

  // "/" focuses the search box from anywhere on the page (unless the user is
  // already typing in a field, where "/" is just a character).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "/" || event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      event.preventDefault();
      searchRef.current?.focus();
      searchRef.current?.select();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ── URL hydration and writes (mount-only, no hydration mismatch) ────────
  useEffect(() => {
    const state = readUrlState();
    setScope(state.scope);
    setStatus(state.status);
    setType(state.type);
    setQuery(state.q);
    setSearchInput(state.q);
    setWorktree(state.worktree);
    urlReady.current = true;
  }, []);

  useEffect(() => {
    if (!urlReady.current) return;
    if (!projectId && scope !== "global") return;
    if (skipUrlWrite.current) {
      skipUrlWrite.current = false;
      previousUrl.current = { project: projectId, scope };
      return;
    }
    const previous = previousUrl.current;
    const push =
      previous !== null &&
      (previous.project !== projectId || previous.scope !== scope);
    previousUrl.current = { project: projectId, scope };
    const url = new URL(window.location.href);
    url.searchParams.set("page", "memory");
    if (projectId) url.searchParams.set("project", projectId);
    else url.searchParams.delete("project");
    url.searchParams.set("scope", scope);
    url.searchParams.set("status", status);
    if (type) url.searchParams.set("type", type);
    else url.searchParams.delete("type");
    if (query) url.searchParams.set("q", query);
    else url.searchParams.delete("q");
    if (scope === "project" && worktree) url.searchParams.set("worktree", worktree);
    else url.searchParams.delete("worktree");
    if (push) {
      window.history.pushState({ page: "memory" }, "", url);
    } else {
      window.history.replaceState({ page: "memory" }, "", url);
    }
  }, [projectId, scope, status, type, worktree, query]);

  useEffect(() => {
    const onPopState = () => {
      const next = readUrlState();
      if (!new URLSearchParams(window.location.search).get("page")) return;
      skipUrlWrite.current = true;
      setScope(next.scope);
      setStatus(next.status);
      setType(next.type);
      setQuery(next.q);
      setSearchInput(next.q);
      setWorktree(next.worktree);
      if (next.project) setProjectId(next.project);
      setSelected(null);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const selectProject = (id: string) => {
    setProjectId(id);
    setWorktree("this");
    setSelected(null);
    setPickerOpen(false);
    setPickerQuery("");
  };

  const loadProjects = useCallback(async function loadProjectsInner() {
    const data = await api<{
      default_id: string | null;
      projects: Project[];
      refreshing?: boolean;
    }>("/api/projects");
    if (data.refreshing && (data.projects || []).length === 0) {
      // A cold catalog with thousands of sessions warms in the API's caching
      // thread; keep the spinner instead of claiming there are no projects.
      if (projectPoll.current < 120) {
        projectPoll.current += 1;
        window.setTimeout(() => {
          void loadProjectsInner().catch((err) => {
            setError(String(err.message || err));
            setLoading(false);
          });
        }, 1000);
        return;
      }
      projectPoll.current = 0;
      setLoading(false);
      setError("The project catalog is taking too long to refresh. Reload to check again.");
      return;
    }
    projectPoll.current = 0;
    setProjects(data.projects || []);
    const requested = readUrlState().project;
    const valid = data.projects.some((project) => project.id === requested);
    const fallback =
      data.default_id || data.projects.find((project) => !project.missing)?.id || "";
    const next = valid ? requested : fallback;
    if (next) setProjectId(next);
    if (!next) setLoading(false);
  }, []);

  useEffect(() => {
    loadProjects().catch((err) => {
      setError(String(err.message || err));
      setLoading(false);
    });
  }, [loadProjects]);

  useEffect(() => {
    let cancelled = false;
    api<{
      providers: Record<string, { display_name: string; has_key: boolean }>;
    }>("/api/settings")
      .then((data) => {
        if (cancelled) return;
        const labels: Record<string, string> = {};
        Object.entries(data.providers || {}).forEach(([name, provider]) => {
          if (provider.has_key) labels[name] = provider.display_name || name;
        });
        setProviderLabels(labels);
        setModelProvider((current) => current || Object.keys(labels)[0] || "");
      })
      .catch(() => {
        // The memory settings card still works with a manually typed model.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!modelProvider) {
      setModelSuggestions([]);
      return;
    }
    let cancelled = false;
    api<{ models: string[]; custom_models?: string[] }>(
      `/api/settings/models/${encodeURIComponent(modelProvider)}`,
    )
      .then((data) => {
        if (cancelled) return;
        const values = [...(data.models || []), ...(data.custom_models || [])];
        setModelSuggestions(
          Array.from(
            new Set(
              values.map((model) =>
                model.startsWith(`${modelProvider}/`)
                  ? model
                  : `${modelProvider}/${model}`,
              ),
            ),
          ),
        );
      })
      .catch(() => {
        if (!cancelled) setModelSuggestions([]);
      });
    return () => {
      cancelled = true;
    };
  }, [modelProvider]);

  useEffect(() => {
    // Decision settings are global, like extraction; load them once even when
    // no project is selected.
    api<DecisionSettings>("/api/memory/decision")
      .then((data) => {
        setDecision(data);
        setDecisionModel(data.model || "");
        setDecisionStages(data.stages || []);
      })
      .catch((err) => setError(String((err as Error).message || err)));
  }, []);

  useEffect(() => {
    if (!projectId) {
      // Extraction is global, so its control must work even when the catalog
      // has no projects and only Global facts are readable.
      setStats(null);
      api<ExtractionSettings>("/api/memory/settings")
        .then((nextSettings) => {
          setSettings(nextSettings);
          setSettingsModel(nextSettings.model || "");
          if (nextSettings.provider) setModelProvider(nextSettings.provider);
        })
        .catch((err) => setError(String(err.message || err)));
      return;
    }
    setLoading(true);
    setSelected(null);
    setFacts([]);
    setNextCursor(null);
    Promise.all([
      api<ProjectDetail>(`/api/projects/${projectId}`),
      api<Stats>(`/api/memory/stats?${projectQuery}`),
      api<Health>(`/api/memory/health?${projectQuery}`),
      api<ExtractionSettings>("/api/memory/settings"),
      api<{ jobs: Job[] }>(`/api/memory/jobs?${projectQuery}&status=failed&limit=10`),
    ])
      .then(([project, nextStats, nextHealth, nextSettings, jobData]) => {
        setDetail(project);
        setStats(nextStats);
        setHealth(nextHealth);
        setSettings(nextSettings);
        setSettingsModel(nextSettings.model || "");
        if (nextSettings.provider) setModelProvider(nextSettings.provider);
        setJobs(jobData.jobs || []);
      })
      .catch((err) => setError(String(err.message || err)))
      .finally(() => setLoading(false));
    // Project changes deliberately reload the header data.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const loadFacts = useCallback(
    async (append = false, cursor?: string | null) => {
      // Global facts do not need a project; project-scoped facts do.
      if (!projectId && scope !== "global") return;
      factsAbort.current?.abort();
      const controller = new AbortController();
      factsAbort.current = controller;
      setFactsLoading(true);
      if (!append) setNextCursor(null);
      try {
        const params = new URLSearchParams();
        if (scope === "project") params.set("project", projectId);
        params.set("scope", scope);
        if (status) params.set("status", status);
        if (type) params.set("type", type);
        if (query) params.set("q", query);
        if (scope === "project") params.set("worktree", worktree);
        if (append && cursor) params.set("cursor", cursor);
        const data = await api<{ facts: Fact[]; next_cursor: string | null }>(
          `/api/memory/facts?${params.toString()}`,
          { signal: controller.signal },
        );
        setFacts((current) => (append ? [...current, ...data.facts] : data.facts));
        setNextCursor(data.next_cursor);
        setError("");
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        // Leave the previous rows visible; the banner offers Retry.
        setError(String((err as Error).message || err));
      } finally {
        if (factsAbort.current === controller) setFactsLoading(false);
      }
    },
    [projectId, scope, status, type, query, worktree],
  );

  useEffect(() => {
    if (!detail && scope !== "global") return;
    loadFacts(false);
    return () => factsAbort.current?.abort();
  }, [detail, loadFacts, scope]);

  const refresh = async () => {
    setBusy(true);
    setError("");
    try {
      await loadProjects();
      if (projectId) {
        const [project, nextStats, nextHealth, nextSettings, jobData] = await Promise.all([
          api<ProjectDetail>(`/api/projects/${projectId}`),
          api<Stats>(`/api/memory/stats?${projectQuery}`),
          api<Health>(`/api/memory/health?${projectQuery}`),
          api<ExtractionSettings>("/api/memory/settings"),
          api<{ jobs: Job[] }>(`/api/memory/jobs?${projectQuery}&status=failed&limit=10`),
        ]);
        setDetail(project);
        setStats(nextStats);
        setHealth(nextHealth);
        setSettings(nextSettings);
        setJobs(jobData.jobs || []);
        await loadFacts(false);
      } else if (scope === "global") {
        await loadFacts(false);
      }
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const openFactByUid = async (uid: string) => {
    setError("");
    try {
      const data = await api<FactDetail>(
        `/api/memory/facts/${encodeURIComponent(uid)}?${projectQuery}`,
      );
      setSelected(data);
    } catch (err) {
      setError(String((err as Error).message || err));
    }
  };

  const openFact = (fact: Fact) => openFactByUid(fact.uid);

  const confirmFact = async (fact: Fact) => {
    setBusy(true);
    setError("");
    try {
      await api(`/api/memory/facts/${encodeURIComponent(fact.uid)}/confirm?${projectQuery}`, {
        method: "POST",
        body: JSON.stringify({ expected_updated_at: fact.updated_at }),
      });
      await refresh();
      setSelected(null);
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const archiveFact = async (fact: Fact) => {
    if (!window.confirm("Archive this fact? It remains reachable in the Archived filter.")) {
      return;
    }
    setBusy(true);
    setError("");
    try {
      await api(`/api/memory/facts/${encodeURIComponent(fact.uid)}/forget?${projectQuery}`, {
        method: "POST",
        body: JSON.stringify({ expected_updated_at: fact.updated_at }),
      });
      await refresh();
      setSelected(null);
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const beginSupersede = (fact: Fact) => {
    setReplaceTarget(fact);
    setReplaceContent(fact.content);
    setReplaceReason("");
  };

  const submitSupersede = async () => {
    if (!replaceTarget || !replaceContent.trim()) return;
    setBusy(true);
    setError("");
    try {
      await api(
        `/api/memory/facts/${encodeURIComponent(replaceTarget.uid)}/supersede?${projectQuery}`,
        {
          method: "POST",
          body: JSON.stringify({
            content: replaceContent.trim(),
            reason: replaceReason.trim(),
            expected_updated_at: replaceTarget.updated_at,
          }),
        },
      );
      setReplaceTarget(null);
      await refresh();
      setSelected(null);
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const submitHardDelete = async () => {
    if (!deleteTarget || deleteTyped !== "DELETE") return;
    setBusy(true);
    setError("");
    try {
      await api(`/api/memory/facts/${encodeURIComponent(deleteTarget.uid)}?${projectQuery}`, {
        method: "DELETE",
      });
      setDeleteTarget(null);
      setDeleteTyped("");
      await refresh();
      setSelected(null);
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const syncRepo = async () => {
    setBusy(true);
    setError("");
    try {
      await api(`/api/memory/repo/sync?${projectQuery}`, { method: "POST" });
      await refresh();
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const retryJob = async (id: number) => {
    setBusy(true);
    try {
      await api(`/api/memory/jobs/${id}/retry?${projectQuery}`, { method: "POST" });
      await refresh();
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const saveExtraction = async (mode: "off" | "local" | "hosted") => {
    const model = mode === "hosted" ? settingsModel.trim() : undefined;
    if (mode === "hosted" && !model) {
      setError("Enter a hosted model first.");
      return;
    }
    const hostedUnchanged =
      settings?.mode === "hosted" && (settings.model || "") === model;
    if (mode === "hosted" && !hostedUnchanged) {
      const confirmed = window.confirm(
        `Send a capped, redacted session digest to ${model}? ` +
          "Tool output is dropped, secrets are redacted, and the digest is " +
          "capped at about 8,000 tokens before the call.",
      );
      if (!confirmed) return;
    }
    setBusy(true);
    setError("");
    try {
      const data = await api<ExtractionSettings>("/api/memory/settings", {
        method: "PUT",
        body: JSON.stringify({ mode, model, confirm_hosted: mode === "hosted" }),
      });
      setSettings(data);
      setSettingsModel(data.model || "");
      if (projectId) {
        setHealth(await api<Health>(`/api/memory/health?${projectQuery}`));
      }
    } catch (err) {
      setError(String((err as Error).message || err));
    } finally {
      setBusy(false);
    }
  };

  const saveDecision = async (
    model = decisionModel,
    stages = decisionStages,
    apiKey?: string,
  ) => {
    const next = model.trim();
    const changing = next !== (decision?.model || "");
    if (next && changing) {
      const confirmed = window.confirm(
        `Send candidate, neighbour, memory, and recent query text to ${next}? ` +
          "Secrets are redacted first. The light model still produces candidates, " +
          "but it never decides while a decision model is set.",
      );
      if (!confirmed) return;
    }
    setDecisionBusy(true);
    setDecisionMessage("");
    try {
      const data = await api<DecisionSettings>("/api/memory/decision", {
        method: "PUT",
        body: JSON.stringify({
          model: next,
          stages,
          confirm_model: Boolean(next && changing),
          api_key: apiKey || undefined,
        }),
      });
      setDecision(data);
      setDecisionModel(data.model || "");
      setDecisionStages(data.stages || []);
      setDecisionKey("");
      setDecisionMessage(
        apiKey
          ? `Key saved for ${data.provider || "the provider"}.`
          : "Decision settings saved.",
      );
    } catch (err) {
      setDecisionMessage(String((err as Error).message || err));
    } finally {
      setDecisionBusy(false);
    }
  };

  const toggleDecisionStage = (stage: string) => {
    if (
      stage === "rerank" &&
      !decision?.rerank_allowed &&
      !decisionStages.includes("rerank")
    ) {
      setDecisionMessage("Rerank needs the decision and rerank eval before it can be enabled.");
      return;
    }
    setDecisionStages((current) =>
      current.includes(stage)
        ? current.filter((item) => item !== stage)
        : [...current, stage],
    );
  };

  const testDecision = async () => {
    setDecisionBusy(true);
    setDecisionMessage("");
    try {
      const data = await api<DecisionSettings & {
        probability: number;
        latency_ms: number;
        cost_usd: number;
      }>("/api/memory/decision/test", { method: "POST" });
      setDecision((current) => ({ ...(current || data), ...data }));
      setDecisionMessage(
        `Test ok: P(durable)=${data.probability.toFixed(2)}, ` +
          `${data.latency_ms.toFixed(0)} ms, $${data.cost_usd.toFixed(6)}`,
      );
    } catch (err) {
      setDecisionMessage(String((err as Error).message || err));
    } finally {
      setDecisionBusy(false);
    }
  };

  const counts = useMemo(() => {
    if (!stats) {
      return { active: 0, needs_review: 0, pending: 0, archived: 0 };
    }
    const selectedCounts = scope === "global" ? stats.global : stats.project;
    return {
      active: selectedCounts.by_status?.active || 0,
      needs_review: selectedCounts.by_status?.needs_review || 0,
      pending: selectedCounts.by_status?.pending || 0,
      archived: selectedCounts.by_status?.archived || 0,
    };
  }, [stats, scope]);

  const selectedProject = projects.find((project) => project.id === projectId);
  const resolvedWorktreeId = worktree === "this" ? detail?.this_worktree_id : worktree;
  const activeWorktree = detail?.worktrees.find((item) => item.id === resolvedWorktreeId);
  const filtersActive = Boolean(query) || status !== "active" || Boolean(type);

  const recentProjects = useMemo(() => {
    const needle = pickerQuery.trim().toLowerCase();
    return [...projects]
      .sort((left, right) => String(right.last_used).localeCompare(String(left.last_used)))
      .filter((project) => !project.missing)
      .filter(
        (project) =>
          !needle ||
          project.name.toLowerCase().includes(needle) ||
          project.root.toLowerCase().includes(needle),
      )
      .slice(0, 5);
  }, [projects, pickerQuery]);

  const visibleProjects = useMemo(() => {
    const needle = pickerQuery.trim().toLowerCase();
    return projects.filter(
      (project) =>
        !needle ||
        project.name.toLowerCase().includes(needle) ||
        project.root.toLowerCase().includes(needle),
    );
  }, [projects, pickerQuery]);

  return (
    <div className="flex h-full flex-col">
      <div className="app-header">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <Brain className="h-5 w-5 text-brand-2" />
            <h1 className="text-xl font-semibold">Memory</h1>
          </div>

          <Dialog open={pickerOpen} onOpenChange={setPickerOpen}>
            <DialogTrigger asChild>
              <Button
                variant="outline"
                className="h-9 min-w-56 justify-between border-zinc-700 bg-zinc-900 text-sm font-normal"
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span className={cn("h-2 w-2 shrink-0 rounded-full", repoDot(selectedProject?.repo_state || "none"))} />
                  <span className="truncate">{selectedProject?.name || "Select project"}</span>
                  {selectedProject?.missing && (
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                  )}
                </span>
                <ChevronsUpDown className="h-4 w-4 shrink-0 text-zinc-500" />
              </Button>
            </DialogTrigger>
            <DialogContent className="sm:max-w-lg">
              <DialogHeader>
                <DialogTitle>Switch project</DialogTitle>
                <DialogDescription className="text-zinc-500">
                  Projects come from real UnboundCode sessions. Missing folders stay listed
                  so their indexed facts remain readable.
                </DialogDescription>
              </DialogHeader>
              <div className="relative">
                <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                <Input
                  autoFocus
                  value={pickerQuery}
                  onChange={(event) => setPickerQuery(event.target.value)}
                  placeholder="Filter projects..."
                  aria-label="Filter projects"
                  className="pl-9"
                />
              </div>
              <ScrollArea className="max-h-80 pr-2">
                {recentProjects.length > 0 && (
                  <p className="mb-1 mt-1 text-[11px] uppercase tracking-wide text-zinc-500">
                    Recent
                  </p>
                )}
                {recentProjects.map((project) => (
                  <ProjectOption
                    key={`recent-${project.id}`}
                    project={project}
                    selected={project.id === projectId}
                    onSelect={selectProject}
                  />
                ))}
                <p className="mb-1 mt-3 text-[11px] uppercase tracking-wide text-zinc-500">
                  All projects
                </p>
                {visibleProjects.length === 0 && (
                  <p className="px-3 py-6 text-center text-xs text-zinc-500">
                    No project matches that filter.
                  </p>
                )}
                {visibleProjects.map((project) => (
                  <ProjectOption
                    key={project.id}
                    project={project}
                    selected={project.id === projectId}
                    onSelect={selectProject}
                  />
                ))}
              </ScrollArea>
            </DialogContent>
          </Dialog>

          <div className="ml-auto flex flex-wrap items-center gap-2">
            <Select
              value={settings?.mode || "local"}
              onValueChange={(value) =>
                saveExtraction(value as "off" | "local" | "hosted")
              }
              disabled={busy || !settings}
            >
              <SelectTrigger
                className="h-9 w-[190px] text-xs"
                aria-label="Memory extraction mode"
                title={
                  !settings?.any_provider_ready
                    ? settings?.unavailable_reason || "No provider credentials are configured"
                    : "Applies to every project on this machine"
                }
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="off">Extraction: Off</SelectItem>
                <SelectItem value="local">Extraction: Local</SelectItem>
                <SelectItem value="hosted" disabled={!settings?.any_provider_ready}>
                  {settings?.mode === "hosted" && settings.model
                    ? `Extraction: Hosted · ${settings.model}`
                    : "Extraction: Hosted"}
                </SelectItem>
              </SelectContent>
            </Select>
            {settings && settings.any_provider_ready && (
              <>
                <Select
                  value={modelProvider}
                  onValueChange={setModelProvider}
                >
                  <SelectTrigger
                    className="h-9 max-w-32 text-xs"
                    aria-label="Hosted model provider"
                    title="Providers with saved credentials"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {Array.from(
                      new Set(
                        [
                          ...Object.keys(providerLabels),
                          modelProvider,
                          settings.provider || "",
                        ].filter(Boolean),
                      ),
                    ).map((name) => (
                      <SelectItem key={name} value={name}>
                        {providerLabels[name] || name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Input
                  value={settingsModel}
                  onChange={(event) => setSettingsModel(event.target.value)}
                  onBlur={() => {
                    if (
                      settings.mode === "hosted" &&
                      settingsModel.trim() !== (settings.model || "")
                    ) {
                      saveExtraction("hosted");
                    }
                  }}
                  list="memory-model-options"
                  placeholder={`${modelProvider || "provider"}/model`}
                  title={settingsModel || "Hosted model"}
                  aria-label="Hosted model"
                  className="h-9 w-56 text-xs"
                />
                <datalist id="memory-model-options">
                  {modelSuggestions.map((model) => (
                    <option key={model} value={model} />
                  ))}
                </datalist>
              </>
            )}
            <span
              className={cn(
                "h-2.5 w-2.5 rounded-full",
                health?.ok ? "bg-emerald-500" : "bg-amber-500",
              )}
              title={health?.ok ? "Index healthy" : "Index needs attention"}
            />
          </div>
        </div>
        {settings && !settings.any_provider_ready && (
          <p className="mt-2 text-[11px] text-amber-400/80">
            {settings.unavailable_reason || "No provider credentials are configured"}{" "}
            {onNavigate && (
              <button
                type="button"
                onClick={() => onNavigate("settings")}
                className="underline underline-offset-2 hover:text-amber-300"
              >
                Open Settings → Providers
              </button>
            )}
          </p>
        )}
        {settings?.mode === "hosted" && (
          <div className="mt-2 space-y-0.5 text-[11px] text-zinc-500">
            <p>
              <History className="mr-1 inline h-3 w-3" />
              Hosted extraction is global · {settings.provider || "provider"} ·{" "}
              {settings.model || "model"} · last hosted job{" "}
              {settings.last_hosted_job_at ? shortDate(settings.last_hosted_job_at) : "never"}
            </p>
            <p>
              What is sent: user messages, final assistant messages, commit messages,
              and diff stat. Tool output is dropped, secrets are redacted, and the
              digest is capped at about 8,000 tokens.
            </p>
          </div>
        )}
      </div>

      <ScrollArea className="flex-1 overflow-auto">
        <div className="px-6 py-5">
          {error && (
            <div className="mb-4 flex items-start gap-2 rounded-lg border border-red-900/50 bg-red-950/30 px-4 py-3 text-sm text-red-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="flex-1">{error}</span>
              <Button size="sm" variant="outline" onClick={refresh} disabled={busy}>
                Retry
              </Button>
              <button onClick={() => setError("")} aria-label="Dismiss error">
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {decision && (
            <Card className="mb-4 border-zinc-800 bg-zinc-950/60 py-4">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Decision model</CardTitle>
                <CardDescription className="text-xs">
                  {decision.configured
                    ? `${decision.model} · ${decision.available ? "key set" : "key missing"} · stages ${decision.stages.join(", ") || "none"}`
                    : "Off · deterministic gate and fused recall order"}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <Input
                    value={decisionModel}
                    onChange={(event) => setDecisionModel(event.target.value)}
                    list="decision-model-options"
                    placeholder="openrouter:typesafe/jev-1.14"
                    aria-label="Decision model"
                    className="h-8 w-72 border-zinc-700 bg-zinc-900 text-xs"
                  />
                  <datalist id="decision-model-options">
                    {DECISION_MODELS.map((model) => (
                      <option key={model} value={model} />
                    ))}
                  </datalist>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => setDecisionModel("")}
                    disabled={decisionBusy}
                  >
                    Off
                  </Button>
                </div>
                <div className="flex flex-wrap items-center gap-4 text-zinc-300">
                  {["candidate", "triage"].map((stage) => (
                    <label key={stage} className="flex items-center gap-1.5">
                      <input
                        type="checkbox"
                        checked={decisionStages.includes(stage)}
                        onChange={() => toggleDecisionStage(stage)}
                        className="accent-cyan-500"
                      />
                      {stage}
                    </label>
                  ))}
                  <label
                    className="flex items-center gap-1.5 text-zinc-500"
                    title="Rerank cannot be enabled before the decision and rerank eval passes"
                  >
                    <input
                      type="checkbox"
                      checked={decisionStages.includes("rerank")}
                      disabled={
                        !decision.rerank_allowed &&
                        !decisionStages.includes("rerank")
                      }
                      onChange={() => toggleDecisionStage("rerank")}
                    />
                    rerank (needs eval)
                  </label>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Input
                    type="password"
                    value={decisionKey}
                    onChange={(event) => setDecisionKey(event.target.value)}
                    placeholder="API key (optional)"
                    aria-label="Decision model API key"
                    className="h-8 w-56 border-zinc-700 bg-zinc-900 text-xs"
                  />
                  <Button
                    size="sm"
                    onClick={() => saveDecision()}
                    disabled={decisionBusy}
                  >
                    Save
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => saveDecision(decisionModel, decisionStages, decisionKey)}
                    disabled={decisionBusy || !decisionKey.trim() || !decisionModel.trim()}
                  >
                    Save key
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={testDecision}
                    disabled={decisionBusy || !decision.available}
                  >
                    Test
                  </Button>
                  {decisionMessage && (
                    <span className="text-zinc-400">{decisionMessage}</span>
                  )}
                </div>
                <p className="text-zinc-500">
                  Sends candidate, neighbour, memory, and recent query text to{" "}
                  {decision.destination || "the configured provider"}; secrets are
                  redacted before the call. Bands: review{" "}
                  {decision.thresholds.review.toFixed(2)}, act{" "}
                  {decision.thresholds.act.toFixed(2)}. Cost today ${" "}
                  {decision.cost_today_usd.toFixed(6)}.
                </p>
                {decision.bypassed.length > 0 && (
                  <p className="text-zinc-500">
                    Bypasses: the light model for decisions ({" "}
                    {decision.bypassed.join(", ")} still produces candidates).
                  </p>
                )}
                {decision.fallbacks && (
                  <p className="text-zinc-500">
                    Fallbacks: {decision.fallbacks.candidate};{" "}
                    {decision.fallbacks.triage}; {decision.fallbacks.rerank}.
                  </p>
                )}
              </CardContent>
            </Card>
          )}

          {detail?.missing && (
            <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-900/50 bg-amber-950/20 px-4 py-3 text-sm text-amber-100">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                This project folder no longer exists. Facts stay readable from the index,
                but sources cannot be re-read until the checkout returns.
              </span>
            </div>
          )}

          {health && health.repo_state === "stale" && (
            <div className="mb-4 flex flex-wrap items-center gap-3 rounded-lg border border-amber-900/50 bg-amber-950/20 px-4 py-3 text-sm text-amber-100">
              <AlertTriangle className="h-4 w-4" />
              <span className="flex-1">
                Sources changed since the last sync. Facts marked{" "}
                <Badge variant="destructive">Needs review</Badge> keep their last content
                until you confirm or supersede them.
              </span>
              <Button size="sm" variant="outline" onClick={syncRepo} disabled={busy}>
                <RefreshCw className="mr-1 h-3 w-3" /> Sync now
              </Button>
            </div>
          )}

          {health && health.repo_state === "none" && (
            <div className="mb-4 flex flex-wrap items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/50 px-4 py-3 text-sm text-zinc-400">
              <Database className="h-4 w-4 text-zinc-500" />
              <span>
                This project has no repo memory yet. Run{" "}
                <code className="text-zinc-200">unboundcode memory init --repo</code> to
                share facts with the repository.
              </span>
            </div>
          )}

          {health && (health.failed_jobs > 0 || health.last_fallback) && (
            <div className="mb-4 rounded-lg border border-amber-900/50 bg-amber-950/20 px-4 py-3 text-sm text-amber-100">
              <div className="flex flex-wrap items-center gap-2">
                <AlertTriangle className="h-4 w-4" />
                {health.failed_jobs > 0 && (
                  <span>
                    {health.failed_jobs} failed extraction job(s).{" "}
                    {health.last_job_error && (
                      <span className="text-amber-200/80">{health.last_job_error}</span>
                    )}
                  </span>
                )}
                {health.last_fallback && (
                  <span className="text-amber-200/80">
                    Last extraction fallback: {health.last_fallback}
                  </span>
                )}
              </div>
              {jobs.length > 0 && (
                <div className="mt-2 space-y-1 border-t border-amber-900/40 pt-2">
                  {jobs.map((job) => (
                    <div key={job.id} className="flex items-center gap-2 text-xs">
                      <span className="font-mono text-amber-200/70">#{job.id}</span>
                      <span className="flex-1 truncate">
                        {job.last_error || job.kind}
                        {job.estimated_tokens ? ` · ~${job.estimated_tokens} tokens` : ""}
                      </span>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => retryJob(job.id)}
                        disabled={busy}
                      >
                        <RotateCcw className="mr-1 h-3 w-3" /> Retry
                      </Button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {!projectId && scope === "project" && (
            <div className="mb-4 rounded-xl border border-zinc-800 bg-zinc-900/40 px-6 py-10 text-center">
              <Brain className="mx-auto mb-3 h-8 w-8 text-zinc-600" />
              <h3 className="text-sm font-medium text-zinc-300">
                {projects.length === 0 ? "No projects yet" : "Select a project"}
              </h3>
              <p className="mt-1 text-xs text-zinc-500">
                {projects.length === 0
                  ? "UnboundCode has not been used in a project yet. Start a session with unboundcode in a repository, then return here."
                  : "Choose a project from the picker. Missing folders are still listed so their indexed facts remain readable."}
              </p>
            </div>
          )}

          {stats && (
          <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-4">
            {[
              {
                label: scope === "global" ? "Global facts" : "Active",
                value: counts.active,
                color: "text-blue-300",
              },
              { label: "Needs review", value: counts.needs_review, color: "text-amber-300" },
              { label: "Pending", value: counts.pending, color: "text-purple-300" },
              { label: "Archived", value: counts.archived, color: "text-zinc-400" },
            ].map((item, index) => (
              <motion.div
                key={item.label}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: index * 0.04 }}
              >
                <Card className="border-zinc-800 bg-zinc-900/50">
                  <CardContent className="p-3 text-center">
                    <p className={`text-2xl font-bold ${item.color}`}>{item.value}</p>
                    <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                      {item.label}
                    </p>
                  </CardContent>
                </Card>
              </motion.div>
            ))}
          </div>
          )}

          <div className="mb-4 flex flex-wrap items-center gap-2">
            <div className="flex rounded-md border border-border p-0.5" role="group" aria-label="Fact scope">
              {(["project", "global"] as const).map((value) => (
                <button
                  key={value}
                  type="button"
                  aria-pressed={scope === value}
                  onClick={() => {
                    setSelected(null);
                    setScope(value);
                  }}
                  className={cn(
                    "rounded px-3 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60",
                    scope === value
                      ? "bg-zinc-700 text-white"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {value === "project" ? "This project" : "Global"}
                </button>
              ))}
            </div>
            <div className="relative min-w-64 flex-1">
              <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
              <Input
                ref={searchRef}
                value={searchInput}
                onChange={(event) => setSearchInput(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && setQuery(searchInput)}
                placeholder="Search subject or content...  ( / to focus )"
                className="border-zinc-700 bg-zinc-900 pl-9 pr-8"
              />
              {searchInput && (
                <button
                  type="button"
                  aria-label="Clear search"
                  onClick={() => {
                    setSearchInput("");
                    setQuery("");
                    searchRef.current?.focus();
                  }}
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-200"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>
            <Button variant="secondary" onClick={() => setQuery(searchInput)} disabled={busy}>
              Search
            </Button>
            <select
              value={status}
              onChange={(event) => setStatus(event.target.value)}
              className="h-9 rounded-md border border-zinc-700 bg-zinc-900 px-2 text-xs"
            >
              {STATUSES.map((value) => (
                <option key={value} value={value}>
                  {value.replace("_", " ")}
                </option>
              ))}
            </select>
            <select
              value={type}
              onChange={(event) => setType(event.target.value)}
              className="h-9 rounded-md border border-zinc-700 bg-zinc-900 px-2 text-xs"
            >
              <option value="">All types</option>
              {TYPES.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
            {scope === "project" && detail && (
              <select
                value={worktree}
                onChange={(event) => setWorktree(event.target.value)}
                className="h-9 max-w-56 rounded-md border border-zinc-700 bg-zinc-900 px-2 text-xs"
              >
                <option value="this">This checkout</option>
                <option value="all">All worktrees</option>
                {detail.worktrees.map((item) => (
                  <option key={item.id} value={item.id} title={item.path}>
                    {item.branch ? `${item.branch} · ${item.path}` : item.path}{" "}
                    {item.is_main ? "(main)" : ""}
                    {item.exists ? "" : " (missing)"}
                  </option>
                ))}
                {worktree !== "this" &&
                  worktree !== "all" &&
                  !detail.worktrees.some((item) => item.id === worktree) && (
                    <option value={worktree}>Unknown worktree</option>
                  )}
              </select>
            )}
            {detail && detail.repo_state !== "none" && (
              <Button variant="ghost" size="sm" onClick={syncRepo} disabled={busy}>
                <Database className="mr-1 h-3.5 w-3.5" /> Sync
              </Button>
            )}
            <Button variant="ghost" size="icon" onClick={refresh} disabled={busy} title="Refresh">
              <RefreshCw className={`h-4 w-4 ${busy ? "animate-spin" : ""}`} />
            </Button>
          </div>

          {scope === "project" && activeWorktree && (
            <p className="mb-3 text-[11px] text-zinc-500">
              <GitBranch className="mr-1 inline h-3 w-3" />
              {activeWorktree.path}
              {activeWorktree.branch ? ` · ${activeWorktree.branch}` : ""}
              {worktree === "this" ? " · this checkout" : ""}
            </p>
          )}
          {scope === "project" && worktree === "all" && (
            <p className="mb-3 text-[11px] text-zinc-500">
              <GitBranch className="mr-1 inline h-3 w-3" />
              All worktrees · branch-only facts are visible here
            </p>
          )}

          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
            <div className="space-y-2">
              {loading && facts.length === 0 ? (
                <div className="flex items-center justify-center py-20">
                  <RefreshCw className="h-6 w-6 animate-spin text-zinc-500" />
                </div>
              ) : facts.length === 0 ? (
                <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 px-6 py-16 text-center">
                  <Brain className="mx-auto mb-3 h-8 w-8 text-zinc-600" />
                  <h3 className="text-sm font-medium text-zinc-300">
                    {filtersActive
                      ? "No facts match these filters"
                      : scope === "global"
                        ? "No global facts yet"
                        : detail?.repo_state === "none"
                          ? "This project has no memory yet"
                          : "No facts in this checkout"}
                  </h3>
                  <p className="mx-auto mt-1 max-w-sm text-xs text-zinc-500">
                    {filtersActive
                      ? "Clear the filters or switch scope."
                      : scope === "global"
                        ? "Global preferences and user facts appear here, separate from every project."
                        : detail?.repo_state === "none"
                          ? "Run unboundcode memory init --repo, then sync the repository to share facts."
                          : "Facts recorded in another worktree are hidden by this checkout filter. Show all worktrees to see them."}
                  </p>
                  {filtersActive ? (
                    <Button
                      variant="secondary"
                      size="sm"
                      className="mt-4"
                      onClick={() => {
                        setQuery("");
                        setSearchInput("");
                        setStatus("active");
                        setType("");
                      }}
                    >
                      Clear filters
                    </Button>
                  ) : scope === "project" && worktree === "this" ? (
                    <Button
                      variant="secondary"
                      size="sm"
                      className="mt-4"
                      onClick={() => setWorktree("all")}
                    >
                      Show all worktrees
                    </Button>
                  ) : null}
                </div>
              ) : (
                facts.map((fact) => (
                  <button
                    key={fact.uid}
                    onClick={() => openFact(fact)}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-900/40 p-4 text-left transition-colors hover:border-zinc-700 hover:bg-zinc-900/70"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant="outline">{fact.type}</Badge>
                      {fact.scope === "file" && (
                        <Badge variant="secondary">
                          <FileText className="mr-1 h-3 w-3" /> File
                        </Badge>
                      )}
                      {fact.needs_review && (
                        <Badge
                          variant="destructive"
                          title={fact.review_reason || "A source changed since this fact was confirmed"}
                        >
                          Needs review
                        </Badge>
                      )}
                      {fact.status === "pending" && <Badge variant="secondary">Pending</Badge>}
                      {fact.status === "archived" && <Badge variant="outline">Archived</Badge>}
                      {fact.status === "superseded" && (
                        <Badge variant="outline">Superseded</Badge>
                      )}
                      {fact.created_by === "migration" && (
                        <Badge variant="outline">Migrated</Badge>
                      )}
                      <span className="text-sm font-medium text-zinc-200">
                        {fact.subject}
                        {fact.predicate ? ` · ${fact.predicate}` : ""}
                      </span>
                      <ChevronRight className="ml-auto h-4 w-4 text-zinc-600" />
                    </div>
                    <p className="mt-2 line-clamp-2 text-sm text-zinc-400">{fact.content}</p>
                    <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-zinc-500">
                      <span
                        className="flex items-center gap-1"
                        title={
                          fact.needs_review
                            ? fact.review_reason ||
                              "A source changed since this fact was confirmed"
                            : undefined
                        }
                      >
                        <Database className="h-3 w-3" /> {fact.source_count} source
                        {fact.source_count === 1 ? "" : "s"}
                        {fact.needs_review && (
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                        )}
                      </span>
                      {fact.file_path && <span className="font-mono">{fact.file_path}</span>}
                      {worktree === "all" ? (
                        <span
                          className={
                            fact.source_count === 0 || fact.presence?.this
                              ? "text-zinc-400"
                              : "text-amber-400/80"
                          }
                        >
                          {fact.source_count === 0
                            ? "no checkout recorded"
                            : fact.presence?.this
                              ? "this checkout"
                              : fact.presence?.other
                                ? "other worktree"
                                : "not checked out"}
                        </span>
                      ) : (
                        fact.presence?.other && <span>other worktree</span>
                      )}
                      <span>{shortDate(fact.updated_at)}</span>
                      {fact.created_by === "extractor" && <span>extracted</span>}
                    </div>
                  </button>
                ))
              )}

              {nextCursor && (
                <div className="flex justify-center py-3">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => loadFacts(true, nextCursor)}
                    disabled={factsLoading}
                  >
                    {factsLoading ? (
                      <RefreshCw className="mr-1 h-3 w-3 animate-spin" />
                    ) : null}
                    Load more
                  </Button>
                </div>
              )}
              {factsLoading && facts.length > 0 && (
                <p className="pb-2 text-center text-[11px] text-zinc-500">Refreshing…</p>
              )}
            </div>

            <div className="lg:sticky lg:top-4 lg:self-start">
              {selected ? (
                <Card className="border-zinc-800 bg-zinc-900/60">
                  <CardHeader className="pb-2">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <CardTitle className="text-base">{selected.subject}</CardTitle>
                        <CardDescription className="mt-1">
                          {selected.type} · {selected.scope} · {selected.status}
                        </CardDescription>
                      </div>
                      <Button variant="ghost" size="icon-sm" onClick={() => setSelected(null)}>
                        <X className="h-4 w-4" />
                      </Button>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-4 text-sm">
                    <p className="whitespace-pre-wrap text-zinc-200">{selected.content}</p>
                    {selected.superseded_by_uid && (
                      <button
                        className="flex items-center gap-1 text-xs text-blue-300 hover:text-blue-200"
                        onClick={() => openFactByUid(selected.superseded_by_uid!)}
                      >
                        Superseded by {selected.superseded_by_uid.slice(0, 8)}
                        <ChevronRight className="h-3 w-3" />
                      </button>
                    )}
                    {selected.created_by === "migration" && (
                      <p className="text-xs text-zinc-500">
                        Migrated from an older memory store.
                      </p>
                    )}
                    {selected.review_reason && (
                      <div className="rounded-md border border-amber-900/50 bg-amber-950/20 px-3 py-2 text-xs text-amber-200">
                        {selected.review_reason}
                      </div>
                    )}
                    {selected.rationale && (
                      <div>
                        <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                          Rationale
                        </p>
                        <p className="mt-1 text-zinc-400">{selected.rationale}</p>
                      </div>
                    )}
                    {selected.file_path && (
                      <div>
                        <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                          File
                        </p>
                        <p className="mt-1 font-mono text-xs text-zinc-400">
                          {selected.file_path}
                        </p>
                      </div>
                    )}
                    <div className="grid grid-cols-2 gap-2 text-xs text-zinc-400">
                      <span>Confidence: {Math.round(selected.confidence * 100)}%</span>
                      <span>Importance: {selected.importance}/5</span>
                      <span>Updated: {shortDate(selected.updated_at)}</span>
                      <span>Origin: {selected.origin}</span>
                      <span>Created by: {selected.created_by}</span>
                      {selected.valid_to && <span>Valid to: {shortDate(selected.valid_to)}</span>}
                    </div>
                    {selected.tags.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {selected.tags.slice(0, 10).map((tag) => (
                          <Badge key={tag} variant="outline">
                            {tag}
                          </Badge>
                        ))}
                      </div>
                    )}
                    {selected.scope !== "global" && (
                      <div>
                        <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                          Worktree presence
                        </p>
                        <ul className="mt-1 space-y-1 text-xs text-zinc-400">
                          {(selected.presence_worktrees || []).map((item, index) => (
                            <li
                              key={`${item.id || "worktree"}-${index}`}
                              className="flex items-center gap-2"
                            >
                              <span
                                className={cn(
                                  "h-1.5 w-1.5 rounded-full",
                                  item.present ? "bg-emerald-500" : "bg-zinc-600",
                                )}
                              />
                              <span className="text-zinc-300">
                                {item.branch || (item.is_main ? "main" : "worktree")}
                              </span>
                              {item.is_main && <span className="text-zinc-500">main</span>}
                              <span className="ml-auto text-zinc-500">
                                {item.present ? "present" : "not present"}
                              </span>
                            </li>
                          ))}
                          {(selected.presence_worktrees || []).length === 0 && (
                            <li className="text-zinc-500">No worktrees registered.</li>
                          )}
                        </ul>
                      </div>
                    )}
                    <div>
                      <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                        Sources
                      </p>
                      {selected.sources.length === 0 ? (
                        <p className="mt-1 text-xs text-zinc-500">No source files recorded.</p>
                      ) : (
                        <ul className="mt-1 space-y-1 text-xs text-zinc-400">
                          {selected.sources.map((source, index) => (
                            <li key={index} className="font-mono">
                              <span className="text-zinc-300">{source.path}</span>
                              {source.line_start
                                ? `:${source.line_start}-${source.line_end || source.line_start}`
                                : ""}
                              {source.worktree_branch ? (
                                <span className="text-zinc-500"> · {source.worktree_branch}</span>
                              ) : null}
                              {source.last_seen_hash ? (
                                <span className="block text-[10px] text-zinc-600">
                                  {source.last_seen_hash.slice(0, 12)}
                                  {source.last_seen_at
                                    ? ` · seen ${shortDate(source.last_seen_at)}`
                                    : ""}
                                </span>
                              ) : null}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                    <div>
                      <p className="text-[11px] uppercase tracking-wide text-zinc-500">Links</p>
                      {selected.links.length === 0 ? (
                        <p className="mt-1 text-xs text-zinc-500">No linked facts.</p>
                      ) : (
                        <ul className="mt-1 space-y-1 text-xs text-zinc-400">
                          {selected.links.map((link, index) => {
                            const target = link.target_uid;
                            return (
                              <li key={index}>
                                {target ? (
                                  <button
                                    className="font-mono text-blue-300 hover:text-blue-200"
                                    onClick={() => openFactByUid(target)}
                                  >
                                    {link.rel || "related_to"} → {target.slice(0, 8)}
                                  </button>
                                ) : (
                                  <span className="font-mono">
                                    {link.rel || "related_to"}
                                  </span>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                    <div>
                      <p className="text-[11px] uppercase tracking-wide text-zinc-500">
                        Recent events
                      </p>
                      <ul className="mt-1 space-y-0.5 text-xs text-zinc-500">
                        {selected.events.slice(0, 5).map((event, index) => (
                          <li key={index}>
                            {String(event.event)} · {String(event.actor)} ·{" "}
                            {shortDate(String(event.created_at || ""))}
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="flex flex-wrap gap-2 border-t border-zinc-800 pt-3">
                      <Button size="sm" onClick={() => confirmFact(selected)} disabled={busy}>
                        <Check className="mr-1 h-3 w-3" />
                        {selected.status === "pending" ? "Approve" : "Confirm"}
                      </Button>
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => beginSupersede(selected)}
                        disabled={busy}
                      >
                        Supersede
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="text-red-300"
                        onClick={() => archiveFact(selected)}
                        disabled={busy}
                      >
                        <Archive className="mr-1 h-3 w-3" />
                        {selected.status === "pending" ? "Dismiss" : "Archive"}
                      </Button>
                      {settings?.can_hard_delete && (
                        <Button
                          size="sm"
                          variant="ghost"
                          className="text-red-400"
                          onClick={() => {
                            setDeleteTarget(selected);
                            setDeleteTyped("");
                          }}
                          disabled={busy}
                        >
                          Hard delete
                        </Button>
                      )}
                    </div>
                  </CardContent>
                </Card>
              ) : (
                <div className="hidden rounded-xl border border-dashed border-zinc-800 p-6 text-center text-xs text-zinc-600 lg:block">
                  Select a fact to see its sources, links, events, and actions.
                </div>
              )}
            </div>
          </div>
        </div>
      </ScrollArea>

      <Dialog
        open={Boolean(replaceTarget)}
        onOpenChange={(open) => {
          if (!open) setReplaceTarget(null);
        }}
      >
        <DialogContent className="border-zinc-800 bg-zinc-950 text-zinc-200 sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>Supersede fact</DialogTitle>
            <DialogDescription className="text-zinc-500">
              The replacement goes through the write gate. The old fact stays linked as
              history.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-3">
            <label className="block text-xs text-zinc-400">
              New content
              <Textarea
                value={replaceContent}
                onChange={(event) => setReplaceContent(event.target.value)}
                className="mt-1 min-h-28 border-zinc-700 bg-zinc-900"
              />
            </label>
            <label className="block text-xs text-zinc-400">
              Reason
              <Input
                value={replaceReason}
                onChange={(event) => setReplaceReason(event.target.value)}
                placeholder="Why did this change?"
                className="mt-1 border-zinc-700 bg-zinc-900"
              />
            </label>
          </div>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setReplaceTarget(null)}>
              Cancel
            </Button>
            <Button
              onClick={submitSupersede}
              disabled={busy || !replaceContent.trim()}
            >
              Save replacement
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog
        open={Boolean(deleteTarget)}
        onOpenChange={(open) => {
          if (!open) {
            setDeleteTarget(null);
            setDeleteTyped("");
          }
        }}
      >
        <DialogContent className="border-red-900/60 bg-zinc-950 text-zinc-200 sm:max-w-md">
          <DialogHeader>
            <DialogTitle className="text-red-200">Hard delete fact</DialogTitle>
            <DialogDescription className="text-zinc-400">
              This permanently removes the row and its history. Archiving is the safer
              default. Type DELETE to continue.
            </DialogDescription>
          </DialogHeader>
          <Input
            value={deleteTyped}
            onChange={(event) => setDeleteTyped(event.target.value)}
            placeholder="DELETE"
            className="border-zinc-700 bg-zinc-900 font-mono"
          />
          <DialogFooter>
            <Button variant="ghost" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              onClick={submitHardDelete}
              disabled={busy || deleteTyped !== "DELETE"}
            >
              Delete permanently
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}

function ProjectOption({
  project,
  selected,
  onSelect,
}: {
  project: Project;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onSelect(project.id)}
      className={cn(
        "mb-1 flex w-full items-center gap-3 rounded-md border px-3 py-2 text-left text-sm transition-colors",
        selected
          ? "border-blue-500/40 bg-blue-600/10 text-foreground"
          : "border-transparent text-muted-foreground hover:border-border hover:bg-accent/60",
        project.missing && "opacity-70",
      )}
      title={
        project.missing
          ? "The project folder is missing; indexed facts are still readable"
          : project.root
      }
    >
      <span className={cn("h-2 w-2 shrink-0 rounded-full", repoDot(project.repo_state))} />
      <span className="min-w-0 flex-1">
        <span className="block truncate font-medium">{project.name}</span>
        <span className="block truncate text-[11px] text-zinc-500">{project.root}</span>
      </span>
      <span className="shrink-0 text-right text-[11px] text-zinc-500">
        <span className="block">{project.fact_count} facts</span>
        <span className="block">{repoLabel(project.repo_state)}</span>
      </span>
      {project.missing ? (
        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
      ) : null}
    </button>
  );
}
