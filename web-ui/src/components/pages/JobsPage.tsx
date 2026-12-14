"use client";
import { apiFetch } from "@/lib/api";

import { useState, useEffect, useCallback } from "react";
import { motion } from "framer-motion";
import { Zap, Play, XCircle, RefreshCw, Clock, CheckCircle2, AlertCircle, CircleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Skeleton } from "@/components/ui/skeleton";
import { Notice } from "@/components/Notice";
import { EmptyState } from "@/components/EmptyState";

interface Job {
  job_id: string;
  task: string;
  status: "running" | "completed" | "failed" | "cancelled";
  started_at: string | null;
  completed_at: string | null;
  error: string | null;
}

function fmtStarted(iso: string | null): string {
  if (!iso) return "Unknown";
  const d = new Date(iso);
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function fmtElapsed(started: string | null, ended: string | null): string | null {
  if (!started) return null;
  const start = new Date(started).getTime();
  const end = ended ? new Date(ended).getTime() : Date.now();
  const secs = Math.max(0, Math.floor((end - start) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ${secs % 60}s`;
  return `${Math.floor(mins / 60)}h ${mins % 60}m`;
}

export default function JobsPage() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "error" | "success"; text: string } | null>(null);
  const [newTask, setNewTask] = useState("");
  const [creating, setCreating] = useState(false);
  const [now, setNow] = useState(() => Date.now());

  const loadJobs = useCallback(async () => {
    try {
      const res = await apiFetch("/api/jobs");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setJobs(data.jobs || []);
      setLoadError(null);
    } catch {
      setLoadError("Could not load background jobs. Is the server reachable?");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadJobs();
    const interval = setInterval(loadJobs, 5000);
    const ticker = setInterval(() => setNow(Date.now()), 1000);
    return () => {
      clearInterval(interval);
      clearInterval(ticker);
    };
  }, [loadJobs]);

  const createJob = async () => {
    if (!newTask.trim() || creating) return;
    setCreating(true);
    try {
      const res = await apiFetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task: newTask }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setNewTask("");
      setNotice({ kind: "success", text: "Background job started." });
      loadJobs();
    } catch {
      setNotice({ kind: "error", text: "Failed to create job. Please try again." });
    } finally {
      setCreating(false);
    }
  };

  const cancelJob = async (jobId: string) => {
    try {
      const res = await apiFetch(`/api/jobs/${jobId}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      loadJobs();
    } catch {
      setNotice({ kind: "error", text: "Failed to cancel job. Please try again." });
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "running": return <RefreshCw className="w-4 h-4 animate-spin text-amber-500" />;
      case "completed": return <CheckCircle2 className="w-4 h-4 text-emerald-500" />;
      case "failed": return <AlertCircle className="w-4 h-4 text-red-500" />;
      default: return <Clock className="w-4 h-4 text-muted-foreground" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case "running": return "bg-amber-500";
      case "completed": return "bg-emerald-500";
      case "failed": return "bg-red-500";
      default: return "bg-zinc-500";
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="app-header">
        <h1 className="flex items-center gap-2 text-xl font-semibold tracking-tight">
          <Zap className="h-5 w-5 text-brand-2" /> Background Jobs
        </h1>
        <p className="text-sm text-muted-foreground mt-1">Monitor running tasks</p>
      </div>

      <ScrollArea className="min-h-0 flex-1">
        <div className="px-6 py-6">
          <Notice notice={notice} onClose={() => setNotice(null)} className="mb-4" />

          {/* New Job */}
          <div className="flex gap-2 mb-6">
            <Input
              placeholder="Enter a task to run in the background..."
              value={newTask}
              onChange={(e) => setNewTask(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && createJob()}
              className="flex-1"
              aria-label="New background task"
            />
            <Button
              onClick={createJob}
              disabled={!newTask.trim() || creating}
              className="bg-gradient-to-br from-brand-2 via-brand to-brand-3 hover:brightness-110"
            >
              {creating ? (
                <RefreshCw className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <Play className="w-4 h-4 mr-2" />
              )}
              Start Job
            </Button>
          </div>

          {/* Jobs List */}
          {loading ? (
            <div className="space-y-3" aria-label="Loading jobs">
              {[0, 1, 2].map((i) => (
                <Skeleton key={i} className="h-[76px] w-full" />
              ))}
            </div>
          ) : loadError ? (
            <EmptyState
              error
              icon={<CircleAlert className="h-6 w-6" />}
              title="Couldn't load jobs"
              hint={loadError}
              onRetry={loadJobs}
            />
          ) : jobs.length === 0 ? (
            <EmptyState
              icon={<Zap className="h-6 w-6" />}
              title="No background jobs"
              hint="Start a background task above and it will appear here with live status."
            />
          ) : (
            <div className="space-y-3">
              {jobs.map((job, i) => {
                const elapsed = fmtElapsed(job.started_at, job.completed_at ?? (job.status === "running" ? new Date(now).toISOString() : null));
                return (
                  <motion.div
                    key={job.job_id}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.05 }}
                  >
                    <Card className="bg-card/60 border-border hover:border-brand/40 transition-colors">
                      <CardContent className="p-4">
                        <div className="flex items-start gap-4">
                          <div className={`w-3 h-3 rounded-full mt-1 ${getStatusColor(job.status)} ${job.status === "running" ? "animate-pulse" : ""}`} />
                          <div className="flex-1 min-w-0">
                            <p className="font-medium truncate text-foreground">{job.task}</p>
                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 mt-2 text-xs text-muted-foreground">
                              {getStatusIcon(job.status)}
                              <span className="capitalize">{job.status}</span>
                              <span aria-hidden="true">•</span>
                              <span>Started {fmtStarted(job.started_at)}</span>
                              {elapsed && (
                                <>
                                  <span aria-hidden="true">•</span>
                                  <span>{job.status === "running" ? "Running" : "Duration"} {elapsed}</span>
                                </>
                              )}
                              {job.error && (
                                <>
                                  <span aria-hidden="true">•</span>
                                  <span className="text-red-500 dark:text-red-400">{job.error}</span>
                                </>
                              )}
                            </div>
                          </div>
                          {job.status === "running" && (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => cancelJob(job.job_id)}
                              aria-label={`Cancel job ${job.task}`}
                              title="Cancel job"
                              className="text-red-500 hover:text-red-400 hover:bg-red-500/10"
                            >
                              <XCircle className="w-4 h-4" />
                            </Button>
                          )}
                        </div>
                      </CardContent>
                    </Card>
                  </motion.div>
                );
              })}
            </div>
          )}
        </div>
      </ScrollArea>
    </div>
  );
}
