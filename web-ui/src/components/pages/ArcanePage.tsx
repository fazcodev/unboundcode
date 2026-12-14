"use client";
import { apiFetch } from "@/lib/api";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Wand2, Play, Square, Clock, CheckCircle, XCircle, AlertCircle, RefreshCw, CircleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Slider } from "@/components/ui/slider";
import { Skeleton } from "@/components/ui/skeleton";
import { Notice } from "@/components/Notice";
import { EmptyState } from "@/components/EmptyState";

interface ArcaneJob {
  id: string;
  task: string;
  status: "starting" | "running" | "completed" | "failed" | "stopped";
  started_at: string;
  current_iteration: number;
  max_iterations: number;
  max_cost: number;
  result?: {
    success: boolean;
    iterations: number;
    total_cost: number;
    error?: string;
  };
  error?: string;
}

export default function ArcanePage() {
  const [task, setTask] = useState("");
  const [maxIterations, setMaxIterations] = useState(50);
  const [maxCost, setMaxCost] = useState(10.0);
  const [feedbackCommands, setFeedbackCommands] = useState("npm test");
  const [jobs, setJobs] = useState<ArcaneJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "error" | "success"; text: string } | null>(null);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    loadJobs();
    const interval = setInterval(loadJobs, 5000); // Poll every 5s
    return () => clearInterval(interval);
  }, []);

  const loadJobs = async () => {
    try {
      const res = await apiFetch("/api/arcane/jobs");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setJobs(data.jobs || []);
      setLoadError(null);
    } catch {
      setLoadError("Could not load Arcane jobs. Is the server reachable?");
    } finally {
      setLoading(false);
    }
  };

  const startArcane = async () => {
    if (!task.trim()) return;
    
    setStarting(true);
    try {
      const res = await apiFetch("/api/arcane/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task: task.trim(),
          max_iterations: maxIterations,
          max_cost: maxCost,
          feedback_commands: feedbackCommands.split("\n").map(c => c.trim()).filter(Boolean),
        }),
      });
      const data = await res.json();
      
      if (data.success) {
        setTask("");
        setNotice({ kind: "success", text: "Arcane job started." });
        loadJobs();
      } else {
        setNotice({ kind: "error", text: "Failed to start Arcane job. Please try again." });
      }
    } catch {
      setNotice({ kind: "error", text: "Failed to start Arcane job. Please try again." });
    } finally {
      setStarting(false);
    }
  };

  const stopJob = async (jobId: string) => {
    try {
      const res = await apiFetch(`/api/arcane/stop/${jobId}`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      loadJobs();
    } catch {
      setNotice({ kind: "error", text: "Failed to stop job. Please try again." });
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "running":
      case "starting":
        return <RefreshCw className="w-4 h-4 animate-spin text-blue-400" />;
      case "completed":
        return <CheckCircle className="w-4 h-4 text-green-400" />;
      case "failed":
        return <XCircle className="w-4 h-4 text-red-400" />;
      case "stopped":
        return <AlertCircle className="w-4 h-4 text-yellow-400" />;
      default:
        return <Clock className="w-4 h-4 text-zinc-400" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case "running":
      case "starting":
        return "bg-blue-600/20 text-blue-400 border-blue-600/30";
      case "completed":
        return "bg-green-600/20 text-green-400 border-green-600/30";
      case "failed":
        return "bg-red-600/20 text-red-400 border-red-600/30";
      case "stopped":
        return "bg-yellow-600/20 text-yellow-400 border-yellow-600/30";
      default:
        return "bg-zinc-600/20 text-zinc-400 border-zinc-600/30";
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="app-header">
        <h1 className="text-xl font-semibold flex items-center gap-2">
          <Wand2 className="h-5 w-5 text-brand-3" />
          Arcane Mode
        </h1>
        <p className="text-sm text-zinc-400 mt-1">
          Autonomous task completion with test/lint feedback loops
        </p>
      </div>

      <div className="flex-1 overflow-y-auto lg:overflow-hidden flex flex-col lg:flex-row">
        {/* Left: New Task Form */}
        <div className="lg:w-1/2 lg:border-r border-border p-6 lg:overflow-y-auto">
          <Notice notice={notice} onClose={() => setNotice(null)} className="mb-4" />
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
            <Card className="bg-card/60 border-border">
              <CardHeader>
                <CardTitle className="text-lg flex items-center gap-2">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-brand/25 to-brand-3/20">
                    <Wand2 className="h-4 w-4 text-brand-3" />
                  </span>
                  New Autonomous Task
                </CardTitle>
                <CardDescription>
                  Arcane will iterate until the task is complete or limits are reached
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <label htmlFor="arcane-task" className="text-sm text-muted-foreground mb-2 block">Task Description</label>
                  <Textarea
                    id="arcane-task"
                    placeholder="Describe what you want Arcane to accomplish..."
                    value={task}
                    onChange={(e) => setTask(e.target.value)}
                    className="min-h-24"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-sm text-muted-foreground mb-2 block">
                      Max Iterations: {maxIterations}
                    </label>
                    <Slider
                      value={[maxIterations]}
                      onValueChange={(v) => setMaxIterations(v[0])}
                      min={5}
                      max={100}
                      step={5}
                      className="py-2"
                      aria-label="Max iterations"
                    />
                  </div>
                  <div>
                    <label className="text-sm text-muted-foreground mb-2 block">
                      Max Cost: ${maxCost.toFixed(2)}
                    </label>
                    <Slider
                      value={[maxCost]}
                      onValueChange={(v) => setMaxCost(v[0])}
                      min={1}
                      max={50}
                      step={1}
                      className="py-2"
                      aria-label="Max cost in dollars"
                    />
                  </div>
                </div>

                <div>
                  <label htmlFor="arcane-feedback" className="text-sm text-muted-foreground mb-2 block">
                    Feedback Commands (one per line)
                  </label>
                  <Textarea
                    id="arcane-feedback"
                    placeholder="npm test&#10;npm run lint"
                    value={feedbackCommands}
                    onChange={(e) => setFeedbackCommands(e.target.value)}
                    className="font-mono text-sm"
                    rows={3}
                  />
                </div>

                <Button
                  onClick={startArcane}
                  disabled={!task.trim() || starting}
                  className="h-12 w-full bg-gradient-to-br from-brand via-brand-3 to-brand-2 hover:brightness-110"
                >
                  {starting ? (
                    <RefreshCw className="w-4 h-4 animate-spin mr-2" />
                  ) : (
                    <Play className="w-4 h-4 mr-2" />
                  )}
                  Start Arcane Mode
                </Button>
              </CardContent>
            </Card>
          </motion.div>
        </div>

        {/* Right: Jobs List */}
        <div className="lg:w-1/2 p-6 lg:overflow-y-auto">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Recent Jobs</h2>
            <Button variant="ghost" size="sm" onClick={loadJobs} aria-label="Refresh jobs" title="Refresh">
              <RefreshCw className="w-4 h-4" />
            </Button>
          </div>

          <div className="space-y-3">
            {loading ? (
              <div className="space-y-3" aria-label="Loading Arcane jobs">
                {[0, 1, 2].map((i) => (
                  <Skeleton key={i} className="h-28 w-full" />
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
                icon={<Wand2 className="h-6 w-6" />}
                title="No Arcane jobs yet"
                hint="Start a new autonomous task and its progress will appear here."
              />
            ) : (
              jobs.map((job) => {
                const pct = job.max_iterations > 0
                  ? Math.min(100, Math.round(((job.result?.iterations ?? job.current_iteration) / job.max_iterations) * 100))
                  : 0;
                return (
                  <motion.div
                    key={job.id}
                    initial={{ opacity: 0, x: 20 }}
                    animate={{ opacity: 1, x: 0 }}
                  >
                    <Card className="bg-card/60 border-border hover:border-brand/40 transition-colors">
                      <CardContent className="p-4">
                        <div className="flex items-start justify-between mb-2 gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            {getStatusIcon(job.status)}
                            <Badge className={getStatusColor(job.status)}>
                              {job.status}
                            </Badge>
                            <span className="text-xs text-muted-foreground truncate">#{job.id}</span>
                          </div>
                          {(job.status === "running" || job.status === "starting") && (
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => stopJob(job.id)}
                              className="h-7 shrink-0"
                            >
                              <Square className="w-3 h-3 mr-1" />
                              Stop
                            </Button>
                          )}
                        </div>
                        <p className="text-sm text-foreground mb-2 line-clamp-2">
                          {job.task}
                        </p>
                        {(job.status === "running" || job.status === "starting") && (
                          <div className="mb-2">
                            <div
                              className="h-1.5 overflow-hidden rounded-full bg-accent"
                              role="progressbar"
                              aria-valuenow={pct}
                              aria-valuemin={0}
                              aria-valuemax={100}
                              aria-label={`Iteration progress ${pct}%`}
                            >
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-brand-2 via-brand to-brand-3 transition-all duration-500"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                            <p className="mt-1 text-[11px] text-muted-foreground">
                              Iteration {job.current_iteration} of {job.max_iterations}
                            </p>
                          </div>
                        )}
                        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
                          <span>Started: {new Date(job.started_at).toLocaleTimeString()}</span>
                          {job.result && (
                            <>
                              <span>Iterations: {job.result.iterations}</span>
                              <span>Cost: ${job.result.total_cost.toFixed(2)}</span>
                            </>
                          )}
                        </div>
                        {job.error && (
                          <p className="text-xs text-red-500 dark:text-red-400 mt-2">{job.error}</p>
                        )}
                      </CardContent>
                    </Card>
                  </motion.div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
