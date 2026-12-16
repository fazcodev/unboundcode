"use client";
import { apiFetch } from "@/lib/api";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Target, Plus, Play, RefreshCw, ChevronRight, CircleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Skeleton } from "@/components/ui/skeleton";
import { Notice } from "@/components/Notice";
import { EmptyState } from "@/components/EmptyState";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

interface Skill {
  name: string;
  description: string;
  steps: number;
  steps_preview: string[];
}

interface SkillStep {
  description: string;
  command: string | null;
}

interface SkillDetail {
  name: string;
  steps: SkillStep[];
}

export default function SkillsPage() {
  const [skills, setSkills] = useState<Skill[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "error" | "success"; text: string } | null>(null);
  const [newSkillName, setNewSkillName] = useState("");
  const [newSkillDesc, setNewSkillDesc] = useState("");
  const [creating, setCreating] = useState(false);
  const [dialogOpen, setDialogOpen] = useState(false);
  const [runningSkill, setRunningSkill] = useState<string | null>(null);
  const [skillResult, setSkillResult] = useState<string | null>(null);
  const [resultDialogOpen, setResultDialogOpen] = useState(false);
  const [pendingSkill, setPendingSkill] = useState<SkillDetail | null>(null);
  const [preparingSkill, setPreparingSkill] = useState<string | null>(null);

  useEffect(() => {
    loadSkills();
  }, []);

  const loadSkills = async () => {
    setLoading(true);
    try {
      const res = await apiFetch("/api/skills");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSkills(data.skills || []);
      setLoadError(null);
    } catch {
      setLoadError("Could not load skills. Is the server reachable?");
    } finally {
      setLoading(false);
    }
  };

  // C4: pages stay mounted, so reload project skills when trust changes.
  useEffect(() => {
    const reloadOnTrustChange = () => loadSkills();
    window.addEventListener("unboundcode:trust-changed", reloadOnTrustChange);
    return () =>
      window.removeEventListener("unboundcode:trust-changed", reloadOnTrustChange);
  }, []);

  const createSkill = async () => {
    if (!newSkillName.trim()) return;

    setCreating(true);
    try {
      const res = await apiFetch("/api/skills/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: newSkillName.trim(),
          description: newSkillDesc.trim(),
        }),
      });
      const data = await res.json();

      if (data.success) {
        setNewSkillName("");
        setNewSkillDesc("");
        setDialogOpen(false);
        setNotice({ kind: "success", text: `Skill "${newSkillName.trim()}" created.` });
        loadSkills();
      } else {
        setNotice({ kind: "error", text: data.message || "Failed to create skill." });
      }
    } catch {
      setNotice({ kind: "error", text: "Failed to create skill. Please try again." });
    } finally {
      setCreating(false);
    }
  };

  const prepareRunSkill = async (name: string) => {
    setPreparingSkill(name);
    try {
      const res = await apiFetch(`/api/skills/${encodeURIComponent(name)}`);
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        setNotice({ kind: "error", text: "Failed to load skill: " + (data.detail || `HTTP ${res.status}`) });
        return;
      }
      const data = await res.json();
      setPendingSkill({ name, steps: data.steps || [] });
    } catch {
      setNotice({ kind: "error", text: "Failed to load skill steps. Please try again." });
    } finally {
      setPreparingSkill(null);
    }
  };

  const runSkill = async (name: string) => {
    setRunningSkill(name);
    try {
      const res = await apiFetch(`/api/skills/${encodeURIComponent(name)}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();

      if (data.success) {
        setPendingSkill(null);
        setSkillResult(data.response);
        setResultDialogOpen(true);
      } else {
        setNotice({ kind: "error", text: "Failed to run skill: " + (data.detail || "Unknown error") });
      }
    } catch {
      setNotice({ kind: "error", text: "Failed to run skill. Please try again." });
    } finally {
      setRunningSkill(null);
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="app-header">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-semibold flex items-center gap-2">
              <Target className="h-5 w-5 text-brand-2" />
              Skills
            </h1>
            <p className="text-sm text-zinc-400 mt-1">
              Reusable workflows and automation sequences
            </p>
          </div>
          <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
            <DialogTrigger asChild>
              <Button className="bg-gradient-to-br from-brand-2 via-brand to-brand-3 hover:brightness-110">
                <Plus className="w-4 h-4 mr-2" />
                New Skill
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Create New Skill</DialogTitle>
                <DialogDescription>
                  Create a reusable workflow that can be triggered on demand.
                </DialogDescription>
              </DialogHeader>
              <div className="space-y-4">
                <div>
                  <label htmlFor="skill-name" className="text-sm text-muted-foreground mb-1 block">Name</label>
                  <Input
                    id="skill-name"
                    placeholder="deploy-to-staging"
                    value={newSkillName}
                    onChange={(e) => setNewSkillName(e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="skill-desc" className="text-sm text-muted-foreground mb-1 block">Description</label>
                  <Textarea
                    id="skill-desc"
                    placeholder="Deploy the application to staging environment"
                    value={newSkillDesc}
                    onChange={(e) => setNewSkillDesc(e.target.value)}
                    rows={3}
                  />
                </div>
              </div>
              <DialogFooter>
                <Button variant="outline" onClick={() => setDialogOpen(false)}>
                  Cancel
                </Button>
                <Button
                  onClick={createSkill}
                  disabled={!newSkillName.trim() || creating}
                  className="bg-gradient-to-br from-brand-2 via-brand to-brand-3 hover:brightness-110"
                >
                  {creating ? <RefreshCw className="w-4 h-4 animate-spin" /> : "Create"}
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>
      </div>

      <ScrollArea className="min-h-0 flex-1">
        <div className="max-w-4xl mx-auto px-6 py-6">
          <Notice notice={notice} onClose={() => setNotice(null)} className="mb-4" />
          {loading ? (
            <div className="grid gap-4 sm:grid-cols-2" aria-label="Loading skills">
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-36 w-full" />
              ))}
            </div>
          ) : loadError ? (
            <EmptyState
              error
              icon={<CircleAlert className="h-6 w-6" />}
              title="Couldn't load skills"
              hint={loadError}
              onRetry={loadSkills}
            />
          ) : skills.length === 0 ? (
            <EmptyState
              icon={<Target className="h-6 w-6" />}
              title="No skills configured"
              hint="Skills are reusable workflows defined in UNBOUNDCODE.md or ~/.unboundcode/skills/. Create your first skill to automate repetitive tasks."
              action={
                <Button
                  variant="outline"
                  onClick={() => setDialogOpen(true)}
                >
                  <Plus className="w-4 h-4 mr-2" />
                  Create Skill
                </Button>
              }
            />
          ) : (
            <div className="grid gap-4 sm:grid-cols-2">
              {skills.map((skill, i) => (
                <motion.div
                  key={skill.name}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.05 }}
                >
                  <Card className="bg-card/60 border-border hover:border-brand/40 transition-colors h-full">
                    <CardContent className="p-5">
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-center gap-3 min-w-0">
                          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-brand/25 to-brand-2/20">
                            <Target className="h-5 w-5 text-brand-2" />
                          </div>
                          <div className="min-w-0">
                            <h3 className="font-semibold truncate">{skill.name}</h3>
                            <p className="text-sm text-muted-foreground line-clamp-2">
                              {skill.description || "No description"}
                            </p>
                          </div>
                        </div>
                        <Button
                          size="sm"
                          onClick={() => prepareRunSkill(skill.name)}
                          disabled={runningSkill === skill.name || preparingSkill === skill.name}
                          className="bg-gradient-to-br from-brand-2 via-brand to-brand-3 hover:brightness-110 shrink-0"
                        >
                          {runningSkill === skill.name ? (
                            <RefreshCw className="w-4 h-4 animate-spin" />
                          ) : (
                            <>
                              <Play className="w-4 h-4 mr-1" />
                              Run
                            </>
                          )}
                        </Button>
                      </div>
                      <div className="mt-4">
                        <div className="flex items-center gap-2 mb-2">
                          <Badge variant="secondary">{skill.steps} steps</Badge>
                        </div>
                        {skill.steps_preview.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                            {skill.steps_preview.map((step, j) => (
                              <span key={j} className="flex items-center gap-1">
                                {j > 0 && <ChevronRight className="w-3 h-3" />}
                                {step}
                              </span>
                            ))}
                            {skill.steps > 3 && <span>…</span>}
                          </div>
                        )}
                      </div>
                    </CardContent>
                  </Card>
                </motion.div>
              ))}
            </div>
          )}
        </div>
      </ScrollArea>

      {/* C2: show every step and command before a skill runs. */}
      <Dialog
        open={pendingSkill !== null}
        onOpenChange={(open) => {
          if (!open && runningSkill === null) setPendingSkill(null);
        }}
      >
        <DialogContent className="max-w-2xl max-h-[80vh]">
          <DialogHeader>
            <DialogTitle>Run skill: {pendingSkill?.name}</DialogTitle>
            <DialogDescription>
              Check every step and command before UnboundCode starts.
            </DialogDescription>
          </DialogHeader>
          <ScrollArea className="max-h-[50vh]">
            <ol className="space-y-3 text-sm">
              {(pendingSkill?.steps || []).map((step, index) => (
                <li key={index} className="rounded-lg border border-border p-3">
                  <div className="font-medium">{step.description}</div>
                  {step.command && (
                    <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded bg-accent/50 p-2 text-xs">
                      {step.command}
                    </pre>
                  )}
                </li>
              ))}
            </ol>
          </ScrollArea>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setPendingSkill(null)}
              disabled={runningSkill !== null}
            >
              Cancel
            </Button>
            <Button
              onClick={() => pendingSkill && runSkill(pendingSkill.name)}
              disabled={runningSkill !== null}
            >
              {runningSkill !== null ? (
                <RefreshCw className="w-4 h-4 animate-spin" />
              ) : (
                "Run skill"
              )}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Result Dialog */}
      <Dialog open={resultDialogOpen} onOpenChange={setResultDialogOpen}>
        <DialogContent className="max-w-2xl max-h-[80vh]">
          <DialogHeader>
            <DialogTitle>Skill Result</DialogTitle>
          </DialogHeader>
          <ScrollArea className="max-h-[60vh]">
            <pre className="text-sm bg-accent/50 border border-border p-4 rounded-lg overflow-x-auto whitespace-pre-wrap">
              {skillResult}
            </pre>
          </ScrollArea>
          <DialogFooter>
            <Button variant="outline" onClick={() => setResultDialogOpen(false)}>
              Close
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
