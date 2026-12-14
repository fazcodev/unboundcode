"use client";
import { apiFetch } from "@/lib/api";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Plug, Plus, RefreshCw, Package, CircleAlert, FolderOpen } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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

interface Plugin {
  name: string;
  version: string;
  description: string;
  tools_count: number;
  hooks_count: number;
}

export default function PluginsPage() {
  const [plugins, setPlugins] = useState<Plugin[]>([]);
  const [pluginsDir, setPluginsDir] = useState("");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "error" | "success"; text: string } | null>(null);
  const [newPluginName, setNewPluginName] = useState("");
  const [creating, setCreating] = useState(false);
  const [dialogOpen, setDialogOpen] = useState(false);

  useEffect(() => {
    loadPlugins();
  }, []);

  const loadPlugins = async () => {
    setLoading(true);
    try {
      const res = await apiFetch("/api/plugins");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setPlugins(data.plugins || []);
      setPluginsDir(data.plugins_dir || "");
      setLoadError(null);
    } catch {
      setLoadError("Could not load plugins. Is the server reachable?");
    } finally {
      setLoading(false);
    }
  };

  const createPlugin = async () => {
    if (!newPluginName.trim()) return;

    setCreating(true);
    try {
      const res = await apiFetch("/api/plugins/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: newPluginName.trim() }),
      });
      const data = await res.json();

      if (data.success) {
        setNewPluginName("");
        setDialogOpen(false);
        setNotice({ kind: "success", text: `Plugin "${newPluginName.trim()}" created.` });
        loadPlugins();
      } else {
        setNotice({ kind: "error", text: data.message || "Failed to create plugin." });
      }
    } catch {
      setNotice({ kind: "error", text: "Failed to create plugin. Please try again." });
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="app-header">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-semibold flex items-center gap-2">
              <Plug className="h-5 w-5 text-brand-2" />
              Plugins
            </h1>
            <p className="text-sm text-zinc-400 mt-1">
              Extend UnboundCode with custom tools and hooks
            </p>
          </div>
          <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
            <DialogTrigger asChild>
              <Button className="bg-gradient-to-br from-brand-2 via-brand to-brand-3 hover:brightness-110">
                <Plus className="w-4 h-4 mr-2" />
                New Plugin
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Create New Plugin</DialogTitle>
                <DialogDescription>
                  Enter a name for your new plugin. A template will be created with example tools and hooks.
                </DialogDescription>
              </DialogHeader>
              <Input
                placeholder="my-plugin"
                value={newPluginName}
                onChange={(e) => setNewPluginName(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && createPlugin()}
                aria-label="Plugin name"
              />
              <DialogFooter>
                <Button variant="outline" onClick={() => setDialogOpen(false)}>
                  Cancel
                </Button>
                <Button
                  onClick={createPlugin}
                  disabled={!newPluginName.trim() || creating}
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
            <div className="grid gap-4" aria-label="Loading plugins">
              {[0, 1, 2].map((i) => (
                <Skeleton key={i} className="h-32 w-full" />
              ))}
            </div>
          ) : loadError ? (
            <EmptyState
              error
              icon={<CircleAlert className="h-6 w-6" />}
              title="Couldn't load plugins"
              hint={loadError}
              onRetry={loadPlugins}
            />
          ) : plugins.length === 0 ? (
            <EmptyState
              icon={<Package className="h-6 w-6" />}
              title="No plugins installed"
              hint="Plugins extend UnboundCode with custom tools, hooks, and integrations. Create your first plugin to get started."
              action={
                <Button variant="outline" onClick={() => setDialogOpen(true)}>
                  <Plus className="w-4 h-4 mr-2" />
                  Create Plugin
                </Button>
              }
            />
          ) : (
            <div className="grid gap-4">
              {plugins.map((plugin, i) => (
                <motion.div
                  key={plugin.name}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.05 }}
                >
                  <Card className="bg-card/60 border-border hover:border-brand/40 transition-colors">
                    <CardContent className="p-6">
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-center gap-4 min-w-0">
                          <div className="h-12 w-12 shrink-0 rounded-xl bg-gradient-to-br from-brand/25 to-brand-2/20 flex items-center justify-center">
                            <Plug className="h-5 w-5 text-brand-2" />
                          </div>
                          <div className="min-w-0">
                            <h3 className="font-semibold text-lg truncate">{plugin.name}</h3>
                            <p className="text-sm text-muted-foreground line-clamp-2">
                              {plugin.description || "No description"}
                            </p>
                          </div>
                        </div>
                        <Badge variant="secondary" className="text-xs shrink-0">
                          v{plugin.version}
                        </Badge>
                      </div>
                      <div className="mt-4 flex items-center gap-4">
                        <div className="flex items-center gap-2 text-sm text-muted-foreground">
                          <span className="w-2 h-2 rounded-full bg-brand-2" />
                          {plugin.tools_count} tools
                        </div>
                        <div className="flex items-center gap-2 text-sm text-muted-foreground">
                          <span className="w-2 h-2 rounded-full bg-brand-3" />
                          {plugin.hooks_count} hooks
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </motion.div>
              ))}
            </div>
          )}
          {pluginsDir && (
            <div className="mt-8 flex items-center gap-2 text-xs text-muted-foreground">
              <FolderOpen className="h-3.5 w-3.5 shrink-0" />
              <span>Plugins directory:</span>
              <code className="rounded bg-accent/60 border border-border px-2 py-0.5 font-mono text-foreground break-all">{pluginsDir}</code>
            </div>
          )}
        </div>
      </ScrollArea>
    </div>
  );
}
