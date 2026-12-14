"use client";
import { apiFetch } from "@/lib/api";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  MessageSquare,
  Brain,
  Zap,
  Settings as SettingsIcon,
  ChevronsLeft,
  ChevronsRight,
  Loader2,
  Wand2,
  Target,
  Plug,
  BarChart3,
  Send,
  Sun,
  Moon,
  Menu,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { BrandMark } from "@/components/BrandMark";
import { cn } from "@/lib/utils";

import ChatPage from "@/components/pages/ChatPage";
import MemoryPage from "@/components/pages/MemoryPage";
import JobsPage from "@/components/pages/JobsPage";
import SettingsPage from "@/components/pages/SettingsPage";
import ArcanePage from "@/components/pages/ArcanePage";
import PluginsPage from "@/components/pages/PluginsPage";
import SkillsPage from "@/components/pages/SkillsPage";
import UsagePage from "@/components/pages/UsagePage";
import MessagingPage from "@/components/pages/MessagingPage";
import Onboarding from "@/components/Onboarding";

const pages = [
  { id: "chat", name: "Chat", icon: MessageSquare, group: "Workspace" },
  { id: "memory", name: "Memory", icon: Brain, group: "Workspace" },
  { id: "arcane", name: "Arcane Mode", icon: Wand2, group: "Workspace" },
  { id: "jobs", name: "Jobs", icon: Zap, group: "Workspace" },
  { id: "usage", name: "Usage", icon: BarChart3, group: "Insights" },
  { id: "messaging", name: "Messaging", icon: Send, group: "Insights" },
  { id: "skills", name: "Skills", icon: Target, group: "Extend" },
  { id: "plugins", name: "Plugins", icon: Plug, group: "Extend" },
  { id: "settings", name: "Settings", icon: SettingsIcon, group: "Extend" },
];

const navGroups = ["Workspace", "Insights", "Extend"];

interface PageProps {
  onNavigate?: (page: string) => void;
  onRunSetupWizard?: () => void;
}

const pageComponents: Record<string, React.ComponentType<PageProps>> = {
  chat: ChatPage,
  memory: MemoryPage,
  arcane: ArcanePage,
  jobs: JobsPage,
  usage: UsagePage,
  messaging: MessagingPage,
  skills: SkillsPage,
  plugins: PluginsPage,
  settings: SettingsPage,
};

export default function Dashboard() {
  const [currentPage, setCurrentPage] = useState("chat");
  const [visitedPages, setVisitedPages] = useState<ReadonlySet<string>>(new Set(["chat"]));
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  useEffect(() => {
    const saved = window.localStorage.getItem("unboundcode-theme");
    if (saved === "light" || saved === "dark") {
      setTheme(saved);
    }
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    window.localStorage.setItem("unboundcode-theme", theme);
  }, [theme]);

  useEffect(() => {
    const onResize = () => {
      if (window.innerWidth >= 768) setMobileNavOpen(false);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  const [showOnboarding, setShowOnboarding] = useState<boolean | null>(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const applyUrl = () => {
      const page = new URLSearchParams(window.location.search).get("page");
      if (page && pages.some((entry) => entry.id === page)) {
        setCurrentPage(page);
        setVisitedPages((prev) => {
          if (prev.has(page)) return prev;
          const next = new Set(prev);
          next.add(page);
          return next;
        });
      } else if (!page) {
        // Back to the first entry in history: the shell had no page id, so it
        // must not leave the previous page (for example Memory) on screen.
        setCurrentPage("chat");
      }
    };
    applyUrl();
    window.addEventListener("popstate", applyUrl);
    return () => window.removeEventListener("popstate", applyUrl);
  }, []);

  useEffect(() => {
    // MemoryPage dispatches this when any API call returns 401, including a
    // session that expires while the page is already open.
    const onUnauthorized = () => setAuthRequired(true);
    window.addEventListener("unboundcode:unauthorized", onUnauthorized);
    return () =>
      window.removeEventListener("unboundcode:unauthorized", onUnauthorized);
  }, []);

  const navigate = (page: string) => {
    setCurrentPage(page);
    setVisitedPages((prev) => {
      if (prev.has(page)) return prev;
      const next = new Set(prev);
      next.add(page);
      return next;
    });
    const url = new URL(window.location.href);
    url.searchParams.set("page", page);
    window.history.pushState({ page }, "", url);
  };

  // Check if onboarding is needed
  useEffect(() => {
    const checkOnboarding = async () => {
      try {
        const authRes = await apiFetch("/api/memory/settings");
        if (authRes.status === 401) {
          setAuthRequired(true);
          return;
        }
        const res = await apiFetch("/api/settings");
        const data = await res.json();

        // Check if any provider has a key configured
        const hasAnyKey = Object.values(data.providers || {}).some(
          (p) => (p as { has_key?: boolean }).has_key,
        );

        setShowOnboarding(!hasAnyKey);
      } catch {
        // If API fails, show dashboard anyway
        setShowOnboarding(false);
      } finally {
        setLoading(false);
      }
    };

    checkOnboarding();
  }, []);

  const handleOnboardingComplete = () => {
    setShowOnboarding(false);
  };

  const handleRunSetupWizard = () => {
    setShowOnboarding(true);
  };

  if (authRequired) {
    return (
      <div className="relative flex min-h-screen items-center justify-center overflow-hidden px-6">
        <div className="pointer-events-none absolute inset-0">
          <div className="aura -left-24 -top-24 h-96 w-96 bg-brand/20" />
          <div className="aura -bottom-32 right-0 h-96 w-96 bg-brand-2/10" />
        </div>
        <div className="relative w-full max-w-md rounded-2xl border border-border bg-card/80 p-8 text-center shadow-2xl backdrop-blur-xl">
          <BrandMark className="mx-auto mb-5 h-12 w-12" />
          <h1 className="text-xl font-semibold text-foreground">Reconnect to the dashboard</h1>
          <p className="mt-3 text-sm text-muted-foreground">
            The local session expired. Run <code className="font-mono text-foreground">unboundcode web --print-url</code> and open the printed link;
            it exchanges a single-use nonce for a new HttpOnly session.
          </p>
          <Button className="mt-5" onClick={() => window.location.reload()}>
            Retry
          </Button>
        </div>
      </div>
    );
  }

  // Loading state
  if (loading) {
    return (
      <div className="relative flex h-screen flex-col items-center justify-center gap-5 overflow-hidden">
        <div className="pointer-events-none absolute inset-0">
          <div className="aura left-1/2 top-1/2 h-96 w-96 -translate-x-1/2 -translate-y-1/2 bg-brand/20" />
        </div>
        <BrandMark className="relative h-14 w-14 animate-float-soft" />
        <div className="relative flex items-center gap-2 text-sm text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin text-brand-2" />
          Starting the dashboard…
        </div>
      </div>
    );
  }

  // Show onboarding if needed
  if (showOnboarding) {
    return <Onboarding onComplete={handleOnboardingComplete} />;
  }

  return (
    <div className="relative flex h-screen overflow-hidden">
      {/* Ambient light + blueprint grid behind the content */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="aura -left-40 -top-40 h-[30rem] w-[30rem] bg-brand/15" />
        <div className="aura right-0 top-1/3 h-[26rem] w-[26rem] bg-brand-2/10" />
        <div className="bg-blueprint absolute inset-0" />
      </div>

      {/* Mobile backdrop */}
      <AnimatePresence>
        {mobileNavOpen && (
          <motion.button
            type="button"
            aria-label="Close navigation"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setMobileNavOpen(false)}
            className="fixed inset-0 z-30 bg-black/60 backdrop-blur-sm md:hidden"
          />
        )}
      </AnimatePresence>

      {/* Mobile menu button */}
      <button
        type="button"
        aria-label="Open navigation"
        onClick={() => setMobileNavOpen(true)}
        className="fixed left-4 top-4 z-40 flex h-10 w-10 items-center justify-center rounded-xl border border-border bg-card/80 text-foreground shadow-lg backdrop-blur-xl transition-colors hover:border-brand/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60 md:hidden"
      >
        <Menu className="h-5 w-5" />
      </button>

      {/* Sidebar */}
      <motion.aside
        initial={false}
        animate={{
          width: sidebarOpen ? 272 : 84,
          x: mobileNavOpen ? 0 : undefined,
        }}
        transition={{ type: "spring", stiffness: 280, damping: 32 }}
        className={cn(
          "relative z-40 flex flex-col border-r border-border bg-sidebar/80 backdrop-blur-2xl",
          "max-md:fixed max-md:inset-y-0 max-md:left-0 max-md:shadow-2xl",
          mobileNavOpen ? "max-md:translate-x-0" : "max-md:-translate-x-full",
          "transition-transform duration-300 md:translate-x-0",
        )}
      >
        {/* Logo */}
        <div className={cn("flex items-center gap-3 border-b border-border", sidebarOpen ? "px-5 py-5" : "justify-center px-3 py-5")}>
          <motion.div whileHover={{ scale: 1.06, rotate: -3 }} whileTap={{ scale: 0.94 }} className="shrink-0">
            <BrandMark className="h-10 w-10 drop-shadow-[0_6px_18px_rgba(110,90,255,0.35)]" title="UnboundCode" />
          </motion.div>
          <AnimatePresence>
            {sidebarOpen && (
              <motion.div
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -8 }}
                className="min-w-0"
              >
                <div className="text-gradient text-[17px] font-semibold leading-tight tracking-tight">
                  UnboundCode
                </div>
                <div className="text-[10px] font-medium uppercase tracking-[0.18em] text-zinc-500">
                  Local workspace
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Nav */}
        <ScrollArea className="flex-1 py-4">
          <nav className={cn("space-y-5", sidebarOpen ? "px-3" : "px-2")}>
            {navGroups.map((group) => (
              <div key={group} className="space-y-1">
                <AnimatePresence>
                  {sidebarOpen && (
                    <motion.p
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-[0.16em] text-zinc-600"
                    >
                      {group}
                    </motion.p>
                  )}
                </AnimatePresence>
                {pages
                  .filter((page) => page.group === group)
                  .map((page) => {
                    const active = currentPage === page.id;
                    return (
                      <motion.button
                        key={page.id}
                        onClick={() => {
                          navigate(page.id);
                          setMobileNavOpen(false);
                        }}
                        whileTap={{ scale: 0.98 }}
                        title={sidebarOpen ? undefined : page.name}
                        className={cn(
                          "group relative flex w-full items-center gap-3 rounded-xl py-2.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60",
                          sidebarOpen ? "px-3" : "justify-center px-0",
                          active
                            ? "bg-accent text-accent-foreground shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]"
                            : "text-muted-foreground hover:bg-accent/60 hover:text-foreground",
                        )}
                      >
                        {active && (
                          <span className="absolute left-0 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-full bg-gradient-to-b from-brand-2 to-brand" />
                        )}
                        <page.icon
                          className={cn(
                            "h-[18px] w-[18px] flex-shrink-0 transition-colors",
                            active
                              ? "text-brand-2"
                              : "text-muted-foreground group-hover:text-foreground",
                          )}
                        />
                        <AnimatePresence>
                          {sidebarOpen && (
                            <motion.span
                              initial={{ opacity: 0, x: -6 }}
                              animate={{ opacity: 1, x: 0 }}
                              exit={{ opacity: 0, x: -6 }}
                              className="truncate"
                            >
                              {page.name}
                            </motion.span>
                          )}
                        </AnimatePresence>
                      </motion.button>
                    );
                  })}
              </div>
            ))}
          </nav>
        </ScrollArea>

        {/* Footer */}
        <div className="space-y-2 border-t border-border p-3">
          <button
            type="button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            title={theme === "dark" ? "Light theme" : "Dark theme"}
            className={cn(
              "flex w-full items-center gap-2 rounded-xl bg-accent/50 px-2.5 py-2 text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60",
              sidebarOpen ? "" : "justify-center px-0",
            )}
          >
            {theme === "dark" ? (
              <Sun className="h-3.5 w-3.5 shrink-0 text-brand-2" />
            ) : (
              <Moon className="h-3.5 w-3.5 shrink-0 text-brand" />
            )}
            <AnimatePresence>
              {sidebarOpen && (
                <motion.span
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="truncate"
                >
                  {theme === "dark" ? "Light theme" : "Dark theme"}
                </motion.span>
              )}
            </AnimatePresence>
          </button>
          <div
            className={cn(
              "flex items-center gap-2 rounded-xl bg-accent/30 px-2.5 py-2 text-[11px] text-muted-foreground",
              sidebarOpen ? "" : "justify-center",
            )}
          >
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400/50" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
            </span>
            <AnimatePresence>
              {sidebarOpen && (
                <motion.span
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="truncate"
                >
                  v0.6.0 · Local mode
                </motion.span>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Toggle (desktop only; mobile uses the drawer) */}
        <button
          type="button"
          aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
          className="absolute -right-3 top-[72px] hidden h-6 w-6 items-center justify-center rounded-full border border-border bg-card text-muted-foreground shadow-lg transition-colors hover:border-brand/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60 md:flex"
          onClick={() => setSidebarOpen(!sidebarOpen)}
        >
          {sidebarOpen ? (
            <ChevronsLeft className="h-3.5 w-3.5" />
          ) : (
            <ChevronsRight className="h-3.5 w-3.5" />
          )}
        </button>
      </motion.aside>

      {/* Main Content — keep-alive: visited pages stay mounted (hidden)
          so their state, scroll, and in-flight work survive tab switches
          instead of remounting from defaults on every navigation. */}
      <main className="relative z-10 flex-1 overflow-hidden">
        {pages.map((page) => {
          if (!visitedPages.has(page.id)) return null;
          const PageComponent = pageComponents[page.id];
          const active = currentPage === page.id;
          return (
            <div
              key={page.id}
              className={cn("h-full", !active && "hidden")}
              aria-hidden={!active}
            >
              <motion.div
                initial={false}
                animate={{ opacity: active ? 1 : 0, y: active ? 0 : 8 }}
                transition={{ duration: 0.18, ease: "easeOut" }}
                className="h-full"
              >
                {page.id === "settings" ? (
                  <PageComponent onRunSetupWizard={handleRunSetupWizard} />
                ) : (
                  <PageComponent onNavigate={navigate} />
                )}
              </motion.div>
            </div>
          );
        })}
      </main>
    </div>
  );
}
