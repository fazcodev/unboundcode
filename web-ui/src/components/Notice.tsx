"use client";

import { motion, AnimatePresence } from "framer-motion";
import { AlertTriangle, CheckCircle2, Info, X } from "lucide-react";
import { cn } from "@/lib/utils";

export type NoticeKind = "error" | "success" | "info";

const KIND_STYLES: Record<NoticeKind, { icon: typeof AlertTriangle; classes: string }> = {
  error: {
    icon: AlertTriangle,
    classes: "border-red-500/30 bg-red-500/10 text-red-600 dark:text-red-300",
  },
  success: {
    icon: CheckCircle2,
    classes: "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  info: {
    icon: Info,
    classes: "border-brand/30 bg-brand/10 text-foreground",
  },
};

/**
 * Inline notice banner — replaces native alert() calls. Renders nothing
 * when `notice` is null; auto-dismiss is handled by the caller via onClose.
 */
export function Notice({
  notice,
  onClose,
  className,
}: {
  notice: { kind: NoticeKind; text: string } | null;
  onClose?: () => void;
  className?: string;
}) {
  return (
    <AnimatePresence>
      {notice && (
        <motion.div
          key={notice.text}
          role={notice.kind === "error" ? "alert" : "status"}
          initial={{ opacity: 0, y: -4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          className={cn(
            "flex items-start gap-2 rounded-lg border px-3 py-2 text-xs",
            KIND_STYLES[notice.kind].classes,
            className,
          )}
        >
          {(() => {
            const Icon = KIND_STYLES[notice.kind].icon;
            return <Icon className="mt-px h-3.5 w-3.5 shrink-0" />;
          })()}
          <span className="min-w-0 flex-1 leading-relaxed">{notice.text}</span>
          {onClose && (
            <button
              type="button"
              aria-label="Dismiss"
              onClick={onClose}
              className="shrink-0 rounded p-0.5 opacity-70 transition-opacity hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  );
}
