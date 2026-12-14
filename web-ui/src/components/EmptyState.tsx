"use client";

import { motion } from "framer-motion";
import { RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Shared empty/error state: gradient icon tile, title, hint, and an
 * optional action. Use `error` for failed loads (with onRetry) so a
 * network failure never looks like "no data".
 */
export function EmptyState({
  icon,
  title,
  hint,
  action,
  error = false,
  onRetry,
  className,
}: {
  icon: React.ReactNode;
  title: string;
  hint?: string;
  action?: React.ReactNode;
  error?: boolean;
  onRetry?: () => void;
  className?: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className={cn("flex flex-col items-center justify-center py-16 text-center", className)}
    >
      <div
        className={cn(
          "mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border shadow-lg",
          error
            ? "border-red-500/30 bg-red-500/10 text-red-500"
            : "border-brand/25 bg-gradient-to-br from-brand/20 via-brand-2/15 to-brand-3/20 text-brand-2",
        )}
      >
        {icon}
      </div>
      <h3 className="text-base font-semibold text-foreground">{title}</h3>
      {hint && <p className="mt-1.5 max-w-sm text-sm leading-relaxed text-muted-foreground">{hint}</p>}
      {(action || onRetry) && (
        <div className="mt-5 flex items-center gap-2">
          {action}
          {onRetry && (
            <Button variant="outline" size="sm" onClick={onRetry}>
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              Retry
            </Button>
          )}
        </div>
      )}
    </motion.div>
  );
}
