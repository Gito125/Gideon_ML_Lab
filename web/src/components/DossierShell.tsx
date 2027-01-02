"use client";

import Link from "next/link";
import { useEffect, useState, useSyncExternalStore } from "react";
import { checkApiMode, type ApiMode } from "../lib/api";

function subscribeOnline(cb: () => void) {
  window.addEventListener("online", cb);
  window.addEventListener("offline", cb);
  return () => {
    window.removeEventListener("online", cb);
    window.removeEventListener("offline", cb);
  };
}
function getOnlineSnapshot() {
  return navigator.onLine;
}
function getOnlineServerSnapshot() {
  return true;
}

interface DossierShellProps {
  project?: "football" | "health" | "shop" | "prices" | "crop";
  activeTab?: "overview" | "simulate" | "documentation";
  showModeBanner?: boolean;
  onModeResolved?: (mode: ApiMode) => void;
  children: React.ReactNode;
}

const PROJECT_LABELS = {
  football: { title: "FILE 01 / FOOTBALL", base: "/football" },
  health: { title: "FILE 02 / HEALTH", base: "/health" },
  shop: { title: "FILE 03 / SHOP", base: "/shop" },
  prices: { title: "FILE 04 / PRICES", base: "/prices" },
  crop: { title: "FILE 05 / CROP", base: "/crop" },
} as const;

export function DossierShell({
  project,
  activeTab,
  showModeBanner = false,
  onModeResolved,
  children,
}: DossierShellProps) {
  const [mode, setMode] = useState<ApiMode | null>(null);
  const online = useSyncExternalStore(
    subscribeOnline,
    getOnlineSnapshot,
    getOnlineServerSnapshot
  );
  const offline = !online;

  useEffect(() => {
    let active = true;
    checkApiMode().then((resolved) => {
      if (!active) return;
      setMode(resolved);
      onModeResolved?.(resolved);
    });

    return () => {
      active = false;
    };
  }, [onModeResolved]);

  const projMeta = project ? PROJECT_LABELS[project] : null;

  return (
    <div className="min-h-screen bg-desk text-paper px-3 py-3 md:py-6 flex flex-col items-center">
      {/* Top desk bar */}
      <header className="on-desk w-full max-w-[1040px] flex flex-wrap items-center justify-between gap-x-2 gap-y-0 pb-2 text-paper">
        <Link
          href="/"
          className="type-label-lg inline-flex items-center min-h-[44px] pr-2 hover:underline shrink-0"
        >
          GIDEON ML LAB
        </Link>
        <nav aria-label="Primary" className="flex flex-wrap items-center gap-x-3 md:gap-x-4 gap-y-0">
          <Link
            href="/football"
            className={`type-label-md inline-flex items-center min-h-[44px] hover:underline ${
              project === "football" ? "underline underline-offset-4" : ""
            }`}
          >
            01 FOOTBALL
          </Link>
          <Link
            href="/health"
            className={`type-label-md inline-flex items-center min-h-[44px] hover:underline ${
              project === "health" ? "underline underline-offset-4" : ""
            }`}
          >
            02 HEALTH
          </Link>
          <Link
            href="/shop"
            className={`type-label-md inline-flex items-center min-h-[44px] hover:underline ${
              project === "shop" ? "underline underline-offset-4" : ""
            }`}
          >
            03 SHOP
          </Link>
          <Link
            href="/prices"
            className={`type-label-md inline-flex items-center min-h-[44px] hover:underline ${
              project === "prices" ? "underline underline-offset-4" : ""
            }`}
          >
            04 PRICES
          </Link>
          <Link
            href="/crop"
            className={`type-label-md inline-flex items-center min-h-[44px] hover:underline ${
              project === "crop" ? "underline underline-offset-4" : ""
            }`}
          >
            05 CROP
          </Link>
        </nav>
      </header>

      {/* Flat paper dossier */}
      <main className="w-full max-w-[1040px] bg-paper text-ink border border-ink">
        {projMeta && (
          <div className="border-b border-ink px-3 md:px-6 pt-2">
            <div className="hidden md:flex flex-wrap items-baseline justify-between gap-2 pb-2">
              <p className="type-label-lg text-ink">{projMeta.title}</p>
              <p className="type-label-sm text-ink-muted">EVIDENCE DOSSIER</p>
            </div>
            <nav
              aria-label="Project tabs"
              className="flex flex-wrap gap-0 md:border-t border-ink -mx-3 md:-mx-6 -mt-2 md:mt-0"
            >
              {(
                [
                  { id: "overview", label: "Overview", href: projMeta.base },
                  { id: "simulate", label: "Simulate", href: `${projMeta.base}/simulate` },
                  {
                    id: "documentation",
                    label: "Documentation",
                    href: `${projMeta.base}/documentation`,
                  },
                ] as const
              ).map((tab) => {
                const isActive = activeTab === tab.id;
                return (
                  <Link
                    key={tab.id}
                    href={tab.href}
                    aria-current={isActive ? "page" : undefined}
                    className={`type-label-md min-h-[44px] px-3 md:px-4 inline-flex items-center border-r border-ink transition-colors ${
                      isActive
                        ? "bg-ink text-paper"
                        : "bg-paper text-ink hover:bg-ink/10"
                    }`}
                  >
                    {tab.label}
                  </Link>
                );
              })}
            </nav>
          </div>
        )}

        {/* Mode & offline banners */}
        {offline && (
          <div
            role="status"
            className="border-b border-ink px-3 md:px-6 py-2 bg-paper text-ink type-label-sm"
          >
            Offline. Challenge works from loaded data; live requests need a connection.
          </div>
        )}
        {showModeBanner && mode === "saved" && (
          <div
            role="status"
            className="border-b border-ink px-3 md:px-6 py-2 flex flex-wrap items-center justify-between gap-2 text-ink"
          >
            <span className="type-label-sm">
              Saved examples. Run locally for live models.
            </span>
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab#readme"
              target="_blank"
              rel="noreferrer"
              className="type-label-md underline min-h-[44px] inline-flex items-center"
            >
              Local setup steps
            </a>
          </div>
        )}
        {showModeBanner && mode === "unreachable" && (
          <div
            role="status"
            className="border-b border-ink px-3 md:px-6 py-2 flex flex-wrap items-center justify-between gap-2 text-ink"
          >
            <span className="type-label-sm">
              Local server not running. Showing saved examples.
            </span>
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab#readme"
              target="_blank"
              rel="noreferrer"
              className="type-label-md underline min-h-[44px] inline-flex items-center"
            >
              Start server steps
            </a>
          </div>
        )}

        <div className="p-3 md:p-6 dossier-enter">{children}</div>
      </main>

      {/* Footer on desk */}
      <footer className="on-desk w-full max-w-[1040px] pt-4 pb-2 flex flex-wrap items-center justify-between gap-3 text-paper/80 type-label-sm">
        <span>Gideon ML Lab</span>
        <div className="flex items-center gap-4">
          <a
            href="https://github.com/Gito125/Gideon_ML_Lab"
            target="_blank"
            rel="noreferrer"
            className="underline min-h-[44px] inline-flex items-center"
          >
            GitHub
          </a>
          <a
            href="https://iamgideon.dev"
            target="_blank"
            rel="noreferrer"
            className="underline min-h-[44px] inline-flex items-center"
          >
            iamgideon.dev
          </a>
        </div>
      </footer>
    </div>
  );
}
