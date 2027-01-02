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
  football: {
    code: "01",
    short: "01 FOOTBALL",
    drawerLabel: "PREMIER LEAGUE",
    title: "FILE 01 / FOOTBALL",
    base: "/football",
  },
  health: {
    code: "02",
    short: "02 HEALTH",
    drawerLabel: "CARDIOVASCULAR",
    title: "FILE 02 / HEALTH",
    base: "/health",
  },
  shop: {
    code: "03",
    short: "03 SHOP",
    drawerLabel: "E-COMMERCE LTR",
    title: "FILE 03 / SHOP",
    base: "/shop",
  },
  prices: {
    code: "04",
    short: "04 PRICES",
    drawerLabel: "AGRI PRICES",
    title: "FILE 04 / PRICES",
    base: "/prices",
  },
  crop: {
    code: "05",
    short: "05 CROP",
    drawerLabel: "CASSAVA VISION",
    title: "FILE 05 / CROP",
    base: "/crop",
  },
} as const;

const PROJECT_KEYS = ["football", "health", "shop", "prices", "crop"] as const;

export function DossierShell({
  project,
  activeTab,
  showModeBanner = false,
  onModeResolved,
  children,
}: DossierShellProps) {
  const [mode, setMode] = useState<ApiMode | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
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

  useEffect(() => {
    if (!mobileMenuOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setMobileMenuOpen(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileMenuOpen]);

  const projMeta = project ? PROJECT_LABELS[project] : null;

  return (
    <div className="min-h-screen bg-desk text-paper px-3 py-3 md:py-6 flex flex-col items-center">
      {/* Top desk bar */}
      <header className="on-desk w-full max-w-[1040px] pb-2.5 text-paper">
        <div className="flex items-center justify-between gap-2">
          <Link
            href="/"
            onClick={() => setMobileMenuOpen(false)}
            className="type-label-lg inline-flex items-center min-h-[44px] pr-2 hover:underline shrink-0"
          >
            GIDEON ML LAB
          </Link>

          {/* Mobile single-button file switcher trigger */}
          <button
            type="button"
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-case-drawer"
            onClick={() => setMobileMenuOpen((open) => !open)}
            className={`md:hidden min-h-[44px] px-3 border type-label-sm inline-flex items-center gap-2 cursor-pointer ${
              mobileMenuOpen
                ? "bg-paper text-ink border-paper"
                : "bg-desk text-paper border-paper/60 hover:border-paper"
            }`}
          >
            <span>{projMeta ? projMeta.short : "FILES 01-05"}</span>
            <span aria-hidden="true" className="type-label-md">
              {mobileMenuOpen ? "[-]" : "[+]"}
            </span>
          </button>

          {/* Desktop inline navigation */}
          <nav aria-label="Primary" className="hidden md:flex items-center gap-x-4">
            {PROJECT_KEYS.map((key) => {
              const item = PROJECT_LABELS[key];
              const isCurrent = project === key;
              return (
                <Link
                  key={key}
                  href={item.base}
                  aria-current={isCurrent ? "page" : undefined}
                  className={`type-label-md inline-flex items-center min-h-[44px] px-2 transition-colors ${
                    isCurrent
                      ? "bg-paper text-ink"
                      : "text-paper hover:underline underline-offset-4"
                  }`}
                >
                  {item.short}
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Mobile ruled case-file drawer */}
        {mobileMenuOpen && (
          <nav
            id="mobile-case-drawer"
            aria-label="Mobile case files"
            className="md:hidden mt-2 border border-paper/50 bg-desk divide-y divide-paper/25"
          >
            <Link
              href="/"
              onClick={() => setMobileMenuOpen(false)}
              aria-current={!project ? "page" : undefined}
              className={`min-h-[44px] px-3 flex items-center justify-between type-label-sm ${
                !project ? "bg-paper text-ink" : "text-paper hover:bg-paper/10"
              }`}
            >
              <span>ALL CASES / DOSSIER COVER</span>
              <span className="type-label-sm">{!project ? "OPEN" : "->"}</span>
            </Link>
            {PROJECT_KEYS.map((key) => {
              const item = PROJECT_LABELS[key];
              const isCurrent = project === key;
              return (
                <Link
                  key={key}
                  href={item.base}
                  onClick={() => setMobileMenuOpen(false)}
                  aria-current={isCurrent ? "page" : undefined}
                  className={`min-h-[44px] px-3 flex items-center justify-between gap-2 type-label-sm ${
                    isCurrent ? "bg-paper text-ink" : "text-paper hover:bg-paper/10"
                  }`}
                >
                  <span className="inline-flex items-center gap-2.5">
                    <span
                      className={`px-1.5 py-0.5 border text-[11px] font-bold ${
                        isCurrent ? "border-ink bg-ink text-paper" : "border-paper/50 text-paper"
                      }`}
                    >
                      {item.code}
                    </span>
                    <span className="type-label-md">{item.drawerLabel}</span>
                  </span>
                  <span className="type-label-sm">{isCurrent ? "OPEN" : "->"}</span>
                </Link>
              );
            })}
          </nav>
        )}
      </header>

      {/* Flat paper dossier */}
      <main className="w-full max-w-[1040px] bg-paper text-ink border border-ink">
        {projMeta && (
          <div className="border-b border-ink px-3 md:px-6 pt-0 md:pt-2">
            <div className="hidden md:flex flex-wrap items-baseline justify-between gap-2 pb-2">
              <p className="type-label-lg text-ink">{projMeta.title}</p>
              <p className="type-label-sm text-ink-muted">EVIDENCE DOSSIER</p>
            </div>
            <nav
              aria-label="Project tabs"
              className="grid grid-cols-3 md:flex md:flex-wrap gap-0 md:border-t border-ink -mx-3 md:-mx-6"
            >
              {(
                [
                  { id: "overview", label: "Overview", shortLabel: "Overview", href: projMeta.base },
                  {
                    id: "simulate",
                    label: "Simulate",
                    shortLabel: "Simulate",
                    href: `${projMeta.base}/simulate`,
                  },
                  {
                    id: "documentation",
                    label: "Documentation",
                    shortLabel: "Docs",
                    href: `${projMeta.base}/documentation`,
                  },
                ] as const
              ).map((tab, idx) => {
                const isActive = activeTab === tab.id;
                return (
                  <Link
                    key={tab.id}
                    href={tab.href}
                    aria-current={isActive ? "page" : undefined}
                    className={`type-label-md min-h-[44px] px-2 md:px-4 inline-flex items-center justify-center md:justify-start transition-colors ${
                      idx < 2 ? "border-r border-ink" : "md:border-r md:border-ink"
                    } ${
                      isActive
                        ? "bg-ink text-paper"
                        : "bg-paper text-ink hover:bg-ink/10"
                    }`}
                  >
                    <span className="sm:hidden">{tab.shortLabel}</span>
                    <span className="hidden sm:inline">{tab.label}</span>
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
        </div>
      </footer>
    </div>
  );
}
