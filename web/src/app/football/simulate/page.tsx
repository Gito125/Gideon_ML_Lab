import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { Suspense } from "react";
import { FootballSimulateClient } from "../../../components/FootballSimulateClient";
import { buildPageMetadata } from "../../../lib/seo";
import type { FootballExamplesFile, FootballSummaryFile } from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Simulate & Challenge - Premier League Forecaster",
  description:
    "Play You vs Model vs Reality on locked 2025-26 Premier League fixtures, perturb pre-match Elo and form, or simulate a 10,000-run league table.",
  path: "/football/simulate",
  ogSlug: "football-simulate",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/football", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function FootballSimulatePage() {
  const summary = readJson<FootballSummaryFile>("summary.json");
  const examples = readJson<FootballExamplesFile>("examples.json");

  return (
    <Suspense fallback={null}>
      <FootballSimulateClient summary={summary} examples={examples} />
    </Suspense>
  );
}
