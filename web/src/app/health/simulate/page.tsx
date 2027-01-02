import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { Suspense } from "react";
import { HealthSimulateClient } from "../../../components/HealthSimulateClient";
import { buildPageMetadata } from "../../../lib/seo";
import type { HealthExamplesFile, HealthSummaryFile } from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Simulate & Challenge - Cardiovascular Risk Screening",
  description:
    "Play You vs Model vs Reality on 70k clinical exam and 253k CDC survey test records, or explore non-additive cardiometabolic counterfactuals.",
  path: "/health/simulate",
  ogSlug: "health-simulate",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/health", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function HealthSimulatePage() {
  const summary = readJson<HealthSummaryFile>("summary.json");
  const examples = readJson<HealthExamplesFile>("examples.json");

  return (
    <Suspense fallback={null}>
      <HealthSimulateClient summary={summary} examples={examples} />
    </Suspense>
  );
}
