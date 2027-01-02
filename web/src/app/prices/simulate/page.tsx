import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { Suspense } from "react";
import { PricesSimulateClient } from "../../../components/PricesSimulateClient";
import { buildPageMetadata } from "../../../lib/seo";
import type { PricesExamplesFile, PricesSummaryFile } from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Simulate & Challenge - Food Price Forecaster",
  description:
    "Play You vs Model vs Reality on real 2025-2026 East African market price windows or simulate 1m, 3m, and 6m supply and FX shocks.",
  path: "/prices/simulate",
  ogSlug: "prices-simulate",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/prices", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function PricesSimulatePage() {
  const summary = readJson<PricesSummaryFile>("summary.json");
  const examples = readJson<PricesExamplesFile>("examples.json");

  return (
    <Suspense fallback={null}>
      <PricesSimulateClient summary={summary} examples={examples} />
    </Suspense>
  );
}
