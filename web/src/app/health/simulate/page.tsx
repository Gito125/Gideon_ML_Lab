import fs from "node:fs";
import path from "node:path";
import { Suspense } from "react";
import { HealthSimulateClient } from "../../../components/HealthSimulateClient";
import type { HealthExamplesFile, HealthSummaryFile } from "../../../lib/types";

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
