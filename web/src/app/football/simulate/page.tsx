import fs from "node:fs";
import path from "node:path";
import { Suspense } from "react";
import { FootballSimulateClient } from "../../../components/FootballSimulateClient";
import type { FootballExamplesFile, FootballSummaryFile } from "../../../lib/types";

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
