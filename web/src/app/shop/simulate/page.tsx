import fs from "node:fs";
import path from "node:path";
import { Suspense } from "react";
import { ShopSimulateClient } from "../../../components/ShopSimulateClient";
import type { ShopExamplesFile, ShopSummaryFile } from "../../../lib/types";

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/shop", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function ShopSimulatePage() {
  const summary = readJson<ShopSummaryFile>("summary.json");
  const examples = readJson<ShopExamplesFile>("examples.json");

  return (
    <Suspense fallback={null}>
      <ShopSimulateClient summary={summary} examples={examples} />
    </Suspense>
  );
}
