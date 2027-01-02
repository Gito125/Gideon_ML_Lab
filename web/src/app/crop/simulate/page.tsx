import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { Suspense } from "react";
import { CropSimulateClient } from "../../../components/CropSimulateClient";
import { buildPageMetadata } from "../../../lib/seo";
import type { CropExamplesFile, CropSummaryFile } from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Simulate & Challenge - Cassava Disease Diagnostics",
  description:
    "Play You vs Model vs Reality on real Ugandan cassava leaf and root field photos, inspect Grad-CAM heatmaps, and stress-test ONNX CPU models under glare, shadow, blur, and 2G compression.",
  path: "/crop/simulate",
  ogSlug: "crop-simulate",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/crop", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function CropSimulatePage() {
  const summary = readJson<CropSummaryFile>("summary.json");
  const examples = readJson<CropExamplesFile>("examples.json");

  return (
    <Suspense fallback={null}>
      <CropSimulateClient summary={summary} examples={examples} />
    </Suspense>
  );
}
