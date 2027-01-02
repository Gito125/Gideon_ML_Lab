import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { Suspense } from "react";
import { ShopSimulateClient } from "../../../components/ShopSimulateClient";
import { buildPageMetadata } from "../../../lib/seo";
import type { ShopExamplesFile, ShopSummaryFile } from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Simulate & Challenge - E-Commerce Product Ranking",
  description:
    "Play the 4-item next-purchase Challenge against the Two-Stage XGBoost Hybrid ranker or build custom shopping carts live.",
  path: "/shop/simulate",
  ogSlug: "shop-simulate",
});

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
