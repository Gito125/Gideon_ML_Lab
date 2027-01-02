import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { DossierShell } from "../../../components/DossierShell";
import { DocumentationGlossary } from "../../../components/GlossaryBlocks";
import { ModelLimitationsBlock, ResearchBriefCard } from "../../../components/ResearchBriefBlock";
import { ShopCharts } from "../../../components/ShopCharts";
import { buildPageMetadata } from "../../../lib/seo";

export const metadata: Metadata = buildPageMetadata({
  title: "Model Card & Bias Audit - E-Commerce Product Ranking",
  description:
    "Model card, out-of-time 82/18 learning-to-rank split, cold-start and popularity-bias Gini audits, 4-item softmax calibration, and honest limits.",
  path: "/shop/documentation",
  ogSlug: "shop-documentation",
});
import type {
  ShopColdStartChart,
  ShopCoverageChart,
  ShopDiscoveryVsRepeatChart,
  ShopLearningCurveChart,
  ShopNdcgChart,
  ShopPopularityBiasChart,
  ShopSummaryFile,
} from "../../../lib/types";

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/shop", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function ShopDocumentationPage() {
  const summary = readJson<ShopSummaryFile>("summary.json");
  const ndcg = readJson<ShopNdcgChart>("charts/ndcg_vs_baselines.json");
  const coverage = readJson<ShopCoverageChart>("charts/accuracy_vs_coverage.json");
  const coldStart = readJson<ShopColdStartChart>("charts/cold_start.json");
  const popularityBias = readJson<ShopPopularityBiasChart>("charts/popularity_bias.json");
  const learningCurve = readJson<ShopLearningCurveChart>("charts/learning_curve.json");
  const discoveryVsRepeat = readJson<ShopDiscoveryVsRepeatChart>("charts/discovery_vs_repeat.json");

  const r = summary.datasets.retail;
  const b = summary.datasets.beauty;
  const a = summary.datasets.appliances;

  return (
    <DossierShell project="shop" activeTab="documentation">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 03 / DOCUMENTATION</p>
          <h1 className="type-verdict text-ink">MODEL CARD, CALIBRATION AND BIAS</h1>
          <p className="text-ink-muted">
            Generated from locked temporal test splits ({summary.meta.generated_at_utc.slice(0, 10)}
            , commit {summary.meta.git_commit}). Additional figures live in{" "}
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab/tree/main/03_ShopML"
              target="_blank"
              rel="noreferrer"
              className="underline text-ink"
            >
              03_ShopML
            </a>
            .
          </p>
        </section>

        {/* Research brief */}
        <ResearchBriefCard research={summary.research} />

        {/* Model card */}
        <section className="space-y-3">
          <h2 className="type-label-lg text-ink">Model card</h2>
          <dl className="border border-ink divide-y divide-ink">
            {[
              [
                "Question answered",
                "Given a shopper's past interactions (or a live shopping cart), which new products from the catalogue should be ranked in the top 10?",
              ],
              [
                "Data sources, size & licences",
                "Online retail: UCI Online Retail II (1.07M rows, CC BY 4.0). Beauty: UCSD Amazon Reviews 2023 All_Beauty (701k rows, academic research). Appliances: UCSD Amazon Reviews 2023 Appliances 2019-2023 (2.13M rows, academic research). No user IDs or review text are published.",
              ],
              [
                "Target",
                "New-item discovery: future test-window purchases excluding items already in the shopper's history (repeat-inclusive NDCG@10 tracked alongside).",
              ],
              [
                "Split",
                "Strict chronological Train / Validation / Locked Test split. Stage-2 XGBRanker trains on an internal 82/18 chronological Train_Base -> Train_LTR split to avoid memorization leakage.",
              ],
              [
                "Champion",
                "Two-Stage XGBoost Hybrid LTR across all three marketplaces (Stage-1 union shortlist of 100 items with 12 reserved content slots; Stage-2 XGBRanker on 24 features).",
              ],
              [
                "Locked test metrics",
                `Online retail NDCG@10 ${r.test_ndcg_at_10.toFixed(4)} (Cov ${(r.test_coverage_at_10 * 100).toFixed(1)}%) | Beauty ${b.test_ndcg_at_10.toFixed(4)} (Cov ${(b.test_coverage_at_10 * 100).toFixed(1)}%) | Appliances ${a.test_ndcg_at_10.toFixed(4)} (Cov ${(a.test_coverage_at_10 * 100).toFixed(1)}%).`,
              ],
              [
                "Limits & must not be used for",
                "Offline Top-K ranking measures historical alignment only; it does not substitute for live online A/B tests or guarantee conversion lift.",
              ],
            ].map(([term, desc]) => (
              <div key={term} className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
                <dt className="type-label-md text-ink">{term}</dt>
                <dd className="text-ink">{desc}</dd>
              </div>
            ))}
          </dl>
        </section>

        {/* Model limitations */}
        <ModelLimitationsBlock limitations={summary.research.limitations} />

        {/* Calibration decision recorded + weak spots */}
        <section className="space-y-2 border border-ink p-3">
          <h2 className="type-label-lg text-ink">Weak spots &amp; calibration decision</h2>
          <ul className="list-disc pl-5 space-y-1.5 text-ink">
            <li>
              <strong>Lead with absolute NDCG@10, not percent lifts:</strong> On Beauty, the global
              popularity baseline is near zero ({b.popularity_ndcg_at_10.toFixed(4)}), so relative
              percentage lifts mislead. Always read absolute NDCG@10 alongside the named baseline.
            </li>
            <li>
              <strong>4-item Challenge calibration decision (fitted on validation only):</strong>{" "}
              Because the ranker adds a +10.0 offset to items inside its Stage-1 Top-100 shortlist,
              we tested softmax temperature calibration on validation 4-item sets drawn with the
              exact popularity-weighted decoy rule:
              <ul className="list-disc pl-5 mt-1 space-y-1">
                <li>
                  <strong>Online retail:</strong> {r.calibration.note}
                </li>
                <li>
                  <strong>Beauty:</strong> {b.calibration.note}
                </li>
                <li>
                  <strong>Appliances:</strong> {a.calibration.note}
                </li>
              </ul>
            </li>
            <li>
              <strong>No per-item text explanations shown:</strong> The project&apos;s report card
              produced the same reason string for all six recommended items, so Simulate shows rank,
              category, price and ranker score without repetitive explanations.
            </li>
          </ul>
        </section>

        {/* Decisions and reasons */}
        <section className="space-y-3 border-t border-ink pt-4">
          <h2 className="type-label-lg text-ink">Decisions and reasons</h2>
          <dl className="border border-ink divide-y divide-ink">
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why out-of-time 82/18 LTR?</dt>
              <dd className="text-ink">
                Training Stage-2 XGBRanker on Stage-1 scores from the same history memorizes
                collaborative scores. Splitting Train chronologically prevents in-sample bias while
                keeping Validation strictly for model selection.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why 12 reserved content slots?</dt>
              <dd className="text-ink">
                Pure collaborative retrievers ignore zero-history cold items. Reserving 12 of the
                100 Stage-1 shortlist seats for content retrieval ensures cold items can reach the
                Stage-2 ranker.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why 100 Stage-1 candidates?</dt>
              <dd className="text-ink">
                TODO(Gideon): confirm interview reason for fixing candidate pool size at 100 rather
                than 50 or 200.
              </dd>
            </div>
          </dl>
        </section>

        <DocumentationGlossary project="shop" />

        <ShopCharts
          ndcg={ndcg}
          coverage={coverage}
          coldStart={coldStart}
          popularityBias={popularityBias}
          learningCurve={learningCurve}
          discoveryVsRepeat={discoveryVsRepeat}
        />
      </div>
    </DossierShell>
  );
}
