import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { DossierShell } from "../../components/DossierShell";
import { ResearchBriefCard } from "../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../lib/seo";
import type { ShopSummaryFile } from "../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "E-Commerce Product Ranking",
  description:
    "Two-stage XGBoost hybrid learning-to-rank recommender across Online Retail (1.07M), Beauty (701k), and Appliances (2.13M) catalogues.",
  path: "/shop",
  ogSlug: "shop-overview",
});

function readSummary(): ShopSummaryFile {
  const p = path.join(process.cwd(), "public/data/shop/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as ShopSummaryFile;
}

export default function ShopOverviewPage() {
  const data = readSummary();
  const r = data.datasets.retail;
  const b = data.datasets.beauty;
  const a = data.datasets.appliances;

  return (
    <DossierShell project="shop" activeTab="overview">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 03 / OVERVIEW</p>
          <h1 className="type-team text-ink">E-COMMERCE PRODUCT RANKING</h1>
          <p className="max-w-[68ch] text-ink">
            Two-stage hybrid recommender combining collaborative filtering, basket co-occurrence,
            content embeddings and an out-of-time XGBoost ranker to surface new products a shopper
            will buy next across three distinct marketplaces.
          </p>
        </section>

        {/* Three marketplaces with absolute NDCG@10 and named baselines */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {[r, b, a].map((d) => (
            <div key={d.dataset} className="border border-ink p-3 space-y-1">
              <p className="type-label-sm text-ink-muted">
                {d.label.toUpperCase()} ({d.n_catalog_items.toLocaleString()} ITEMS)
              </p>
              <p className="type-stat text-ink">NDCG@10 {d.test_ndcg_at_10.toFixed(4)}</p>
              <p className="type-label-md text-ink">
                Coverage@10 {(d.test_coverage_at_10 * 100).toFixed(1)}%
              </p>
              <p className="text-ink-muted">
                vs Global popularity {d.popularity_ndcg_at_10.toFixed(4)} | Best pure (
                {d.best_pure_name}) {d.best_pure_ndcg_at_10.toFixed(4)}
              </p>
            </div>
          ))}
        </section>

        <ResearchBriefCard research={data.research} />

        {/* Pipeline */}
        <section className="border-t border-ink pt-4 space-y-3">
          <h2 className="type-label-lg text-ink">Pipeline</h2>
          <ol className="grid grid-cols-1 md:grid-cols-7 gap-2">
            {data.pipeline_steps.map((step, idx) => (
              <li
                key={step.id}
                className="border border-ink p-2.5 flex flex-col justify-between gap-2 bg-paper"
              >
                <div className="flex items-center justify-between gap-1 border-b border-ink/40 pb-1">
                  <span className="type-label-sm text-ink-muted">{step.id}</span>
                  {idx < data.pipeline_steps.length - 1 && (
                    <span className="type-label-sm text-ink" aria-hidden="true">
                      -&gt;
                    </span>
                  )}
                </div>
                <p className="type-label-md text-ink">{step.label}</p>
                <p className="text-ink-muted">{step.detail}</p>
              </li>
            ))}
          </ol>
        </section>

        {/* Actions */}
        <section className="border-t border-ink pt-4 flex flex-wrap gap-3">
          <Link
            href="/shop/simulate?mode=challenge"
            className="min-h-[44px] px-5 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
          >
            Challenge the model
          </Link>
          <Link
            href="/shop/simulate"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Open Simulate
          </Link>
          <Link
            href="/shop/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Read documentation
          </Link>
        </section>
      </div>
    </DossierShell>
  );
}
