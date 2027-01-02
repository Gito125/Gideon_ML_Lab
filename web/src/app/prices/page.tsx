import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { DossierShell } from "../../components/DossierShell";
import { ResearchBriefCard } from "../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../lib/seo";
import type { PricesSummaryFile } from "../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "East African Food Price Forecaster",
  description:
    "Multi-series food commodity price forecasting with Split-Conformal 80% and 90% intervals across 43 Ugandan and 574 East African markets.",
  path: "/prices",
  ogSlug: "prices-overview",
});

function readSummary(): PricesSummaryFile {
  const p = path.join(process.cwd(), "public/data/prices/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as PricesSummaryFile;
}

export default function PricesOverviewPage() {
  const data = readSummary();
  const ug = data.datasets.uganda;
  const ea = data.datasets.east_africa;

  return (
    <DossierShell project="prices" activeTab="overview">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 04 / OVERVIEW</p>
          <h1 className="type-team text-ink">AGRICULTURAL PRICE FORECASTER</h1>
          <p className="max-w-[68ch] text-ink">
            Forecast monthly staple food commodity prices at 1-, 3-, and 6-month horizons with
            Split-Conformal 80% and 90% price intervals across 43 Ugandan markets and 574 cross-border
            East African markets (WFP Humanitarian Data Exchange).
          </p>
        </section>

        {/* Two market scopes side by side */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-ink p-4 space-y-1.5">
            <p className="type-label-sm text-ink-muted">
              UGANDA MARKETS (43 MARKETS | {ug.n_series} SERIES | H=1M TEST)
            </p>
            <p className="type-stat text-ink">
              MASE {ug.test_mase.toFixed(4)} (+{ug.gain_vs_snaive_pct.toFixed(1)}% vs SNaive)
            </p>
            <p className="type-label-md text-ink">
              sMAPE {ug.test_smape.toFixed(2)}% | 80% band cov {ug.coverage_80_pct.toFixed(1)}% |
              Dir {ug.directional_acc_pct.toFixed(1)}%
            </p>
            <p className="text-ink-muted">
              {ug.champion_name} vs Seasonal Naive {ug.snaive_mase.toFixed(4)} &amp; Theta{" "}
              {ug.best_stat.mase.toFixed(4)}.
            </p>
          </div>

          <div className="border border-ink p-4 space-y-1.5">
            <p className="type-label-sm text-ink-muted">
              EAST AFRICA (5 COUNTRIES | 574 MARKETS | {ea.n_series.toLocaleString()} SERIES)
            </p>
            <p className="type-stat text-ink">
              MASE {ea.test_mase.toFixed(4)} (+{ea.gain_vs_snaive_pct.toFixed(1)}% vs SNaive)
            </p>
            <p className="type-label-md text-ink">
              sMAPE {ea.test_smape.toFixed(2)}% | 80% band cov {ea.coverage_80_pct.toFixed(1)}% |
              90% cov {ea.coverage_90_pct.toFixed(1)}%
            </p>
            <p className="text-ink-muted">
              {ea.champion_name} vs Seasonal Naive {ea.snaive_mase.toFixed(4)} &amp; AR(3)-Diff{" "}
              {ea.best_stat.mase.toFixed(4)}.
            </p>
          </div>
        </section>

        {/* Research brief */}
        <ResearchBriefCard research={data.research} />

        {/* Data & Architecture summary */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-6 border-t border-ink pt-4">
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">The data</h2>
            <p className="text-ink">
              359,542 raw WFP food price quotes across Uganda, Kenya, Tanzania, Rwanda, and Ethiopia
              (2000-2026, CC BY-IGO), cleaned to direct actual observations with standardized units
              and currencies. Evaluated via chronological walk-forward folds and an untouched
              2025-2026 test window ({ug.n_test.toLocaleString()} Uganda test rows;{" "}
              {ea.n_test.toLocaleString()} East Africa test rows).
            </p>
          </div>
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">What was built</h2>
            <p className="text-ink">
              50 strictly causal temporal, Fourier-seasonal, and cross-border USD spread features
              predicting horizon log-returns (so tree models extrapolate cleanly under food
              inflation), benchmarked across 11 model families (20+ candidates) and wrapped in
              validation-calibrated Split-Conformal prediction bands.
            </p>
          </div>
        </section>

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
            href="/prices/simulate?mode=challenge"
            className="min-h-[44px] px-5 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
          >
            Challenge the model
          </Link>
          <Link
            href="/prices/simulate"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Open Simulate
          </Link>
          <Link
            href="/prices/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Read documentation
          </Link>
        </section>
      </div>
    </DossierShell>
  );
}
