import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { DossierShell } from "../../../components/DossierShell";
import { DocumentationGlossary } from "../../../components/GlossaryBlocks";
import { PricesCharts } from "../../../components/PricesCharts";
import { ModelLimitationsBlock, ResearchBriefCard } from "../../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../../lib/seo";
import type {
  PricesCrossPhaseChart,
  PricesHorizonDecayChart,
  PricesLearningCurveChart,
  PricesModelComparisonChart,
  PricesShockRegimesChart,
  PricesSummaryFile,
  PricesWhatIfShocksChart,
} from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Model Card & Charts - Food Price Forecaster",
  description:
    "Model card, 11-family MASE leaderboard, 1m/3m/6m horizon decay, Split-Conformal interval coverage, and honest limits for East African food price forecasting.",
  path: "/prices/documentation",
  ogSlug: "prices-documentation",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/prices", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function PricesDocumentationPage() {
  const summary = readJson<PricesSummaryFile>("summary.json");
  const modelComparison = readJson<PricesModelComparisonChart>("charts/model_comparison.json");
  const horizonDecay = readJson<PricesHorizonDecayChart>("charts/horizon_decay.json");
  const shockRegimes = readJson<PricesShockRegimesChart>("charts/shock_regimes.json");
  const crossPhase = readJson<PricesCrossPhaseChart>("charts/cross_phase.json");
  const learningCurve = readJson<PricesLearningCurveChart>("charts/learning_curve.json");
  const whatIfShocks = readJson<PricesWhatIfShocksChart>("charts/what_if_shocks.json");

  const ug = summary.datasets.uganda;
  const ea = summary.datasets.east_africa;

  return (
    <DossierShell project="prices" activeTab="documentation">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 04 / DOCUMENTATION</p>
          <h1 className="type-verdict text-ink">MODEL CARD, HORIZON DECAY AND LIMITS</h1>
          <p className="text-ink-muted">
            Generated from locked 2025-2026 test windows ({summary.meta.generated_at_utc.slice(0, 10)}
            , commit {summary.meta.git_commit}). Source pipeline lives in{" "}
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab/tree/main/04_AgriPrices"
              target="_blank"
              rel="noreferrer"
              className="underline text-ink"
            >
              04_AgriPrices
            </a>
            .
          </p>
        </section>

        <ResearchBriefCard research={summary.research} />

        {/* Model card */}
        <section className="space-y-3">
          <h2 className="type-label-lg text-ink">Model card</h2>
          <dl className="border border-ink divide-y divide-ink">
            {[
              [
                "Question answered",
                "Given a market's monthly price history, seasonal cycle, and spatial spreads up to month t, what will the staple commodity price and 80%/90% uncertainty band be at t+1, t+3, and t+6 months?",
              ],
              [
                "Data source, size & licence",
                "World Food Programme (WFP) Food Prices via Humanitarian Data Exchange (CC BY-IGO). Uganda scope: 43 markets, 339 series, 25,527 clean actual monthly rows. East Africa scope: Uganda, Kenya, Tanzania, Rwanda, Ethiopia (574 markets, 4,336 series, 359.5k raw quotes).",
              ],
              [
                "Target formulation",
                "Horizon log-return log(P_{t+h}) - log(P_t), reconstructed as P_t * exp(pred_return) so tree ensembles extrapolate cleanly above historical nominal price ceilings during inflation.",
              ],
              [
                "Features",
                "50 strictly causal temporal lags (1, 2, 3, 6, 12m), rolling volatility, Fourier annual/semi-annual harmonics, national dispersion, and regional cross-border USD spreads.",
              ],
              [
                "Split",
                `Expanding chronological walk-forward validation folds plus untouched 2025-2026 test window (Uganda test n=${ug.n_test.toLocaleString()}; East Africa test n=${ea.n_test.toLocaleString()}).`,
              ],
              [
                "Models compared",
                "11 families (20+ candidates): 4 naive/drift baselines, 3 per-series statistical models (Damped ETS, Theta, AR(3)-Diff), 4 linear/Huber models, KNN & LinearSVR, DecisionTree/RF/ExtraTrees, HistGBDT, XGBoost, LightGBM, Quantile GBDT, 2 MLPs, and 4 multi-family ensembles.",
              ],
              [
                "Champions & test MASE",
                `Uganda h=1m: ${ug.champion_name} (MASE ${ug.test_mase.toFixed(4)} vs SNaive ${ug.snaive_mase.toFixed(4)}, sMAPE ${ug.test_smape.toFixed(2)}%). East Africa h=1m: ${ea.champion_name} (MASE ${ea.test_mase.toFixed(4)} vs SNaive ${ea.snaive_mase.toFixed(4)}, sMAPE ${ea.test_smape.toFixed(2)}%, 80%/90% coverage ${ea.coverage_80_pct.toFixed(1)}%/${ea.coverage_90_pct.toFixed(1)}%).`,
              ],
              [
                "Must not be used for",
                "Speculative commodity trading or sole food-aid procurement decisions without local agronomic, weather, and border-policy intelligence.",
              ],
            ].map(([term, desc]) => (
              <div key={term} className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
                <dt className="type-label-md text-ink">{term}</dt>
                <dd className="text-ink">{desc}</dd>
              </div>
            ))}
          </dl>
        </section>

        <ModelLimitationsBlock limitations={summary.research.limitations} />

        {/* Decisions and reasons */}
        <section className="space-y-3 border-t border-ink pt-4">
          <h2 className="type-label-lg text-ink">Decisions and reasons</h2>
          <dl className="border border-ink divide-y divide-ink">
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why predict log-returns?</dt>
              <dd className="text-ink">
                Decision trees cannot predict values higher than the maximum raw price seen in
                training. Predicting log-returns makes series stationary across 5 currencies and
                tracks 2022-2026 inflation regimes cleanly.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why MASE as primary metric?</dt>
              <dd className="text-ink">
                Raw MAE mixes UGX (~3,000/kg) with KES (~110/kg) and ETB. MASE divides each series
                by its training-only 12-month seasonal-naive error so every market and currency is
                weighted fairly.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why Split-Conformal bands?</dt>
              <dd className="text-ink">
                Calibrating non-conformity quantiles on out-of-sample chronological validation
                residuals gives distribution-free 80% and 90% intervals without Gaussian noise
                assumptions.
              </dd>
            </div>
          </dl>
        </section>

        <DocumentationGlossary project="prices" />

        <PricesCharts
          modelComparison={modelComparison}
          horizonDecay={horizonDecay}
          shockRegimes={shockRegimes}
          crossPhase={crossPhase}
          learningCurve={learningCurve}
          whatIfShocks={whatIfShocks}
        />
      </div>
    </DossierShell>
  );
}
