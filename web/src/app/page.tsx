import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { DossierShell } from "../components/DossierShell";
import { DotField } from "../components/DotField";
import { buildPageMetadata } from "../lib/seo";
import type {
  CropSummaryFile,
  FootballSummaryFile,
  HealthSummaryFile,
  PricesSummaryFile,
  ShopSummaryFile,
} from "../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Gideon ML Lab - You vs Model vs Reality",
  description:
    "Five finished machine learning projects as an interactive Evidence File: play against the models on held-out test records across Football, Cardiovascular Health, E-Commerce Ranking, East African Food Prices, and Cassava Vision Diagnostics.",
  path: "/",
  ogSlug: "home",
});

function readJson<T>(relPath: string): T {
  const p = path.join(process.cwd(), "public/data", relPath);
  return JSON.parse(fs.readFileSync(p, "utf-8")) as T;
}

export default function HomePage() {
  const fb = readJson<FootballSummaryFile>("football/summary.json");
  const hl = readJson<HealthSummaryFile>("health/summary.json");
  const sh = readJson<ShopSummaryFile>("shop/summary.json");
  const pr = readJson<PricesSummaryFile>("prices/summary.json");
  const cr = readJson<CropSummaryFile>("crop/summary.json");

  return (
    <DossierShell>
      <div className="space-y-6">
        {/* Dossier Cover Masthead */}
        <section className="border-b-2 border-ink pb-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-2">
            <span className="type-label-sm text-ink-muted">
              EVIDENCE DOSSIER / FIVE LOCKED-TEST ML BENCHMARKS
            </span>
            <span className="type-label-sm text-ink">YOU VS MODEL VS REALITY</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-[1.2fr_0.8fr] gap-4 items-end">
            <div className="space-y-2">
              <h1 className="type-team text-ink">GIDEON ML LAB</h1>
              <p className="max-w-[58ch] text-ink">
                Play against five trained machine learning models on real held-out test records,
                then inspect the chronological splits, baselines, calibration curves, and honest
                limits.
              </p>
            </div>
            <div className="border border-ink p-3 bg-paper space-y-1.5">
              <p className="type-label-sm text-ink-muted">60-SECOND TEST</p>
              <p className="type-label-md text-ink">
                1. Seal your call <br />
                2. Tear the tape <br />
                3. Audit the math
              </p>
              <div className="pt-1">
                <Link
                  href="/football/simulate?mode=challenge"
                  className="w-full min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
                >
                  Start a 5-round challenge
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* Case 01: Football */}
        <article className="case-entry border border-ink p-4 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-5 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">CASE 01</span>
                <span className="type-label-lg text-ink">PREMIER LEAGUE FORECASTER</span>
              </div>
              <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                PROBABILISTIC FORECAST
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Predict pre-match Home, Draw and Away probabilities and project a 380-match season
              table across {fb.headline.n_total_matches.toLocaleString()} matches (20 seasons)
              using only facts known before kick-off.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">CHAMPION (LOCKED 2025-26 TEST)</p>
                <p className="type-stat text-ink">
                  Log loss {fb.headline.test_log_loss.toFixed(4)} | Brier{" "}
                  {fb.headline.test_brier.toFixed(4)}
                </p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">COMPARED TO</p>
                <p className="type-label-md text-ink">
                  Bookmakers {fb.headline.bookmaker.test_log_loss.toFixed(4)} | Prior floor{" "}
                  {fb.headline.prior_floor.test_log_loss.toFixed(4)}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2.5 pt-1">
              <Link
                href="/football/simulate?mode=challenge"
                className="min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
              >
                Play a round
              </Link>
              <Link
                href="/football"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Open file
              </Link>
              <Link
                href="/football/simulate"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Simulate
              </Link>
              <Link
                href="/football/documentation"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Docs
              </Link>
            </div>
          </div>

          <div className="border border-ink p-3 bg-paper self-start">
            <p className="type-label-sm text-ink-muted pb-2">100-MATCH SPLIT</p>
            <DotField
              compact
              segments={[
                { key: "H", label: "H", prob: 0.48, token: "home" },
                { key: "D", label: "D", prob: 0.27, token: "draw" },
                { key: "A", label: "A", prob: 0.25, token: "away" },
              ]}
            />
          </div>
        </article>

        {/* Case 02: HealthML */}
        <article className="case-entry border border-ink p-4 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-5 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">CASE 02</span>
                <span className="type-label-lg text-ink">CARDIOVASCULAR RISK SCREENING</span>
              </div>
              <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                CLINICAL SCREENING
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Estimate calibrated binary heart-disease probability across 70k clinical exam and
              253k CDC survey cohorts, tune ~90% sensitivity cutoffs, and audit subgroup fairness.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">CLINIC EXAM (70K TEST)</p>
                <p className="type-stat text-ink">
                  ROC-AUC {hl.datasets.clinic.test_roc_auc.toFixed(4)} | Brier{" "}
                  {hl.datasets.clinic.test_brier.toFixed(4)}
                </p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">HEALTH SURVEY (253K TEST)</p>
                <p className="type-stat text-ink">
                  ROC-AUC {hl.datasets.survey.test_roc_auc.toFixed(4)} | Brier{" "}
                  {hl.datasets.survey.test_brier.toFixed(4)}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2.5 pt-1">
              <Link
                href="/health/simulate?mode=challenge"
                className="min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
              >
                Play a round
              </Link>
              <Link
                href="/health"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Open file
              </Link>
              <Link
                href="/health/simulate"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Simulate
              </Link>
              <Link
                href="/health/documentation"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Docs
              </Link>
            </div>
          </div>

          <div className="border border-ink p-3 bg-paper w-full md:w-[164px] space-y-2">
            <p className="type-label-sm text-ink-muted">1-99 SLIDER</p>
            <div className="relative h-6 flex items-center" aria-hidden="true">
              <div className="w-full h-1 bg-ink" />
              <div className="absolute left-[38%] w-3 h-5 bg-paper border-2 border-ink" />
            </div>
            <p className="type-label-sm text-ink">38 of 100 patients</p>
          </div>
        </article>

        {/* Case 03: ShopML */}
        <article className="case-entry border border-ink p-4 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-5 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">CASE 03</span>
                <span className="type-label-lg text-ink">E-COMMERCE PRODUCT RANKING</span>
              </div>
              <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                LEARNING-TO-RANK
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Two-stage collaborative, content and XGBoost learning-to-rank hybrid predicting new
              products a shopper buys next across Retail (1.07M), Beauty (701k) and Appliances
              (2.13M).
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">ONLINE RETAIL (DISCOVERY TEST)</p>
                <p className="type-stat text-ink">
                  NDCG@10 {sh.datasets.retail.test_ndcg_at_10.toFixed(4)}
                </p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">COMPARED TO</p>
                <p className="type-label-md text-ink">
                  Popularity {sh.datasets.retail.popularity_ndcg_at_10.toFixed(4)} | Best pure CF{" "}
                  {sh.datasets.retail.best_pure_ndcg_at_10.toFixed(4)}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2.5 pt-1">
              <Link
                href="/shop/simulate?mode=challenge"
                className="min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
              >
                Play a round
              </Link>
              <Link
                href="/shop"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Open file
              </Link>
              <Link
                href="/shop/simulate"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Simulate
              </Link>
              <Link
                href="/shop/documentation"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Docs
              </Link>
            </div>
          </div>

          <div
            className="border border-ink p-3 bg-paper w-full md:w-[164px] space-y-1.5"
            aria-hidden="true"
          >
            <p className="type-label-sm text-ink-muted">4-ITEM PICK</p>
            <div className="grid grid-cols-2 gap-1.5">
              <div className="border border-ink p-1.5 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 bg-home border border-ink inline-block" />
                <span className="type-label-md">A</span>
              </div>
              <div className="border border-ink p-1.5 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 bg-draw border border-ink inline-block" />
                <span className="type-label-md">B</span>
              </div>
              <div className="border border-ink p-1.5 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 bg-away border border-ink inline-block" />
                <span className="type-label-md">C</span>
              </div>
              <div className="border border-ink p-1.5 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 bg-item-d border border-ink inline-block" />
                <span className="type-label-md">D</span>
              </div>
            </div>
          </div>
        </article>

        {/* Case 04: AgriPrices */}
        <article className="case-entry border border-ink p-4 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-5 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">CASE 04</span>
                <span className="type-label-lg text-ink">AGRICULTURAL PRICE FORECASTER</span>
              </div>
              <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                TIME-SERIES FORECASTING
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Forecast monthly staple food prices at 1-, 3-, and 6-month horizons with
              Split-Conformal 80% and 90% intervals across 43 Ugandan and 574 East African markets
              (359.5k WFP quotes).
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">UGANDA &amp; EAST AFRICA (H=1M TEST)</p>
                <p className="type-stat text-ink">
                  MASE {pr.datasets.uganda.test_mase.toFixed(4)} |{" "}
                  {pr.datasets.east_africa.test_mase.toFixed(4)}
                </p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">COMPARED TO SEASONAL NAIVE</p>
                <p className="type-label-md text-ink">
                  +{pr.datasets.uganda.gain_vs_snaive_pct.toFixed(1)}% (1.1635) | +
                  {pr.datasets.east_africa.gain_vs_snaive_pct.toFixed(1)}% (3.4535)
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2.5 pt-1">
              <Link
                href="/prices/simulate?mode=challenge"
                className="min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
              >
                Play a round
              </Link>
              <Link
                href="/prices"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Open file
              </Link>
              <Link
                href="/prices/simulate"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Simulate
              </Link>
              <Link
                href="/prices/documentation"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Docs
              </Link>
            </div>
          </div>

          <div
            className="border border-ink p-3 bg-paper w-full md:w-[164px] space-y-1.5"
            aria-hidden="true"
          >
            <p className="type-label-sm text-ink-muted">80% PRICE BAND</p>
            <svg viewBox="0 0 132 56" className="w-full h-auto border border-ink bg-paper">
              <polyline
                fill="none"
                stroke="var(--color-ink)"
                strokeWidth="2"
                points="6,42 26,38 46,29 66,33 86,21 104,25"
              />
              <line
                x1="104"
                y1="6"
                x2="104"
                y2="50"
                stroke="var(--color-ink-muted)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <line
                x1="122"
                y1="11"
                x2="122"
                y2="37"
                stroke="var(--color-draw)"
                strokeWidth="4"
              />
              <circle
                cx="122"
                cy="23"
                r="3.5"
                fill="var(--color-home)"
                stroke="var(--color-ink)"
                strokeWidth="1"
              />
            </svg>
            <p className="type-label-sm text-ink">24m + conformal</p>
          </div>
        </article>

        {/* Case 05: CropDisease */}
        <article className="case-entry border border-ink p-4 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-5 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">CASE 05</span>
                <span className="type-label-lg text-ink">CASSAVA DISEASE DIAGNOSTICS</span>
              </div>
              <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                COMPUTER VISION + ONNX
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Diagnose 5 cassava leaf diseases (21,397 Ugandan photos) and 4 root necrosis grades
              (1,036 masked roots) on CPU with ONNXRuntime, Grad-CAM heatmaps, and Leaf-to-Root
              transfer.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">LEAF &amp; ROOT TEST MACRO-F1</p>
                <p className="type-stat text-ink">
                  {cr.datasets.leaf.test_macro_f1.toFixed(4)} |{" "}
                  {cr.datasets.root.test_macro_f1.toFixed(4)}
                </p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">COMPARED TO CLASSICAL CV</p>
                <p className="type-label-md text-ink">
                  {cr.datasets.leaf.best_classical_test_macro_f1.toFixed(4)} (Leaf) |{" "}
                  {cr.datasets.root.best_classical_test_macro_f1.toFixed(4)} (Root)
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2.5 pt-1">
              <Link
                href="/crop/simulate?mode=challenge"
                className="min-h-[44px] px-4 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
              >
                Play a round
              </Link>
              <Link
                href="/crop"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Open file
              </Link>
              <Link
                href="/crop/simulate"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Simulate
              </Link>
              <Link
                href="/crop/documentation"
                className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
              >
                Docs
              </Link>
            </div>
          </div>

          <div className="border border-ink p-3 bg-paper self-start">
            <p className="type-label-sm text-ink-muted pb-2">5-CLASS LEAF CALL</p>
            <DotField
              compact
              segments={[
                { key: "CMD", label: "CMD", prob: 0.62, token: "item-d" },
                { key: "CBSD", label: "CBS", prob: 0.14, token: "draw" },
                { key: "CGM", label: "CGM", prob: 0.1, token: "away" },
                { key: "CBB", label: "CBB", prob: 0.06, token: "home" },
                { key: "H", label: "HLT", prob: 0.08, token: "hollow-muted" },
              ]}
            />
          </div>
        </article>
      </div>
    </DossierShell>
  );
}
