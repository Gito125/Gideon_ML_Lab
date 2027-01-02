import fs from "node:fs";
import path from "node:path";
import Link from "next/link";
import { DossierShell } from "../components/DossierShell";
import { DotField } from "../components/DotField";
import { ModelLimitationsBlock, ResearchBriefCard } from "../components/ResearchBriefBlock";
import type {
  AgriResearchFile,
  FootballSummaryFile,
  HealthSummaryFile,
  ShopSummaryFile,
} from "../lib/types";

function readJson<T>(relPath: string): T {
  const p = path.join(process.cwd(), "public/data", relPath);
  return JSON.parse(fs.readFileSync(p, "utf-8")) as T;
}

export default function HomePage() {
  const fb = readJson<FootballSummaryFile>("football/summary.json");
  const hl = readJson<HealthSummaryFile>("health/summary.json");
  const sh = readJson<ShopSummaryFile>("shop/summary.json");
  const agri = readJson<AgriResearchFile>("agri_research.json");

  return (
    <DossierShell>
      <div className="space-y-6">
        {/* Dossier Cover Masthead */}
        <section className="border-b-2 border-ink pb-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-2">
            <span className="type-label-sm text-ink-muted">
              EVIDENCE DOSSIER / THREE LOCKED-TEST ML BENCHMARKS
            </span>
            <span className="type-label-sm text-ink">YOU VS MODEL VS REALITY</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-[1.2fr_0.8fr] gap-4 items-end">
            <div className="space-y-2">
              <h1 className="type-team text-ink">GIDEON ML LAB</h1>
              <p className="max-w-[58ch] text-ink">
                Play against three trained machine learning models on real held-out test records,
                then inspect the chronological splits, baselines, calibration curves, and weak
                spots.
              </p>
            </div>
            <div className="border border-ink p-3 bg-paper space-y-1.5">
              <p className="type-label-sm text-ink-muted">60-SECOND TEST</p>
              <p className="type-label-md text-ink">
                1. Seal your call <br/>2. Tear the tape <br/>3. Audit the math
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

        {/* Cases 04 & 05: African Agriculture Research Expansion */}
        <section className="border-t-2 border-ink pt-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-2">
            <h2 className="type-label-lg text-ink">
              AFRICAN AGRICULTURE EXPANSION / CASES 04 AND 05
            </h2>
            <span className="type-label-sm text-ink-muted">
              CLI PIPELINES &amp; VERIFIED TEST REPORTS
            </span>
          </div>

          {agri.projects.map((proj) => (
            <article key={proj.slug} className="border border-ink p-4 space-y-4 bg-paper">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="bg-ink text-paper px-2 py-0.5 type-label-sm">
                    {proj.case_code}
                  </span>
                  <span className="type-label-lg text-ink">{proj.title}</span>
                </div>
                <span className="type-label-sm text-ink-muted border border-ink px-2 py-0.5">
                  {proj.tag}
                </span>
              </div>

              <div className="border border-ink p-3 bg-paper space-y-1">
                <p className="type-label-sm text-ink-muted">LOCKED TEST HEADLINE</p>
                <p className="type-label-md text-ink">{proj.headline_metric}</p>
                <p className="text-ink-muted">{proj.dataset_scope}</p>
              </div>

              <ResearchBriefCard research={proj.research} />
              <ModelLimitationsBlock limitations={proj.research.limitations} />

              <div className="pt-1">
                <a
                  href={proj.github_url}
                  target="_blank"
                  rel="noreferrer"
                  className="min-h-[44px] px-4 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
                >
                  Open {proj.slug} repository
                </a>
              </div>
            </article>
          ))}
        </section>
      </div>
    </DossierShell>
  );
}
