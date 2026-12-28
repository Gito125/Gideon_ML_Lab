import fs from "node:fs";
import path from "node:path";
import Link from "next/link";
import { DossierShell } from "../components/DossierShell";
import { DotField } from "../components/DotField";
import type { FootballSummaryFile } from "../lib/types";

function readFootballSummary(): FootballSummaryFile {
  const p = path.join(process.cwd(), "public/data/football/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as FootballSummaryFile;
}

export default function HomePage() {
  const fb = readFootballSummary();

  return (
    <DossierShell>
      <div className="space-y-6">
        {/* Masthead */}
        <section className="border-b-2 border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">CASE INDEX / THREE FINISHED ML PROJECTS</p>
          <h1 className="type-team text-ink">GIDEON ML LAB</h1>
          <p className="max-w-[68ch] text-ink">
            Play against Gideon&apos;s trained models on real held-out test cases, then inspect the
            splits, baselines, calibration and weak spots.
          </p>
        </section>

        {/* Case 01: Football (live in Stage 1) */}
        <article className="border-b border-ink pb-6 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-6 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="type-label-lg text-ink">01 / PREMIER LEAGUE FORECASTER</p>
              <span className="type-label-sm text-ink-muted">
                {fb.headline.n_total_matches.toLocaleString()} MATCHES (20 SEASONS)
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Predict pre-match Home, Draw and Away probabilities and project a 380-match season
              table using only facts known before kick-off.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">CHAMPION (2025-26 TEST)</p>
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
            <div className="flex flex-wrap gap-3 pt-1">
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
            </div>
          </div>

          <div className="border border-ink p-3 self-start">
            <p className="type-label-sm text-ink-muted pb-2">SAMPLE SPLIT</p>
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

        {/* Case 02: HealthML (live in Stage 2) */}
        <article className="border-b border-ink pb-6 grid grid-cols-1 md:grid-cols-[1fr_auto] gap-6 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="type-label-lg text-ink">02 / CARDIOVASCULAR RISK SCREENING</p>
              <span className="type-label-sm text-ink-muted">70K CLINIC EXAM + 253K SURVEY</span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Estimate calibrated binary heart-disease risk and audit high-sensitivity screening
              thresholds across demographic subgroups.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">CLINIC EXAM (70K TEST)</p>
                <p className="type-stat text-ink">ROC-AUC 0.8001 | Brier 0.1808</p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">HEALTH SURVEY (253K TEST)</p>
                <p className="type-stat text-ink">ROC-AUC 0.8383 | Brier 0.0764</p>
              </div>
            </div>
            <div className="flex flex-wrap gap-3 pt-1">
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
            </div>
          </div>

          <div className="border border-ink p-3 w-full md:w-[164px] space-y-2">
            <p className="type-label-sm text-ink-muted">SLIDER PREVIEW</p>
            <div className="relative h-6 flex items-center" aria-hidden="true">
              <div className="w-full h-1 bg-ink" />
              <div className="absolute left-[38%] w-3 h-5 bg-paper border-2 border-ink" />
            </div>
            <p className="type-label-sm text-ink">38 / 100</p>
          </div>
        </article>

        {/* Case 03: ShopML (live in Stage 3) */}
        <article className="grid grid-cols-1 md:grid-cols-[1fr_auto] gap-6 items-start">
          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="type-label-lg text-ink">03 / E-COMMERCE PRODUCT RANKING</p>
              <span className="type-label-sm text-ink-muted">
                RETAIL (1.07M) + BEAUTY (701K) + APPLIANCES (2.13M)
              </span>
            </div>
            <p className="text-ink max-w-[62ch]">
              Two-stage collaborative, content and XGBoost learning-to-rank hybrid predicting new
              products a shopper buys next.
            </p>
            <div className="border border-ink p-3 bg-paper grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <p className="type-label-sm text-ink-muted">ONLINE RETAIL (DISCOVERY TEST)</p>
                <p className="type-stat text-ink">NDCG@10 0.1202</p>
              </div>
              <div>
                <p className="type-label-sm text-ink-muted">COMPARED TO</p>
                <p className="type-label-md text-ink">
                  Global popularity 0.0385 | Best pure CF 0.0761
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-3 pt-1">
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
            </div>
          </div>

          <div className="border border-ink p-3 w-full md:w-[164px] space-y-1.5" aria-hidden="true">
            <p className="type-label-sm text-ink-muted">4-ITEM PREVIEW</p>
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
      </div>
    </DossierShell>
  );
}
