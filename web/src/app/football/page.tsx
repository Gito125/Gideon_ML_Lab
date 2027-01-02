import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { DossierShell } from "../../components/DossierShell";
import { ResearchBriefCard } from "../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../lib/seo";
import type { FootballSummaryFile } from "../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Premier League Forecaster",
  description:
    "Premier League 3-class pre-match forecasting across 7,600 matches and 10,000-run Dixon-Coles Monte Carlo season simulator.",
  path: "/football",
  ogSlug: "football-overview",
});

function readSummary(): FootballSummaryFile {
  const p = path.join(process.cwd(), "public/data/football/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as FootballSummaryFile;
}

export default function FootballOverviewPage() {
  const data = readSummary();
  const h = data.headline;

  return (
    <DossierShell project="football" activeTab="overview">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 01 / OVERVIEW</p>
          <h1 className="type-team text-ink">PREMIER LEAGUE FORECASTER</h1>
          <p className="max-w-[68ch] text-ink">
            Predict calibrated pre-match probabilities for Home win, Draw and Away win using only
            information known before kick-off, then project the 380-match league table with a
            10,000-run Monte Carlo season simulator.
          </p>
        </section>

        {/* Headline score and baseline */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">CHAMPION (LOCKED 2025-26 TEST)</p>
            <p className="type-stat text-ink">Log loss {h.test_log_loss.toFixed(4)}</p>
            <p className="type-label-md text-ink">
              Brier {h.test_brier.toFixed(4)} | ECE {h.test_ece.toFixed(4)}
            </p>
            <p className="text-ink-muted">{h.champion_name}</p>
          </div>
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">BENCHMARK: BOOKMAKER ODDS</p>
            <p className="type-stat text-ink">Log loss {h.bookmaker.test_log_loss.toFixed(4)}</p>
            <p className="type-label-md text-ink">
              Brier {h.bookmaker.test_brier.toFixed(4)} | ECE {h.bookmaker.test_ece.toFixed(4)}
            </p>
            <p className="text-ink-muted">Close to the market (does not beat it)</p>
          </div>
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">FLOOR: PRIOR &amp; SEASON SIM</p>
            <p className="type-stat text-ink">Prior LL {h.prior_floor.test_log_loss.toFixed(4)}</p>
            <p className="type-label-md text-ink">
              Table MAE {h.monte_carlo.points_mae.toFixed(2)} pts | Spearman{" "}
              {h.monte_carlo.rank_spearman.toFixed(3)}
            </p>
            <p className="text-ink-muted">Over {h.n_test_matches} locked test matches</p>
          </div>
        </section>

        {/* Research brief */}
        <ResearchBriefCard research={data.research} />

        {/* What Gideon built */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-6 border-t border-ink pt-4">
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">The data</h2>
            <p className="text-ink">
              {h.n_total_matches.toLocaleString()} Premier League matches across 20 seasons
              (2006-07 to 2025-26) from OpenFootball and Football-Data, plus Championship priors for
              newly promoted clubs. Chronological split: 18 seasons train (6,840), 2024-25
              validation (380), 2025-26 locked test (380).
            </p>
          </div>
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">What was built</h2>
            <p className="text-ink">
              {h.n_features} leakage-checked pre-match features (Elo ratings, rolling 3/5/10-match
              points, goals, shots on target, attack and defense strength) tested across 4
              baselines, 7 classifiers and 3 time-OOF ensembles. Chosen by validation log loss
              ({h.val_log_loss.toFixed(4)}), temperature-calibrated ({h.temperature}), and coupled
              with a Dixon-Coles scoreline grid.
            </p>
          </div>
        </section>

        {/* Pipeline diagram: stacks vertically on phone, grid on desktop */}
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

        {/* Primary actions */}
        <section className="border-t border-ink pt-4 flex flex-wrap gap-3">
          <Link
            href="/football/simulate?mode=challenge"
            className="min-h-[44px] px-5 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
          >
            Challenge the model
          </Link>
          <Link
            href="/football/simulate"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Open Simulate
          </Link>
          <Link
            href="/football/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Read documentation
          </Link>
        </section>
      </div>
    </DossierShell>
  );
}
