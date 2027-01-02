import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { DossierShell } from "../../../components/DossierShell";
import { DocumentationGlossary } from "../../../components/GlossaryBlocks";
import { ModelLimitationsBlock, ResearchBriefCard } from "../../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../../lib/seo";

export const metadata: Metadata = buildPageMetadata({
  title: "Model Card & Charts - Premier League Forecaster",
  description:
    "Model card, locked 2025-26 calibration curve, bookmaker odds benchmark, 10,000-run Monte Carlo table validation, and honest limits.",
  path: "/football/documentation",
  ogSlug: "football-documentation",
});
import {
  CrossPhaseSection,
  FeatureImportanceSection,
  LeagueTableSection,
  MatchweekRaceSection,
  ModelComparisonSection,
  OutcomeMixSection,
  ReliabilitySection,
} from "../../../components/FootballCharts";
import type {
  CrossPhaseChart,
  FeatureImportanceChart,
  FootballMatchweekRaceChart,
  FootballOutcomeMixChart,
  FootballSummaryFile,
  LeagueTableChart,
  ModelComparisonChart,
  ReliabilityChart,
} from "../../../lib/types";

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/football", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function FootballDocumentationPage() {
  const summary = readJson<FootballSummaryFile>("summary.json");
  const modelComparison = readJson<ModelComparisonChart>("charts/model_comparison.json");
  const reliability = readJson<ReliabilityChart>("charts/reliability.json");
  const leagueTable = readJson<LeagueTableChart>("charts/league_table.json");
  const featureImportance = readJson<FeatureImportanceChart>("charts/feature_importance.json");
  const crossPhase = readJson<CrossPhaseChart>("charts/cross_phase.json");
  const matchweekRace = readJson<FootballMatchweekRaceChart>("charts/matchweek_race.json");
  const outcomeMix = readJson<FootballOutcomeMixChart>("charts/outcome_mix.json");
  const h = summary.headline;

  return (
    <DossierShell project="football" activeTab="documentation">
      <div className="space-y-6">
        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 01 / DOCUMENTATION</p>
          <h1 className="type-verdict text-ink">MODEL CARD, CHARTS AND LIMITS</h1>
          <p className="text-ink-muted">
            Generated from locked 2025-26 test predictions ({summary.meta.generated_at_utc.slice(0, 10)}
            , commit {summary.meta.git_commit}). Additional figures live in{" "}
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab/tree/main/01_EPL_Predictor"
              target="_blank"
              rel="noreferrer"
              className="underline text-ink"
            >
              01_EPL_Predictor
            </a>
            .
          </p>
        </section>

        {/* Research brief */}
        <ResearchBriefCard research={summary.research} />

        {/* Model Card */}
        <section className="space-y-3">
          <h2 className="type-label-lg text-ink">Model card</h2>
          <dl className="border border-ink divide-y divide-ink">
            {[
              [
                "Question answered",
                "Given only pre-match Elo ratings, rolling recent form, attack/defense strength and venue history, what are the probabilities of Home win, Draw and Away win?",
              ],
              [
                "Data source, size and licence",
                "7,600 Premier League matches (2006-07 to 2025-26) from OpenFootball (public domain / CC0) and Football-Data.co.uk (verify website terms), plus Championship priors for promoted clubs.",
              ],
              ["Target", "3-class match outcome: Away win (0), Draw (1), Home win (2)."],
              [
                "Features",
                "147 strictly pre-match features (shift(1) verified, 0 post-match leakage columns). Bookmaker odds are held out as an external benchmark only, never used as input features.",
              ],
              [
                "Train / Validation / Test split",
                "Chronological split: 2006-07 to 2023-24 train (6,840 matches), 2024-25 validation (380 matches), 2025-26 locked test (380 matches).",
              ],
              [
                "Models compared",
                "4 baselines (Most-Frequent, Train-Prior, Elo-Only LogReg, Bookmaker Odds benchmark), 7 tuned classifiers (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost), and 3 time-OOF ensembles.",
              ],
              [
                "Champion and selection rule",
                `${h.champion_name} (Logistic Regression, Gradient Boosting, KNN, Random Forest meta-stacked with temperature ${h.temperature}). Selected by lowest 2024-25 validation log loss (${h.val_log_loss.toFixed(4)}), then evaluated once on locked 2025-26 test.`,
              ],
              [
                "Locked test metrics",
                `Log loss ${h.test_log_loss.toFixed(5)} | 3-class Brier ${h.test_brier.toFixed(5)} | Macro ECE ${h.test_ece.toFixed(5)} | Accuracy ${(h.test_accuracy * 100).toFixed(1)}% | Monte Carlo table MAE ${h.monte_carlo.points_mae.toFixed(2)} pts (Spearman ${h.monte_carlo.rank_spearman.toFixed(3)}).`,
              ],
              [
                "Limits",
                "No injury lists, starting XI lineups, transfer-window signings, or managerial changes. Newly promoted clubs rely on Championship priors until early Premier League matches accumulate.",
              ],
              [
                "Must not be used for",
                "Real-money sports betting or financial wagers. Bookmaker markets incorporate live injury and lineup news this model does not see.",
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

        {/* Weak spots stated openly */}
        <section className="space-y-2 border border-ink p-3">
          <h2 className="type-label-lg text-ink">Weak spots stated openly</h2>
          <ul className="list-disc pl-5 space-y-1.5 text-ink">
            <li>
              <strong>Close to the market, does not beat it:</strong> Bookmakers achieve test log
              loss {h.bookmaker.test_log_loss.toFixed(4)} and Brier{" "}
              {h.bookmaker.test_brier.toFixed(4)}, ahead of the champion (
              {h.test_log_loss.toFixed(4)} / {h.test_brier.toFixed(4)}).
            </li>
            <li>
              <strong>Do not claim best calibration:</strong> The simple development-prior floor has
              a lower ECE ({h.prior_floor.test_ece.toFixed(4)}) than the champion (
              {h.test_ece.toFixed(4)}), because a constant class-frequency guess is trivially
              calibrated despite poor discrimination.
            </li>
            <li>
              <strong>Live simulator vs locked test refit:</strong> Locked test scores come from
              refitting finalists on all development seasons (train + validation). Live local
              simulation loads the saved train-only base artifacts (max probability difference
              0.0543 on 2025-26).
            </li>
          </ul>
        </section>

        {/* Decisions and reasons */}
        <section className="space-y-3 border-t border-ink pt-4">
          <h2 className="type-label-lg text-ink">Decisions and reasons</h2>
          <dl className="border border-ink divide-y divide-ink">
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why chronological split?</dt>
              <dd className="text-ink">
                Random splits leak future team form and Elo trajectories into past matches. Locking
                2024-25 for validation and 2025-26 for test mirrors real pre-match forecasting.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why log loss &amp; Brier?</dt>
              <dd className="text-ink">
                Proper scoring rules reward honest probabilities needed for Monte Carlo season
                simulation, whereas accuracy ignores confidence and collapses draw predictions.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why 20 seasons (Time-OOF Stacking)?</dt>
              <dd className="text-ink">
                Achieved the lowest 2024-25 validation log loss (0.9681) across all 5-, 10-, and
                20-season experiments and confirmed best on locked 2025-26 test (1.0256).
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why exclude odds as features?</dt>
              <dd className="text-ink">
                Held out strictly as an external market benchmark so the model learns football
                fundamentals rather than copying bookmaker prices.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why Dixon-Coles + NB scorelines?</dt>
              <dd className="text-ink">
                TODO(Gideon): confirm interview reason for choosing Negative Binomial dispersion
                with Dixon-Coles low-score adjustment over plain Poisson.
              </dd>
            </div>
          </dl>
        </section>

        {/* Key terms & plain-English glossary */}
        <DocumentationGlossary project="football" />

        {/* All 7 paper-style charts */}
        <ModelComparisonSection data={modelComparison} />
        <ReliabilitySection data={reliability} />
        <LeagueTableSection data={leagueTable} />
        <FeatureImportanceSection data={featureImportance} />
        <CrossPhaseSection data={crossPhase} />
        <MatchweekRaceSection data={matchweekRace} />
        <OutcomeMixSection data={outcomeMix} />
      </div>
    </DossierShell>
  );
}
