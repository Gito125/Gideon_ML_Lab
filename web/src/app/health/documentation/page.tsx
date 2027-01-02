import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { DossierShell } from "../../../components/DossierShell";
import { DocumentationGlossary } from "../../../components/GlossaryBlocks";
import { HealthCharts } from "../../../components/HealthCharts";
import { HealthMedicalNotice } from "../../../components/HealthMedicalNotice";
import { ModelLimitationsBlock, ResearchBriefCard } from "../../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../../lib/seo";

export const metadata: Metadata = buildPageMetadata({
  title: "Model Card & Fairness - Cardiovascular Risk Screening",
  description:
    "Model card, ~90% sensitivity threshold curves, demographic subgroup fairness audit, non-additive what-if interactions, and honest clinical limits.",
  path: "/health/documentation",
  ogSlug: "health-documentation",
});
import type {
  HealthLearningCurveChart,
  HealthModelComparisonChart,
  HealthReliabilityChart,
  HealthSubgroupFairnessChart,
  HealthSummaryFile,
  HealthThresholdChart,
  HealthWhatIfChart,
} from "../../../lib/types";

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/health", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function HealthDocumentationPage() {
  const summary = readJson<HealthSummaryFile>("summary.json");
  const modelComparison = readJson<HealthModelComparisonChart>("charts/model_comparison.json");
  const reliability = readJson<HealthReliabilityChart>("charts/reliability.json");
  const thresholdCurve = readJson<HealthThresholdChart>("charts/threshold_curve.json");
  const fairness = readJson<HealthSubgroupFairnessChart>("charts/subgroup_fairness.json");
  const learningCurve = readJson<HealthLearningCurveChart>("charts/learning_curve.json");
  const whatIf = readJson<HealthWhatIfChart>("charts/what_if_breakdown.json");
  const c = summary.datasets.clinic;
  const s = summary.datasets.survey;

  return (
    <DossierShell project="health" activeTab="documentation">
      <div className="space-y-6">
        <HealthMedicalNotice />

        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 02 / DOCUMENTATION</p>
          <h1 className="type-verdict text-ink">MODEL CARD, CHARTS AND FAIRNESS</h1>
          <p className="text-ink-muted">
            Generated from locked test splits ({summary.meta.generated_at_utc.slice(0, 10)}, commit{" "}
            {summary.meta.git_commit}). Additional figures live in{" "}
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab/tree/main/02_HealthML"
              target="_blank"
              rel="noreferrer"
              className="underline text-ink"
            >
              02_HealthML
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
                "Given clinical exam measurements or self-reported survey indicators, what is the calibrated probability of cardiovascular disease, and does it cross a ~90% sensitivity screening cutoff?",
              ],
              [
                "Data sources, size & licences",
                "Clinic exam: 68,527 cleaned records (OpenML ID 45547, ~49.5% positive; public research dataset). Health survey: 229,474 cleaned CDC BRFSS records (UCI ID 891, CC BY 4.0, ~10.3% positive).",
              ],
              ["Target", "Binary cardiovascular disease indicator (0 = no disease, 1 = disease)."],
              [
                "Features",
                "Clinic exam: 11 raw inputs -> 28 features (BMI, pulse pressure, MAP, AHA BP stage, cardiometabolic risk count, interactions). Health survey: 21 raw inputs -> 34 features.",
              ],
              [
                "Split",
                `Stratified 70/10/20 on heart_disease x sex x age_group (Clinic test n=${c.n_test.toLocaleString()}; Survey test n=${s.n_test.toLocaleString()}).`,
              ],
              [
                "Models compared",
                "3 baselines (Prevalence Prior, Age+Sex Only, Clinical Risk Tier Rule), 7 tuned classifiers, and 3 calibrated out-of-fold ensembles.",
              ],
              [
                "Champions",
                `Clinic exam: ${c.champion_name} (test ROC-AUC ${c.test_roc_auc.toFixed(5)}, Brier ${c.test_brier.toFixed(5)}, cutoff ${(c.cutoff * 100).toFixed(1)}%). Health survey: ${s.champion_name} (test ROC-AUC ${s.test_roc_auc.toFixed(5)}, Brier ${s.test_brier.toFixed(5)}, cutoff ${(s.cutoff * 100).toFixed(1)}%).`,
              ],
              [
                "Limits & must not be used for",
                "Observational associations only, not causal treatment effects. Must never be used for clinical diagnosis, triage, or medical advice.",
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
              <strong>Ensembles tie single XGBoost on test:</strong> Clinic exam Stacking (
              {c.test_roc_auc.toFixed(4)}) ties XGBoost ({c.xgboost_tie.roc_auc.toFixed(4)}).
              Health survey Optimal Weighted ({s.test_roc_auc.toFixed(4)}) ties XGBoost (
              {s.xgboost_tie.roc_auc.toFixed(4)}).
            </li>
            <li>
              <strong>Why single what-if changes do not add up:</strong> On the Stage-2
              hypertensive demo patient (baseline 87.85%), changing blood pressure alone moves the
              model&apos;s output -9.4 points and changing lipids alone moves it -1.6 points, while
              changing both together drops it -40.3 points (and all factors together -49.7 points).
              Verified in Gate 0 via partial dependence: the stacking ensemble saturates on
              high-risk plateaus and uses interaction features (BMI x systolic BP, age x systolic
              BP, metabolic risk count). At normotensive BP (118/76), lower weight moves output
              strictly monotonically down (80.3% to 54.9%); at severe hypertension (162/98), weight
              alone stays flat around 88% due to observational confounding.
            </li>
            <li>
              <strong>Age-group sensitivity disparity:</strong> Under a single global threshold,
              younger patients (&lt;45) have much lower sensitivity (66.2% clinic, 41.1% survey)
              because their baseline disease prevalence is much lower.
            </li>
          </ul>
        </section>

        {/* Decisions and reasons */}
        <section className="space-y-3 border-t border-ink pt-4">
          <h2 className="type-label-lg text-ink">Decisions and reasons</h2>
          <dl className="border border-ink divide-y divide-ink">
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why two cohorts?</dt>
              <dd className="text-ink">
                Contrasts a balanced (~50%) clinical exam dataset against an imbalanced (~10%)
                population survey to show how PR-AUC, calibration and threshold specificity behave
                under class imbalance.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why ~90% sensitivity cutoff?</dt>
              <dd className="text-ink">
                Screening prioritizes catching true positives over raw accuracy, which collapses
                under 10% prevalence. Thresholds are tuned on validation only.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why keep a single global cutoff?</dt>
              <dd className="text-ink">
                TODO(Gideon): confirm interview reason for reporting age-group disparities under
                one global threshold rather than age-stratified cutoffs.
              </dd>
            </div>
          </dl>
        </section>

        <DocumentationGlossary project="health" />

        <HealthCharts
          modelComparison={modelComparison}
          reliability={reliability}
          thresholdCurve={thresholdCurve}
          fairness={fairness}
          learningCurve={learningCurve}
          whatIf={whatIf}
        />
      </div>
    </DossierShell>
  );
}
