import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { DossierShell } from "../../components/DossierShell";
import { HealthMedicalNotice } from "../../components/HealthMedicalNotice";
import { ResearchBriefCard } from "../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../lib/seo";
import type { HealthSummaryFile } from "../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Cardiovascular Risk Screening",
  description:
    "Calibrated binary cardiovascular risk screening, ~90% sensitivity cutoffs, and subgroup fairness auditing across 70k clinic and 253k CDC survey cohorts.",
  path: "/health",
  ogSlug: "health-overview",
});

function readSummary(): HealthSummaryFile {
  const p = path.join(process.cwd(), "public/data/health/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as HealthSummaryFile;
}

export default function HealthOverviewPage() {
  const data = readSummary();
  const c = data.datasets.clinic;
  const s = data.datasets.survey;

  return (
    <DossierShell project="health" activeTab="overview">
      <div className="space-y-6">
        <HealthMedicalNotice />

        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 02 / OVERVIEW</p>
          <h1 className="type-team text-ink">CARDIOVASCULAR RISK SCREENING</h1>
          <p className="max-w-[68ch] text-ink">
            Estimate calibrated binary cardiovascular disease probability across two distinct
            public cohorts, tune high-sensitivity (~90%) screening cutoffs, and audit error rates
            across sex and age subgroups.
          </p>
        </section>

        {/* Two cohorts side by side: explicitly NOT ranked against each other */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-ink p-4 space-y-1.5">
            <p className="type-label-sm text-ink-muted">
              CLINIC EXAM (70K COHORT | {(c.prevalence * 100).toFixed(1)}% POSITIVE)
            </p>
            <p className="type-stat text-ink">
              ROC-AUC {c.test_roc_auc.toFixed(4)} | Brier {c.test_brier.toFixed(4)}
            </p>
            <p className="type-label-md text-ink">
              ECE {c.test_ece.toFixed(4)} | Cutoff {(c.cutoff * 100).toFixed(1)}% (Sens{" "}
              {(c.sensitivity * 100).toFixed(1)}%)
            </p>
            <p className="text-ink-muted">
              {c.champion_name} (ties XGBoost {c.xgboost_tie.roc_auc.toFixed(4)}) vs prior Brier{" "}
              {c.baselines.prevalence_prior_brier.toFixed(4)}.
            </p>
          </div>

          <div className="border border-ink p-4 space-y-1.5">
            <p className="type-label-sm text-ink-muted">
              HEALTH SURVEY (253K CDC | {(s.prevalence * 100).toFixed(1)}% POSITIVE)
            </p>
            <p className="type-stat text-ink">
              ROC-AUC {s.test_roc_auc.toFixed(4)} | Brier {s.test_brier.toFixed(4)}
            </p>
            <p className="type-label-md text-ink">
              ECE {s.test_ece.toFixed(4)} | Cutoff {(s.cutoff * 100).toFixed(1)}% (Sens{" "}
              {(s.sensitivity * 100).toFixed(1)}%)
            </p>
            <p className="text-ink-muted">
              {s.champion_name} (ties XGBoost {s.xgboost_tie.roc_auc.toFixed(4)}) vs prior Brier{" "}
              {s.baselines.prevalence_prior_brier.toFixed(4)}.
            </p>
          </div>
        </section>

        <p className="text-ink-muted">
          These are different datasets with different inputs and base rates (~50% vs ~10%). A
          higher ROC-AUC or lower Brier on the survey does not make it a better model.
        </p>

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
            href="/health/simulate?mode=challenge"
            className="min-h-[44px] px-5 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
          >
            Challenge the model
          </Link>
          <Link
            href="/health/simulate"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Open Simulate
          </Link>
          <Link
            href="/health/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Read documentation
          </Link>
        </section>
      </div>
    </DossierShell>
  );
}
