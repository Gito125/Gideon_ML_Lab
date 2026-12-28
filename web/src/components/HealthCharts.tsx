"use client";

import { useState } from "react";
import type {
  HealthDatasetKey,
  HealthLearningCurveChart,
  HealthModelComparisonChart,
  HealthReliabilityChart,
  HealthSubgroupFairnessChart,
  HealthThresholdChart,
  HealthWhatIfChart,
} from "../lib/types";

interface HealthChartsProps {
  modelComparison: HealthModelComparisonChart;
  reliability: HealthReliabilityChart;
  thresholdCurve: HealthThresholdChart;
  fairness: HealthSubgroupFairnessChart;
  learningCurve: HealthLearningCurveChart;
  whatIf: HealthWhatIfChart;
}

function BarRow({
  label,
  value,
  max,
  formatted,
  emphasis = false,
}: {
  label: string;
  value: number;
  max: number;
  formatted: string;
  emphasis?: boolean;
}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <div className="space-y-0.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className={emphasis ? "type-label-md text-ink" : "type-label-sm text-ink"}>
          {label}
        </span>
        <span className="type-label-sm text-ink tabular-nums shrink-0">{formatted}</span>
      </div>
      <div className="w-full h-3 border border-ink bg-paper">
        <div
          className={emphasis ? "h-full bg-home bar-fill" : "h-full bg-ink bar-fill"}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function HealthCharts({
  modelComparison,
  reliability,
  thresholdCurve,
  fairness,
  learningCurve,
  whatIf,
}: HealthChartsProps) {
  const [ds, setDs] = useState<HealthDatasetKey>("clinic");

  const compRows = modelComparison[ds];
  const rel = reliability[ds];
  const thr = thresholdCurve[ds];
  const fairRows = fairness[ds];
  const lcRows = learningCurve[ds];
  const wiRows = whatIf[ds];
  const lcModels = Array.from(new Set(lcRows.map((r) => r.model)));

  const maxBrier = Math.max(...compRows.map((r) => r.brier), 0.1);

  // SVG coords for reliability and threshold curves
  const size = 280;
  const pad = 36;
  const inner = size - pad * 2;
  const toX = (v: number) => pad + v * inner;
  const toY = (v: number) => pad + (1 - v) * inner;

  const relPoly = rel.bins
    .map((b) => `${toX(b.mean_pred).toFixed(1)},${toY(b.empirical_freq).toFixed(1)}`)
    .join(" ");

  const sensPoly = thr.points
    .map((p) => `${toX(p.cutoff).toFixed(1)},${toY(p.sensitivity).toFixed(1)}`)
    .join(" ");
  const specPoly = thr.points
    .map((p) => `${toX(p.cutoff).toFixed(1)},${toY(p.specificity).toFixed(1)}`)
    .join(" ");
  const chosenPt = thr.points.find((p) => p.is_chosen);

  return (
    <div className="space-y-6">
      {/* Dataset switch */}
      <div className="border-t border-ink pt-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="type-label-lg text-ink">Charts by dataset</p>
          <p className="text-ink-muted">
            Clinic exam (~49.5% positive) and Health survey (~10.3% positive) are different cohorts.
            Do not rank one above the other by raw score.
          </p>
        </div>
        <div className="inline-flex border border-ink" role="tablist" aria-label="Dataset">
          {(
            [
              { id: "clinic", label: "Clinic exam (70k)" },
              { id: "survey", label: "Health survey (253k)" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={ds === tab.id}
              onClick={() => setDs(tab.id)}
              className={`min-h-[44px] px-3 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                ds === tab.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* 1. Models compared */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            1. Models compared — {ds === "clinic" ? "Clinic exam" : "Health survey"} (validation)
          </h2>
          <p className="text-ink-muted">
            ROC-AUC (higher is better) and Brier score (lower is better; bars start at 0).
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-ink p-3 space-y-2">
            <p className="type-label-md text-ink">ROC-AUC (0 to 1, higher is better)</p>
            {compRows.slice(0, 8).map((r) => (
              <BarRow
                key={r.name}
                label={r.name}
                value={r.roc_auc}
                max={1}
                formatted={r.roc_auc.toFixed(4)}
                emphasis={r.family === "ensemble"}
              />
            ))}
          </div>
          <div className="border border-ink p-3 space-y-2">
            <p className="type-label-md text-ink">Brier score (lower is better)</p>
            {compRows.slice(0, 8).map((r) => (
              <BarRow
                key={r.name}
                label={r.name}
                value={r.brier}
                max={maxBrier}
                formatted={r.brier.toFixed(4)}
                emphasis={r.family === "ensemble"}
              />
            ))}
          </div>
        </div>
        <details className="border border-ink p-3">
          <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
            Data table: all 13 models ({ds === "clinic" ? "Clinic exam" : "Health survey"})
          </summary>
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Model</th>
                  <th className="py-1 px-2 type-label-md text-right">ROC-AUC</th>
                  <th className="py-1 px-2 type-label-md text-right">Brier</th>
                  <th className="py-1 pl-2 type-label-md text-right">ECE</th>
                </tr>
              </thead>
              <tbody>
                {compRows.map((r) => (
                  <tr key={r.name} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.name}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.roc_auc.toFixed(5)}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.brier.toFixed(5)}</td>
                    <td className="py-1 pl-2 text-right tabular-nums">{r.ece.toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      {/* 2. Reliability curve */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            2. Reliability curve (test ECE {rel.ece.toFixed(4)}, lower is better)
          </h2>
          <p className="text-ink-muted">
            Predicted probability vs observed heart-disease rate across 10 bins (supports the
            &quot;of 100 patients like this&quot; wording).
          </p>
        </div>
        <div className="border border-ink p-3 flex flex-col md:flex-row gap-6 items-start">
          <svg
            viewBox={`0 0 ${size} ${size}`}
            className="w-full max-w-[280px] h-auto shrink-0"
            role="img"
            aria-label={`Reliability curve with ECE ${rel.ece.toFixed(4)}`}
          >
            <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="var(--color-ink)" strokeWidth="1" />
            <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(1)} stroke="var(--color-ink-muted)" strokeWidth="1" strokeDasharray="4 4" />
            <polyline fill="none" stroke="var(--color-home)" strokeWidth="2" points={relPoly} />
            {rel.bins.map((b) => (
              <circle
                key={b.bin}
                cx={toX(b.mean_pred)}
                cy={toY(b.empirical_freq)}
                r="4"
                fill="var(--color-home)"
                stroke="var(--color-ink)"
                strokeWidth="1"
              />
            ))}
            {[0, 0.5, 1].map((t) => (
              <g key={t}>
                <text x={toX(t)} y={size - 12} textAnchor="middle" fontSize="10" fill="var(--color-ink)">
                  {Math.round(t * 100)}%
                </text>
                <text x={pad - 8} y={toY(t) + 3} textAnchor="end" fontSize="10" fill="var(--color-ink)">
                  {Math.round(t * 100)}%
                </text>
              </g>
            ))}
          </svg>
          <div className="w-full overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Bin</th>
                  <th className="py-1 px-2 type-label-md text-right">Predicted</th>
                  <th className="py-1 px-2 type-label-md text-right">Observed</th>
                  <th className="py-1 pl-2 type-label-md text-right">Count</th>
                </tr>
              </thead>
              <tbody>
                {rel.bins.map((b) => (
                  <tr key={b.bin} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{b.bin}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{(b.mean_pred * 100).toFixed(1)}%</td>
                    <td className="py-1 px-2 text-right tabular-nums">{(b.empirical_freq * 100).toFixed(1)}%</td>
                    <td className="py-1 pl-2 text-right tabular-nums">{b.count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* 3. Sensitivity vs specificity by cutoff */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            3. Sensitivity vs specificity by cutoff (chosen cutoff {(thr.chosen_cutoff * 100).toFixed(1)}%)
          </h2>
          <p className="text-ink-muted">
            Blue solid = sensitivity (recall); ink dashed = specificity; vertical rule = chosen
            ~90% sensitivity screening cutoff.
          </p>
        </div>
        <div className="border border-ink p-3 flex flex-col md:flex-row gap-6 items-start">
          <svg
            viewBox={`0 0 ${size} ${size}`}
            className="w-full max-w-[280px] h-auto shrink-0"
            role="img"
            aria-label={`Sensitivity vs specificity curve with screening cutoff ${(thr.chosen_cutoff * 100).toFixed(1)}%`}
          >
            <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="var(--color-ink)" strokeWidth="1" />
            <line
              x1={toX(thr.chosen_cutoff)}
              y1={pad}
              x2={toX(thr.chosen_cutoff)}
              y2={pad + inner}
              stroke="var(--color-ink)"
              strokeWidth="1.5"
              strokeDasharray="2 2"
            />
            <polyline fill="none" stroke="var(--color-home)" strokeWidth="2" points={sensPoly} />
            <polyline fill="none" stroke="var(--color-ink)" strokeWidth="2" strokeDasharray="5 3" points={specPoly} />
            {chosenPt && (
              <>
                <circle cx={toX(chosenPt.cutoff)} cy={toY(chosenPt.sensitivity)} r="4" fill="var(--color-home)" stroke="var(--color-ink)" />
                <circle cx={toX(chosenPt.cutoff)} cy={toY(chosenPt.specificity)} r="4" fill="var(--color-paper)" stroke="var(--color-ink)" strokeWidth="1.5" />
              </>
            )}
            {[0, 0.5, 1].map((t) => (
              <g key={t}>
                <text x={toX(t)} y={size - 12} textAnchor="middle" fontSize="10" fill="var(--color-ink)">
                  {Math.round(t * 100)}%
                </text>
                <text x={pad - 8} y={toY(t) + 3} textAnchor="end" fontSize="10" fill="var(--color-ink)">
                  {Math.round(t * 100)}%
                </text>
              </g>
            ))}
          </svg>
          <div className="space-y-2 w-full">
            {chosenPt && (
              <div className="border border-ink p-3 space-y-1">
                <p className="type-label-sm text-ink-muted">CHOSEN SCREENING CUTOFF</p>
                <p className="type-stat text-ink">
                  {(chosenPt.cutoff * 100).toFixed(1)}% threshold
                </p>
                <p className="type-label-md text-ink">
                  Sensitivity {(chosenPt.sensitivity * 100).toFixed(1)}% | Specificity{" "}
                  {(chosenPt.specificity * 100).toFixed(1)}%
                </p>
              </div>
            )}
            <details className="border border-ink p-3">
              <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
                Data table: cutoff trade-off
              </summary>
              <div className="overflow-x-auto pt-2 max-h-56">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-ink">
                      <th className="py-1 pr-2 type-label-md">Cutoff</th>
                      <th className="py-1 px-2 type-label-md text-right">Sensitivity</th>
                      <th className="py-1 pl-2 type-label-md text-right">Specificity</th>
                    </tr>
                  </thead>
                  <tbody>
                    {thr.points.map((p) => (
                      <tr key={p.cutoff} className={p.is_chosen ? "border-b border-ink font-bold" : "border-b border-ink/30"}>
                        <td className="py-1 pr-2 tabular-nums">
                          {(p.cutoff * 100).toFixed(1)}%{p.is_chosen ? " *" : ""}
                        </td>
                        <td className="py-1 px-2 text-right tabular-nums">{(p.sensitivity * 100).toFixed(1)}%</td>
                        <td className="py-1 pl-2 text-right tabular-nums">{(p.specificity * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </div>
        </div>
      </section>

      {/* 4. Subgroup fairness */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">4. Subgroup fairness audit (sensitivity by group)</h2>
          <p className="text-ink-muted">
            Sensitivity at the fixed screening cutoff across sex and age groups. Lower sensitivity
            in younger cohorts reflects lower baseline prevalence under a single global threshold.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2.5">
          {fairRows.map((r) => (
            <BarRow
              key={`${r.axis}-${r.subgroup}`}
              label={`${r.subgroup} (n=${r.n.toLocaleString()}, ${r.flag})`}
              value={r.sensitivity}
              max={1}
              formatted={`${(r.sensitivity * 100).toFixed(1)}% sens`}
              emphasis={r.axis === "Overall"}
            />
          ))}
        </div>
        <details className="border border-ink p-3">
          <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
            Data table: subgroup fairness metrics
          </summary>
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Group</th>
                  <th className="py-1 px-2 type-label-md text-right">n</th>
                  <th className="py-1 px-2 type-label-md text-right">Prev</th>
                  <th className="py-1 px-2 type-label-md text-right">AUC</th>
                  <th className="py-1 px-2 type-label-md text-right">Sens</th>
                  <th className="py-1 px-2 type-label-md text-right">Spec</th>
                  <th className="py-1 pl-2 type-label-md">Flag</th>
                </tr>
              </thead>
              <tbody>
                {fairRows.map((r) => (
                  <tr key={`${r.axis}-${r.subgroup}`} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.subgroup}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.n.toLocaleString()}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{(r.prevalence * 100).toFixed(1)}%</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.roc_auc.toFixed(3)}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{(r.sensitivity * 100).toFixed(1)}%</td>
                    <td className="py-1 px-2 text-right tabular-nums">{(r.specificity * 100).toFixed(1)}%</td>
                    <td className="py-1 pl-2">{r.flag}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      {/* 5. Learning curve */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            5. Learning curve — ROC-AUC vs training size ({ds === "clinic" ? "Clinic exam" : "Health survey"})
          </h2>
          <p className="text-ink-muted">
            Validation ROC-AUC as training data scales from 10% to 100%. Shows diminishing returns
            once enough records are available.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-4">
          {lcModels.map((modelName) => {
            const pts = lcRows.filter((r) => r.model === modelName);
            return (
              <div key={modelName} className="space-y-1.5">
                <p className="type-label-md text-ink">{modelName}</p>
                {pts.map((p) => (
                  <BarRow
                    key={`${modelName}-${p.train_fraction}`}
                    label={`${Math.round(p.train_fraction * 100)}% train (${p.n_train.toLocaleString()} rows)`}
                    value={p.roc_auc}
                    max={1}
                    formatted={`AUC ${p.roc_auc.toFixed(4)} | PR ${p.pr_auc.toFixed(4)}`}
                    emphasis={p.train_fraction >= 0.99}
                  />
                ))}
              </div>
            );
          })}
        </div>
      </section>

      {/* 6. What-If interaction breakdown */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            6. What-If interaction breakdown — single vs combined changes
          </h2>
          <p className="text-ink-muted">
            Model output on the reference high-risk profile when factors change one at a time vs
            together. Non-additive drops reflect interaction features and high-risk plateaus
            (observational associations only, not causal effects).
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2.5">
          {wiRows.map((r) => {
            const sign = r.abs_change_pp > 0 ? "+" : "";
            return (
              <div key={r.key} className="space-y-0.5">
                <div className="flex items-baseline justify-between gap-2">
                  <span className={r.key === "baseline" || r.key.includes("combined") || r.key.includes("all") ? "type-label-md text-ink" : "type-label-sm text-ink"}>
                    {r.label}
                  </span>
                  <span className="type-label-sm text-ink tabular-nums shrink-0">
                    {r.risk_pct.toFixed(1)}% ({r.key === "baseline" ? "baseline" : `${sign}${r.abs_change_pp.toFixed(1)} pp`})
                  </span>
                </div>
                <div className="relative w-full h-3 border border-ink bg-paper">
                  <div
                    className={r.risk_pct >= r.cutoff_pct ? "h-full bg-ink bar-fill" : "h-full bg-home bar-fill"}
                    style={{ width: `${Math.max(0, Math.min(100, r.risk_pct))}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-paper border-r border-ink"
                    style={{ left: `${r.cutoff_pct}%` }}
                    title={`Screening cutoff: ${r.cutoff_pct.toFixed(1)}%`}
                  />
                </div>
              </div>
            );
          })}
          {wiRows[0] && (
            <p className="type-label-sm text-ink-muted pt-1">
              Vertical tick marks the {wiRows[0].cutoff_pct.toFixed(1)}% screening cutoff.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
