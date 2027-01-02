"use client";

import { useState } from "react";
import type {
  PricesCrossPhaseChart,
  PricesDatasetKey,
  PricesHorizonDecayChart,
  PricesLearningCurveChart,
  PricesModelComparisonChart,
  PricesShockRegimesChart,
  PricesWhatIfShocksChart,
} from "../lib/types";

interface PricesChartsProps {
  modelComparison: PricesModelComparisonChart;
  horizonDecay: PricesHorizonDecayChart;
  shockRegimes: PricesShockRegimesChart;
  crossPhase: PricesCrossPhaseChart;
  learningCurve: PricesLearningCurveChart;
  whatIfShocks: PricesWhatIfShocksChart;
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

export function PricesCharts({
  modelComparison,
  horizonDecay,
  shockRegimes,
  crossPhase,
  learningCurve,
  whatIfShocks,
}: PricesChartsProps) {
  const [ds, setDs] = useState<PricesDatasetKey>("uganda");

  const compRows = modelComparison[ds];
  const horizRows = horizonDecay[ds];
  const shockRows = shockRegimes[ds];
  const lcRows = learningCurve[ds];
  const wiRows = whatIfShocks[ds];

  const topComp = compRows.slice(0, 10);
  const maxMase = Math.max(...topComp.map((r) => r.test_mase), 1.0);
  const maxHorizMase = Math.max(
    ...horizRows.flatMap((h) => [h.test_mase, h.snaive_mase]),
    1.0
  );
  const maxOverlapMase = Math.max(...crossPhase.rows.map((r) => r.mase), 1.0);
  const maxLcMase = Math.max(...lcRows.map((r) => r.test_mase), 1.0);

  return (
    <div className="space-y-6">
      {/* Scope selector */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-ink pt-4">
        <span className="type-label-lg text-ink">Interactive evidence charts</span>
        <div className="inline-flex border border-ink" role="tablist" aria-label="Chart dataset">
          {(
            [
              { id: "uganda", label: "Uganda (43 markets)" },
              { id: "east_africa", label: "East Africa (5 countries)" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={ds === tab.id}
              onClick={() => setDs(tab.id)}
              className={`min-h-[44px] px-3 type-label-sm border-r last:border-r-0 border-ink cursor-pointer ${
                ds === tab.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* 1. Model comparison */}
      <section className="space-y-3">
        <div>
          <h2 className="type-label-lg text-ink">
            1. Model leaderboard across 11 families (h=1m MASE, lower is better)
          </h2>
          <p className="text-ink-muted">
            MASE &lt; 1.00 beats the in-sample seasonal-naive scale; global ensembles and single
            gradient-boosted trees lead per-series statistical and linear models.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {topComp.map((r) => (
            <BarRow
              key={r.name}
              label={`${r.name} (${r.family})`}
              value={r.test_mase}
              max={maxMase}
              formatted={`MASE ${r.test_mase.toFixed(4)} | sMAPE ${r.smape.toFixed(1)}%`}
              emphasis={r.family === "Ensemble"}
            />
          ))}
        </div>
        <details className="border border-ink p-3">
          <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
            Data table: all {compRows.length} trained candidates
          </summary>
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Model</th>
                  <th className="py-1 px-2 type-label-md">Family</th>
                  <th className="py-1 px-2 type-label-md text-right">Val MASE</th>
                  <th className="py-1 px-2 type-label-md text-right">Test/Eval MASE</th>
                  <th className="py-1 pl-2 type-label-md text-right">sMAPE %</th>
                </tr>
              </thead>
              <tbody>
                {compRows.map((r) => (
                  <tr key={r.name} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.name}</td>
                    <td className="py-1 px-2">{r.family}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.val_mase.toFixed(4)}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.test_mase.toFixed(4)}</td>
                    <td className="py-1 pl-2 text-right tabular-nums">{r.smape.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      {/* 2. Horizon decay (1m vs 3m vs 6m) */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            2. Multi-horizon forecast decay (1m vs 3m vs 6m test MASE, lower is better)
          </h2>
          <p className="text-ink-muted">
            Champion test MASE compared directly against Seasonal Naive at 1-, 3-, and 6-month
            lead times.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {horizRows.map((h) => (
            <div key={h.horizon} className="border border-ink p-3 space-y-2">
              <p className="type-label-md text-ink">
                HORIZON {h.horizon}M ({h.gain_vs_snaive_pct >= 0 ? `+${h.gain_vs_snaive_pct.toFixed(1)}%` : `${h.gain_vs_snaive_pct.toFixed(1)}%`} vs SNaive)
              </p>
              <BarRow
                label="Champion"
                value={h.test_mase}
                max={maxHorizMase}
                formatted={h.test_mase.toFixed(4)}
                emphasis
              />
              <BarRow
                label="Seasonal Naive"
                value={h.snaive_mase}
                max={maxHorizMase}
                formatted={h.snaive_mase.toFixed(4)}
              />
              <p className="type-label-sm text-ink-muted">
                sMAPE {h.test_smape.toFixed(2)}% | Direction {h.directional_acc_pct.toFixed(1)}%
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Normal vs Shock months & Commodity regimes */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            3. Normal vs shock-month (&gt;=10% jump) &amp; commodity error audit
          </h2>
          <p className="text-ink-muted">
            Forecast error and 80% conformal interval coverage broken down by volatility regime and
            staple group.
          </p>
        </div>
        <div className="overflow-x-auto border border-ink p-3">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Group / Slice</th>
                <th className="py-1 px-2 type-label-md text-right">Rows</th>
                <th className="py-1 px-2 type-label-md text-right">MASE</th>
                <th className="py-1 px-2 type-label-md text-right">SNaive</th>
                <th className="py-1 px-2 type-label-md text-right">Gain</th>
                <th className="py-1 pl-2 type-label-md text-right">80% Cov</th>
              </tr>
            </thead>
            <tbody>
              {shockRows.map((r) => (
                <tr key={`${r.group}-${r.slice}`} className="border-b border-ink/30">
                  <td className="py-1 pr-2">
                    {r.group}: {r.slice}
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {r.n_obs.toLocaleString()}
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.mase.toFixed(4)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.snaive_mase.toFixed(4)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {r.gain_pct >= 0 ? `+${r.gain_pct.toFixed(1)}%` : `${r.gain_pct.toFixed(1)}%`}
                  </td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.coverage_80_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 4. Apples-to-apples Uganda overlap */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            4. Single-country vs 5-country pooled model on identical Uganda test rows (5,106 rows, h=1m)
          </h2>
          <p className="text-ink-muted">
            Evaluating the 5-country East Africa model on the exact same Ugandan test markets and
            dates as the Uganda-only model.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {crossPhase.rows.map((r) => (
            <BarRow
              key={r.model}
              label={r.model.replace(/Phase \d+ /g, "")}
              value={r.mase}
              max={maxOverlapMase}
              formatted={`MASE ${r.mase.toFixed(4)} | sMAPE ${r.smape.toFixed(2)}%`}
              emphasis={!r.model.includes("Baseline")}
            />
          ))}
        </div>
      </section>

      {/* 5. Sample-size learning curve */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            5. Chronological history learning curve (20% to 100% of training window)
          </h2>
          <p className="text-ink-muted">
            Out-of-sample test MASE as historical training depth expands chronologically.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {lcRows.map((r) => (
            <BarRow
              key={r.train_fraction}
              label={`${Math.round(r.train_fraction * 100)}% history (${r.n_train_rows.toLocaleString()} train rows)`}
              value={r.test_mase}
              max={maxLcMase}
              formatted={`Test MASE ${r.test_mase.toFixed(4)} | sMAPE ${r.test_smape.toFixed(2)}%`}
              emphasis={r.train_fraction === 1}
            />
          ))}
        </div>
      </section>

      {/* 6. Shock propagation table */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            6. Counterfactual market shock response ({wiRows[0]?.market} {wiRows[0]?.commodity})
          </h2>
          <p className="text-ink-muted">
            Model point forecast and 80% conformal band under standardized supply and FX shocks.
          </p>
        </div>
        <div className="overflow-x-auto border border-ink p-3">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Scenario</th>
                <th className="py-1 px-2 type-label-md text-right">Forecast</th>
                <th className="py-1 px-2 type-label-md text-right">vs Base</th>
                <th className="py-1 pl-2 type-label-md text-right">80% Band</th>
              </tr>
            </thead>
            <tbody>
              {wiRows.map((r) => (
                <tr key={r.scenario} className="border-b border-ink/30">
                  <td className="py-1 pr-2">{r.scenario}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {r.pred_price.toLocaleString()} {r.currency}
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {r.delta_vs_baseline_pct >= 0
                      ? `+${r.delta_vs_baseline_pct.toFixed(2)}%`
                      : `${r.delta_vs_baseline_pct.toFixed(2)}%`}
                  </td>
                  <td className="py-1 pl-2 text-right tabular-nums">
                    [{r.lower_80.toLocaleString()} .. {r.upper_80.toLocaleString()}]
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
