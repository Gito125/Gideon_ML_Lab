"use client";

import { useState } from "react";
import type {
  ShopColdStartChart,
  ShopCoverageChart,
  ShopDatasetKey,
  ShopDiscoveryVsRepeatChart,
  ShopLearningCurveChart,
  ShopNdcgChart,
  ShopPopularityBiasChart,
} from "../lib/types";

interface ShopChartsProps {
  ndcg: ShopNdcgChart;
  coverage: ShopCoverageChart;
  coldStart: ShopColdStartChart;
  popularityBias: ShopPopularityBiasChart;
  learningCurve: ShopLearningCurveChart;
  discoveryVsRepeat: ShopDiscoveryVsRepeatChart;
}

const LABELS: Record<ShopDatasetKey, string> = {
  retail: "Online retail",
  beauty: "Beauty",
  appliances: "Appliances",
};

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

export function ShopCharts({
  ndcg,
  coverage,
  coldStart,
  popularityBias,
  learningCurve,
  discoveryVsRepeat,
}: ShopChartsProps) {
  const [ds, setDs] = useState<ShopDatasetKey>("retail");

  const ndcgRows = ndcg[ds];
  const covRows = coverage[ds];
  const csRows = coldStart[ds];
  const biasRows = popularityBias[ds];
  const lcRows = learningCurve[ds];
  const drRows = discoveryVsRepeat[ds];

  const maxNdcg = Math.max(...ndcgRows.map((r) => r.ndcg_at_10), 0.01);
  const maxCs = Math.max(...csRows.map((r) => r.ndcg_at_10), 0.01);
  const maxLc = Math.max(...lcRows.map((r) => r.ndcg_at_10), 0.01);
  const maxDr = Math.max(...drRows.flatMap((r) => [r.discovery_ndcg, r.repeat_ndcg]), 0.01);
  const lcModels = Array.from(new Set(lcRows.map((r) => r.model)));

  // Scatter coords for accuracy vs coverage
  const w = 320;
  const h = 220;
  const pad = 36;
  const iw = w - pad * 2;
  const ih = h - pad * 2;
  const maxCov = Math.max(...covRows.map((r) => r.coverage_at_10), 0.35);
  const toX = (cov: number) => pad + (cov / maxCov) * iw;
  const toY = (val: number) => pad + (1 - val / maxNdcg) * ih;

  return (
    <div className="space-y-6">
      <div className="border-t border-ink pt-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="type-label-lg text-ink">Charts by catalogue</p>
          <p className="text-ink-muted">
            Switch between Online retail (dense baskets), Beauty (ultra-sparse) and Appliances
            (2.13M 5-year window).
          </p>
        </div>
        <div className="inline-flex border border-ink" role="tablist" aria-label="Shop dataset">
          {(["retail", "beauty", "appliances"] as const).map((k) => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={ds === k}
              onClick={() => setDs(k)}
              className={`min-h-[44px] px-3 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                ds === k ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
              }`}
            >
              {LABELS[k]}
            </button>
          ))}
        </div>
      </div>

      {/* 1. NDCG@10 vs baselines */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            1. Discovery NDCG@10 vs baselines — {LABELS[ds]} (validation)
          </h2>
          <p className="text-ink-muted">
            Absolute new-item discovery NDCG@10 (higher is better; bars start at 0).
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {ndcgRows.map((r) => (
            <BarRow
              key={r.name}
              label={`${r.name} (${r.family.replace("_", " ")})`}
              value={r.ndcg_at_10}
              max={maxNdcg}
              formatted={r.ndcg_at_10.toFixed(4)}
              emphasis={r.name.includes("XGBoost")}
            />
          ))}
        </div>
        <details className="border border-ink p-3">
          <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
            Data table: NDCG@10 and Recall@10 ({LABELS[ds]})
          </summary>
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Model</th>
                  <th className="py-1 px-2 type-label-md">Family</th>
                  <th className="py-1 px-2 type-label-md text-right">NDCG@10</th>
                  <th className="py-1 pl-2 type-label-md text-right">Recall@10</th>
                </tr>
              </thead>
              <tbody>
                {ndcgRows.map((r) => (
                  <tr key={r.name} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.name}</td>
                    <td className="py-1 px-2">{r.family}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.ndcg_at_10.toFixed(5)}</td>
                    <td className="py-1 pl-2 text-right tabular-nums">{r.recall_at_10.toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      {/* 2. Accuracy vs catalogue coverage */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            2. Accuracy vs catalogue coverage — {LABELS[ds]}
          </h2>
          <p className="text-ink-muted">
            X-axis: share of catalogue recommended at least once (Coverage@10). Y-axis: Discovery
            NDCG@10. Blue square = Two-Stage XGBoost Hybrid LTR.
          </p>
        </div>
        <div className="border border-ink p-3 flex flex-col md:flex-row gap-6 items-start">
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full max-w-[320px] h-auto shrink-0"
            role="img"
            aria-label={`Accuracy vs catalogue coverage scatter for ${LABELS[ds]}`}
          >
            <rect x={pad} y={pad} width={iw} height={ih} fill="none" stroke="var(--color-ink)" strokeWidth="1" />
            {covRows.map((r) => {
              const isChamp = r.name.includes("XGBoost");
              return (
                <g key={r.name}>
                  {isChamp ? (
                    <rect
                      x={toX(r.coverage_at_10) - 5}
                      y={toY(r.ndcg_at_10) - 5}
                      width="10"
                      height="10"
                      fill="var(--color-home)"
                      stroke="var(--color-ink)"
                      strokeWidth="1"
                    />
                  ) : (
                    <circle
                      cx={toX(r.coverage_at_10)}
                      cy={toY(r.ndcg_at_10)}
                      r="4"
                      fill="var(--color-paper)"
                      stroke="var(--color-ink)"
                      strokeWidth="1.5"
                    />
                  )}
                </g>
              );
            })}
            <text x={pad} y={h - 10} fontSize="10" fill="var(--color-ink)">
              0%
            </text>
            <text x={w - pad} y={h - 10} textAnchor="end" fontSize="10" fill="var(--color-ink)">
              {(maxCov * 100).toFixed(0)}% cov
            </text>
            <text x={pad - 6} y={pad + 4} textAnchor="end" fontSize="10" fill="var(--color-ink)">
              {maxNdcg.toFixed(3)}
            </text>
            <text x={pad - 6} y={h - pad} textAnchor="end" fontSize="10" fill="var(--color-ink)">
              0
            </text>
          </svg>
          <div className="w-full overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Model</th>
                  <th className="py-1 px-2 type-label-md text-right">NDCG@10</th>
                  <th className="py-1 px-2 type-label-md text-right">Coverage@10</th>
                  <th className="py-1 pl-2 type-label-md text-right">Gini</th>
                </tr>
              </thead>
              <tbody>
                {covRows.map((r) => (
                  <tr key={r.name} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.name}</td>
                    <td className="py-1 px-2 text-right tabular-nums">{r.ndcg_at_10.toFixed(4)}</td>
                    <td className="py-1 px-2 text-right tabular-nums">
                      {(r.coverage_at_10 * 100).toFixed(1)}%
                    </td>
                    <td className="py-1 pl-2 text-right tabular-nums">{r.exposure_gini.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* 3. Cold-start groups */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            3. Cold-start shopper groups — {LABELS[ds]} (champion on test)
          </h2>
          <p className="text-ink-muted">
            Discovery NDCG@10 across shopper history tiers (higher is better; bars start at 0).
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {csRows.map((r) => (
            <BarRow
              key={r.group}
              label={`${r.group} (n=${r.n_users.toLocaleString()})`}
              value={r.ndcg_at_10}
              max={maxCs}
              formatted={`${r.ndcg_at_10.toFixed(4)} NDCG | ${(r.hit_rate_at_10 * 100).toFixed(1)}% hit`}
            />
          ))}
        </div>
      </section>

      {/* 4. Popularity bias */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            4. Popularity bias &amp; long-tail exposure — {LABELS[ds]} (test)
          </h2>
          <p className="text-ink-muted">
            Exposure Gini (0 = uniform, 1 = winner-take-all; lower is less concentrated) and
            long-tail share.
          </p>
        </div>
        <div className="overflow-x-auto border border-ink p-3">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Model</th>
                <th className="py-1 px-2 type-label-md text-right">Coverage@10</th>
                <th className="py-1 px-2 type-label-md text-right">Exposure Gini</th>
                <th className="py-1 pl-2 type-label-md text-right">Long-tail share</th>
              </tr>
            </thead>
            <tbody>
              {biasRows.map((r) => (
                <tr key={r.model_name} className="border-b border-ink/30">
                  <td className="py-1 pr-2">{r.model_name}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {(r.coverage_at_10 * 100).toFixed(2)}%
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.exposure_gini.toFixed(4)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">
                    {(r.long_tail_share * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5. Learning curve */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            5. Learning curve — Discovery NDCG@10 vs history fraction ({LABELS[ds]})
          </h2>
          <p className="text-ink-muted">
            How Discovery NDCG@10 changes as more historical interaction events are retained (20% to
            100% of training history).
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
                    key={`${modelName}-${p.fraction}`}
                    label={`${Math.round(p.fraction * 100)}% history (${p.events.toLocaleString()} events)`}
                    value={p.ndcg_at_10}
                    max={maxLc}
                    formatted={`${p.ndcg_at_10.toFixed(4)} NDCG | ${(p.coverage_at_10 * 100).toFixed(1)}% cov`}
                    emphasis={modelName.includes("XGBoost") || p.fraction >= 0.99}
                  />
                ))}
              </div>
            );
          })}
        </div>
      </section>

      {/* 6. Discovery vs Repeat-Inclusive NDCG@10 */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            6. New-item discovery vs repeat-inclusive NDCG@10 — {LABELS[ds]} (test)
          </h2>
          <p className="text-ink-muted">
            Comparing strict new-item discovery (items the shopper has never bought before) against
            repeat-inclusive ranking (which also credits re-purchases).
          </p>
        </div>
        <div className="border border-ink p-3 space-y-3">
          {drRows.map((r) => (
            <div key={r.model} className="space-y-1.5 border-b last:border-b-0 border-ink/30 pb-2.5 last:pb-0">
              <p className="type-label-md text-ink">{r.model}</p>
              <BarRow
                label="Discovery NDCG@10 (new items only)"
                value={r.discovery_ndcg}
                max={maxDr}
                formatted={r.discovery_ndcg.toFixed(4)}
                emphasis
              />
              <BarRow
                label="Repeat-inclusive NDCG@10"
                value={r.repeat_ndcg}
                max={maxDr}
                formatted={r.repeat_ndcg.toFixed(4)}
              />
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
