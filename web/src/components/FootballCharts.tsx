"use client";

import type {
  CrossPhaseChart,
  FeatureImportanceChart,
  FootballMatchweekRaceChart,
  FootballOutcomeMixChart,
  LeagueTableChart,
  ModelComparisonChart,
  ReliabilityChart,
} from "../lib/types";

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
    <div className="space-y-1">
      <div className="flex items-baseline justify-between gap-2">
        <span className={emphasis ? "type-label-md text-ink" : "type-label-sm text-ink"}>
          {label}
        </span>
        <span className="type-label-md text-ink tabular-nums shrink-0">{formatted}</span>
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

export function ModelComparisonSection({ data }: { data: ModelComparisonChart }) {
  const maxLL = Math.max(...data.test_showdown.map((r) => r.log_loss), 1.15);
  const maxBrier = Math.max(...data.test_showdown.map((r) => r.brier), 0.7);

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">
          1. Champion vs baselines vs bookmakers (2025-26 test, 380 matches)
        </h2>
        <p className="text-ink-muted">
          Log loss and 3-class Brier score (lower is better; bars start at 0).
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="space-y-3 border border-ink p-3">
          <p className="type-label-md text-ink">Test log loss (lower is better)</p>
          {data.test_showdown.map((r) => (
            <BarRow
              key={r.name}
              label={r.name}
              value={r.log_loss}
              max={maxLL}
              formatted={r.log_loss.toFixed(4)}
              emphasis={r.group === "champion"}
            />
          ))}
        </div>

        <div className="space-y-3 border border-ink p-3">
          <p className="type-label-md text-ink">Test 3-class Brier (0 to 2, lower is better)</p>
          {data.test_showdown.map((r) => (
            <BarRow
              key={r.name}
              label={r.name}
              value={r.brier}
              max={maxBrier}
              formatted={r.brier.toFixed(4)}
              emphasis={r.group === "champion"}
            />
          ))}
        </div>
      </div>

      <details className="border border-ink p-3">
        <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
          Data table: test showdown and 2024-25 validation leaderboard
        </summary>
        <div className="overflow-x-auto pt-2 space-y-4">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-3 type-label-md">Model (2025-26 test)</th>
                <th className="py-1 px-2 type-label-md text-right">Log loss</th>
                <th className="py-1 px-2 type-label-md text-right">Brier</th>
                <th className="py-1 pl-2 type-label-md text-right">ECE</th>
              </tr>
            </thead>
            <tbody>
              {data.test_showdown.map((r) => (
                <tr key={r.name} className="border-b border-ink/30">
                  <td className="py-1 pr-3">{r.name}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.log_loss.toFixed(5)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.brier.toFixed(5)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.ece.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <p className="text-ink-muted">{data.omitted_note}</p>

          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-3 type-label-md">Model (2024-25 validation)</th>
                <th className="py-1 px-2 type-label-md text-right">Log loss</th>
                <th className="py-1 px-2 type-label-md text-right">Brier</th>
                <th className="py-1 pl-2 type-label-md text-right">ECE</th>
              </tr>
            </thead>
            <tbody>
              {data.val_leaderboard.map((r) => (
                <tr key={r.name} className="border-b border-ink/30">
                  <td className="py-1 pr-3">{r.name}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.log_loss.toFixed(5)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.brier.toFixed(5)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.ece.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function ReliabilitySection({ data }: { data: ReliabilityChart }) {
  const size = 280;
  const pad = 36;
  const inner = size - pad * 2;
  const toX = (p: number) => pad + p * inner;
  const toY = (p: number) => pad + (1 - p) * inner;

  const polylinePoints = data.bins
    .map((b) => `${toX(b.mean_pred).toFixed(1)},${toY(b.empirical_freq).toFixed(1)}`)
    .join(" ");

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">
          2. Reliability curve (2025-26 test, macro ECE {data.macro_ece.toFixed(4)})
        </h2>
        <p className="text-ink-muted">
          Predicted probability vs observed outcome rate across 10 equal-width bins (dashed line is
          perfect calibration; lower ECE is better).
        </p>
      </div>

      <div className="border border-ink p-3 flex flex-col md:flex-row gap-6 items-start">
        <svg
          viewBox={`0 0 ${size} ${size}`}
          className="w-full max-w-[280px] h-auto shrink-0"
          role="img"
          aria-label={`Reliability curve with macro ECE ${data.macro_ece.toFixed(4)}`}
        >
          <rect
            x={pad}
            y={pad}
            width={inner}
            height={inner}
            fill="none"
            stroke="var(--color-ink)"
            strokeWidth="1"
          />
          {/* Perfect calibration diagonal */}
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="var(--color-ink-muted)"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <polyline
            fill="none"
            stroke="var(--color-home)"
            strokeWidth="2"
            points={polylinePoints}
          />
          {data.bins.map((b) => (
            <g key={b.bin}>
              <circle
                cx={toX(b.mean_pred)}
                cy={toY(b.empirical_freq)}
                r="4"
                fill="var(--color-home)"
                stroke="var(--color-ink)"
                strokeWidth="1"
              />
            </g>
          ))}
          {[0, 0.5, 1].map((tick) => (
            <g key={tick}>
              <text
                x={toX(tick)}
                y={size - 12}
                textAnchor="middle"
                fontSize="10"
                fill="var(--color-ink)"
              >
                {Math.round(tick * 100)}%
              </text>
              <text
                x={pad - 8}
                y={toY(tick) + 3}
                textAnchor="end"
                fontSize="10"
                fill="var(--color-ink)"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          ))}
          <text
            x={size / 2}
            y={size - 1}
            textAnchor="middle"
            fontSize="9"
            fill="var(--color-ink-muted)"
          >
            Predicted probability
          </text>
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
              {data.bins.map((b) => (
                <tr key={b.bin} className="border-b border-ink/30">
                  <td className="py-1 pr-2">{b.bin}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {(b.mean_pred * 100).toFixed(1)}%
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {(b.empirical_freq * 100).toFixed(1)}%
                  </td>
                  <td className="py-1 pl-2 text-right tabular-nums">{b.count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

export function LeagueTableSection({ data }: { data: LeagueTableChart }) {
  const maxPts = 95;
  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">
          3. Predicted vs real 2025-26 league table (10,000 Monte Carlo runs)
        </h2>
        <p className="text-ink-muted">
          Blue bar = expected points; ink marker = actual points finished (bars start at 0).
        </p>
      </div>

      <div className="border border-ink p-3 space-y-2">
        {data.rows.map((r) => {
          const expPct = (r.exp_points / maxPts) * 100;
          const actPct = (r.actual_points / maxPts) * 100;
          return (
            <div key={r.team} className="space-y-0.5">
              <div className="flex items-baseline justify-between gap-2">
                <span className="type-label-sm text-ink">
                  {r.sim_rank}. {r.team}
                </span>
                <span className="type-label-sm text-ink tabular-nums shrink-0">
                  Exp {r.exp_points.toFixed(1)} | Real {r.actual_points} (#{r.actual_rank})
                </span>
              </div>
              <div className="relative w-full h-3 border border-ink bg-paper">
                <div className="h-full bg-home/80 bar-fill" style={{ width: `${expPct}%` }} />
                <div
                  className="absolute top-0 bottom-0 w-1 bg-ink"
                  style={{ left: `calc(${actPct}% - 2px)` }}
                  title={`Actual: ${r.actual_points} pts`}
                />
              </div>
            </div>
          );
        })}
      </div>

      <details className="border border-ink p-3">
        <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
          Data table: 2025-26 expected vs actual points
        </summary>
        <div className="overflow-x-auto pt-2">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Sim #</th>
                <th className="py-1 px-2 type-label-md">Club</th>
                <th className="py-1 px-2 type-label-md text-right">Exp pts</th>
                <th className="py-1 px-2 type-label-md text-right">5th-95th</th>
                <th className="py-1 px-2 type-label-md text-right">Real pts</th>
                <th className="py-1 pl-2 type-label-md text-right">Real #</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.team} className="border-b border-ink/30">
                  <td className="py-1 pr-2 tabular-nums">{r.sim_rank}</td>
                  <td className="py-1 px-2">{r.team}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.exp_points.toFixed(1)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {r.pts_p05}-{r.pts_p95}
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.actual_points}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.actual_rank}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function FeatureImportanceSection({ data }: { data: FeatureImportanceChart }) {
  const maxImp = Math.max(...data.rows.map((r) => Math.max(0, r.importance)), 0.01);

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">4. Top pre-match feature importance</h2>
        <p className="text-ink-muted">{data.model_note}</p>
      </div>

      <div className="border border-ink p-3 space-y-2.5">
        {data.rows.map((r) => (
          <BarRow
            key={r.feature}
            label={r.label}
            value={Math.max(0, r.importance)}
            max={maxImp}
            formatted={`+${r.importance.toFixed(4)}`}
          />
        ))}
      </div>

      <details className="border border-ink p-3">
        <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
          Data table: permutation importance values
        </summary>
        <div className="overflow-x-auto pt-2">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Feature</th>
                <th className="py-1 px-2 type-label-md text-right">Mean log-loss drop</th>
                <th className="py-1 pl-2 type-label-md text-right">Std</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.feature} className="border-b border-ink/30">
                  <td className="py-1 pr-2">{r.label}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.importance.toFixed(5)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.std.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function CrossPhaseSection({ data }: { data: CrossPhaseChart }) {
  const maxLL = Math.max(...data.rows.map((r) => r.test_log_loss), 1.05);

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">5. Does more history help?</h2>
        <p className="text-ink-muted">
          Locked 2025-26 test log loss (lower is better) across 5-, 10-, and 20-season training
          windows.
        </p>
      </div>

      <div className="border border-ink p-3 space-y-3">
        {data.rows.map((r, i) => (
          <BarRow
            key={r.history}
            label={`${r.history} - ${r.champion}`}
            value={r.test_log_loss}
            max={maxLL}
            formatted={`${r.test_log_loss.toFixed(4)} LL | ${r.sim_points_mae.toFixed(2)} pts MAE`}
            emphasis={i === data.rows.length - 1}
          />
        ))}
      </div>

      <details className="border border-ink p-3">
        <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
          Data table: historical window comparison
        </summary>
        <div className="overflow-x-auto pt-2">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Window</th>
                <th className="py-1 px-2 type-label-md">Champion</th>
                <th className="py-1 px-2 type-label-md text-right">Test LL</th>
                <th className="py-1 px-2 type-label-md text-right">Test Brier</th>
                <th className="py-1 px-2 type-label-md text-right">ECE</th>
                <th className="py-1 pl-2 type-label-md text-right">Table MAE</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.history} className="border-b border-ink/30">
                  <td className="py-1 pr-2">{r.history}</td>
                  <td className="py-1 px-2">{r.champion}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.test_log_loss.toFixed(5)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.test_brier.toFixed(5)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.test_ece.toFixed(5)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.sim_points_mae.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function MatchweekRaceSection({ data }: { data: FootballMatchweekRaceChart }) {
  const pts = data.points;
  const w = 520;
  const h = 220;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const allVals = pts.flatMap((p) => [p.champion_ll, p.bookmaker_ll, p.prior_ll]);
  const minY = Math.max(0.8, Math.floor((Math.min(...allVals) - 0.03) * 20) / 20);
  const maxY = Math.ceil((Math.max(...allVals) + 0.03) * 20) / 20;
  const maxMd = Math.max(...pts.map((p) => p.matchday), 38);

  const toX = (md: number) => padL + ((md - 1) / Math.max(1, maxMd - 1)) * iw;
  const toY = (v: number) => padT + (1 - (v - minY) / Math.max(0.01, maxY - minY)) * ih;

  const champPoly = pts.map((p) => `${toX(p.matchday).toFixed(1)},${toY(p.champion_ll).toFixed(1)}`).join(" ");
  const bookPoly = pts.map((p) => `${toX(p.matchday).toFixed(1)},${toY(p.bookmaker_ll).toFixed(1)}`).join(" ");
  const priorPoly = pts.map((p) => `${toX(p.matchday).toFixed(1)},${toY(p.prior_ll).toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">
          6. Matchweek 1-38 cumulative log-loss race (2025-26 test)
        </h2>
        <p className="text-ink-muted">
          Running average log loss after each matchweek (lower is better). Shows how closely the
          champion tracks the betting market across the full season.
        </p>
      </div>

      <div className="border border-ink p-3 space-y-3">
        <div className="flex flex-wrap gap-4 type-label-sm text-ink">
          <span>
            <span className="inline-block w-4 border-t-2 border-home align-middle mr-1.5" />
            Champion ({last ? last.champion_ll.toFixed(4) : "-"})
          </span>
          <span>
            <span className="inline-block w-4 border-t-2 border-dashed border-ink align-middle mr-1.5" />
            Bookmakers ({last ? last.bookmaker_ll.toFixed(4) : "-"})
          </span>
          <span>
            <span className="inline-block w-4 border-t-2 border-dotted border-ink-muted align-middle mr-1.5" />
            Prior floor ({last ? last.prior_ll.toFixed(4) : "-"})
          </span>
        </div>

        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-auto"
          role="img"
          aria-label="Matchweek 1 to 38 cumulative log loss comparing champion, bookmakers, and prior floor"
        >
          <rect x={padL} y={padT} width={iw} height={ih} fill="none" stroke="var(--color-ink)" strokeWidth="1" />
          {[minY, (minY + maxY) / 2, maxY].map((t) => (
            <g key={t}>
              <line x1={padL} y1={toY(t)} x2={w - padR} y2={toY(t)} stroke="var(--color-ink)" strokeOpacity="0.15" />
              <text x={padL - 6} y={toY(t) + 3} textAnchor="end" fontSize="10" fill="var(--color-ink)">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {[1, 10, 19, 29, 38].map((md) => (
            <text key={md} x={toX(md)} y={h - 8} textAnchor="middle" fontSize="10" fill="var(--color-ink)">
              MW {md}
            </text>
          ))}
          <polyline fill="none" stroke="var(--color-ink-muted)" strokeWidth="1.5" strokeDasharray="2 3" points={priorPoly} />
          <polyline fill="none" stroke="var(--color-ink)" strokeWidth="1.75" strokeDasharray="6 3" points={bookPoly} />
          <polyline fill="none" stroke="var(--color-home)" strokeWidth="2.25" points={champPoly} />
        </svg>
      </div>

      <details className="border border-ink p-3">
        <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
          Data table: cumulative log loss by matchweek
        </summary>
        <div className="overflow-x-auto pt-2 max-h-60">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">MW</th>
                <th className="py-1 px-2 type-label-md text-right">Matches</th>
                <th className="py-1 px-2 type-label-md text-right">Champion LL</th>
                <th className="py-1 px-2 type-label-md text-right">Bookmaker LL</th>
                <th className="py-1 pl-2 type-label-md text-right">Prior LL</th>
              </tr>
            </thead>
            <tbody>
              {pts.map((p) => (
                <tr key={p.matchday} className="border-b border-ink/30">
                  <td className="py-1 pr-2 tabular-nums">{p.matchday}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{p.n_matches}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{p.champion_ll.toFixed(4)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{p.bookmaker_ll.toFixed(4)}</td>
                  <td className="py-1 pl-2 text-right tabular-nums">{p.prior_ll.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function OutcomeMixSection({ data }: { data: FootballOutcomeMixChart }) {
  const maxPct = Math.max(
    ...data.rows.flatMap((r) => [r.actual_pct, r.avg_prob_pct, r.argmax_pct]),
    65,
  );

  return (
    <section className="space-y-4 border-t border-ink pt-4">
      <div>
        <h2 className="type-label-lg text-ink">
          7. Predicted vs actual outcome mix (why argmax collapses draws)
        </h2>
        <p className="text-ink-muted">
          Average predicted probability matches the real 2025-26 H/D/A split closely, while picking
          only the single highest class (argmax) almost never picks a draw.
        </p>
      </div>

      <div className="border border-ink p-3 grid grid-cols-1 md:grid-cols-3 gap-4">
        {data.rows.map((r) => (
          <div key={r.outcome} className="space-y-2 border border-ink/40 p-2.5">
            <p className="type-label-md text-ink">{r.outcome}</p>
            <BarRow label="Actual share" value={r.actual_pct} max={maxPct} formatted={`${r.actual_pct.toFixed(1)}%`} />
            <BarRow
              label="Avg predicted prob"
              value={r.avg_prob_pct}
              max={maxPct}
              formatted={`${r.avg_prob_pct.toFixed(1)}%`}
              emphasis
            />
            <BarRow label="Argmax picks" value={r.argmax_pct} max={maxPct} formatted={`${r.argmax_pct.toFixed(1)}%`} />
          </div>
        ))}
      </div>
    </section>
  );
}
