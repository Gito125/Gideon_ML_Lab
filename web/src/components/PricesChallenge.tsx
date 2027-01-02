"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import {
  isInsideBand,
  judgeRound,
  scaledPriceError,
  shuffleItems,
  type RoundVerdict,
} from "../lib/scoring";
import type {
  PriceHistoryPoint,
  PricesCase,
  PricesCasesFile,
  PricesDatasetKey,
  PricesSummaryFile,
} from "../lib/types";

interface PricesChallengeProps {
  dataset: PricesDatasetKey;
  onChangeDataset: (ds: PricesDatasetKey) => void;
  summary: PricesSummaryFile;
  onExitToSimulate: (prefill?: { dataset: PricesDatasetKey; series_id: string }) => void;
}

interface CompletedPricesRound {
  record: PricesCase;
  userPrice: number;
  modelPrice: number;
  userMase: number;
  modelMase: number;
  inside80: boolean;
  verdict: RoundVerdict;
}

const VERDICT_TEXT: Record<RoundVerdict, string> = {
  user: "Your call was closer",
  model: "The model was closer",
  even: "Even",
};

function formatPrice(val: number, currency: string): string {
  const digits = val >= 100 ? 0 : 2;
  return `${val.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} ${currency}`;
}

export function PriceSparkline({
  history,
  currency,
  callPrice,
  revealed,
}: {
  history: PriceHistoryPoint[];
  currency: string;
  callPrice?: number;
  revealed?: {
    modelPrice: number;
    lower80: number;
    upper80: number;
    actualPrice: number;
  };
}) {
  if (history.length === 0) return null;
  const w = 360;
  const h = 128;
  const padX = 14;
  const padY = 16;

  const extraVals = [
    ...(typeof callPrice === "number" ? [callPrice] : []),
    ...(revealed
      ? [revealed.modelPrice, revealed.lower80, revealed.upper80, revealed.actualPrice]
      : []),
  ];
  const allPrices = [...history.map((p) => p.price), ...extraVals];
  const minP = Math.min(...allPrices);
  const maxP = Math.max(...allPrices);
  const span = Math.max(maxP - minP, Math.max(minP * 0.1, 1));
  const lo = Math.max(0, minP - span * 0.12);
  const hi = maxP + span * 0.12;

  const totalSteps = Math.max(history.length, 2);
  const xFor = (idx: number) => padX + (idx / totalSteps) * (w - padX * 2);
  const yFor = (val: number) => padY + (1 - (val - lo) / Math.max(hi - lo, 1e-6)) * (h - padY * 2);

  const poly = history
    .map((pt, idx) => `${xFor(idx).toFixed(1)},${yFor(pt.price).toFixed(1)}`)
    .join(" ");
  const lastIdx = history.length - 1;
  const nextX = xFor(totalSteps);

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between type-label-sm text-ink-muted">
        <span>{history[0]?.date}</span>
        <span>
          Range: {formatPrice(minP, currency)} to {formatPrice(maxP, currency)}
        </span>
        <span>{history[lastIdx]?.date} (+1m)</span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto border border-ink bg-paper"
        role="img"
        aria-label={`Pre-cutoff monthly price history from ${history[0]?.date} to ${history[lastIdx]?.date}`}
      >
        <line
          x1={xFor(lastIdx)}
          y1={padY / 2}
          x2={xFor(lastIdx)}
          y2={h - padY / 2}
          stroke="var(--color-ink-muted)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
        <polyline fill="none" stroke="var(--color-ink)" strokeWidth="2" points={poly} />
        <circle
          cx={xFor(lastIdx)}
          cy={yFor(history[lastIdx].price)}
          r="3.5"
          fill="var(--color-ink)"
        />
        {typeof callPrice === "number" && (
          <>
            <line
              x1={xFor(lastIdx)}
              y1={yFor(history[lastIdx].price)}
              x2={nextX}
              y2={yFor(callPrice)}
              stroke="var(--color-home)"
              strokeWidth="1.5"
              strokeDasharray="3 2"
            />
            <rect
              x={nextX - 3.5}
              y={yFor(callPrice) - 3.5}
              width="7"
              height="7"
              fill="var(--color-home)"
              stroke="var(--color-ink)"
              strokeWidth="1"
            />
          </>
        )}
        {revealed && (
          <>
            <line
              x1={nextX}
              y1={yFor(revealed.upper80)}
              x2={nextX}
              y2={yFor(revealed.lower80)}
              stroke="var(--color-draw)"
              strokeWidth="4"
            />
            <circle
              cx={nextX}
              cy={yFor(revealed.modelPrice)}
              r="4"
              fill="var(--color-draw)"
              stroke="var(--color-ink)"
              strokeWidth="1"
            />
            <circle
              cx={nextX}
              cy={yFor(revealed.actualPrice)}
              r="4.5"
              fill="var(--color-away)"
              stroke="var(--color-ink)"
              strokeWidth="1.5"
            />
          </>
        )}
      </svg>
      <div className="flex flex-wrap gap-x-3 gap-y-1 type-label-sm text-ink">
        <span className="inline-flex items-center gap-1">
          <span className="w-2.5 h-2.5 bg-ink inline-block" aria-hidden="true" /> History
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2.5 h-2.5 bg-home border border-ink inline-block" aria-hidden="true" />{" "}
          Your call
        </span>
        {revealed && (
          <>
            <span className="inline-flex items-center gap-1">
              <span
                className="w-2.5 h-2.5 bg-draw border border-ink inline-block"
                aria-hidden="true"
              />{" "}
              Model + 80% band
            </span>
            <span className="inline-flex items-center gap-1">
              <span
                className="w-2.5 h-2.5 bg-away border border-ink inline-block"
                aria-hidden="true"
              />{" "}
              Actual
            </span>
          </>
        )}
      </div>
    </div>
  );
}

export function PricesChallenge({
  dataset,
  onChangeDataset,
  summary,
  onExitToSimulate,
}: PricesChallengeProps) {
  const [casesData, setCasesData] = useState<PricesCasesFile | null>(null);
  const [loadedDataset, setLoadedDataset] = useState<PricesDatasetKey | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [deck, setDeck] = useState<PricesCase[]>([]);
  const [cursor, setCursor] = useState(0);
  const [roundStep, setRoundStep] = useState<3 | 5 | 10>(5);
  const [targetRounds, setTargetRounds] = useState<number>(5);

  const [pctDelta, setPctDelta] = useState<number>(0);
  const [callTouched, setCallTouched] = useState(false);
  const [revealed, setRevealed] = useState<CompletedPricesRound | null>(null);
  const [history, setHistory] = useState<CompletedPricesRound[]>([]);
  const [showSummary, setShowSummary] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`/data/prices/cases_${dataset}.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load market cases (${res.status})`);
        return res.json() as Promise<PricesCasesFile>;
      })
      .then((data) => {
        if (!active) return;
        setCasesData(data);
        setLoadedDataset(dataset);
        setLoadError(null);
        setDeck(shuffleItems(data.cases));
        setCursor(0);
        setHistory([]);
        setRevealed(null);
        setShowSummary(false);
        setPctDelta(0);
        setCallTouched(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load market cases.");
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  const currentCase = loadedDataset === dataset ? (deck[cursor] ?? null) : null;
  const dsSummary = summary.datasets[dataset];

  const userCalledPrice = currentCase
    ? Math.max(0.01, Number((currentCase.origin_price * (1 + pctDelta / 100)).toFixed(2)))
    : 0;

  const totals = useMemo(() => {
    let userWins = 0;
    let modelWins = 0;
    let evens = 0;
    let uSum = 0;
    let mSum = 0;
    let covered = 0;
    for (const r of history) {
      if (r.verdict === "user") userWins += 1;
      else if (r.verdict === "model") modelWins += 1;
      else evens += 1;
      uSum += r.userMase;
      mSum += r.modelMase;
      if (r.inside80) covered += 1;
    }
    const n = history.length;
    return {
      userWins,
      modelWins,
      evens,
      userAvgMase: n > 0 ? uSum / n : 0,
      modelAvgMase: n > 0 ? mSum / n : 0,
      cov80Pct: n > 0 ? (covered / n) * 100 : 0,
    };
  }, [history]);

  function handleSealCall() {
    if (!currentCase || revealed || !callTouched) return;
    const uMase = scaledPriceError(
      userCalledPrice,
      currentCase.actual_price,
      currentCase.series_seasonal_scale
    );
    const mMase = scaledPriceError(
      currentCase.model_pred_price,
      currentCase.actual_price,
      currentCase.series_seasonal_scale
    );
    const verdict = judgeRound(uMase, mMase);
    const inside80 = isInsideBand(
      currentCase.actual_price,
      currentCase.lower_80,
      currentCase.upper_80
    );
    const round: CompletedPricesRound = {
      record: currentCase,
      userPrice: userCalledPrice,
      modelPrice: currentCase.model_pred_price,
      userMase: uMase,
      modelMase: mMase,
      inside80,
      verdict,
    };
    setRevealed(round);
    setHistory((prev) => [...prev, round]);
  }

  function handleNextCase() {
    if (history.length >= targetRounds) {
      setShowSummary(true);
      setRevealed(null);
      return;
    }
    const nextIdx = cursor + 1 < deck.length ? cursor + 1 : 0;
    setCursor(nextIdx);
    setRevealed(null);
    setPctDelta(0);
    setCallTouched(false);
  }

  function handlePlayMore() {
    setShowSummary(false);
    setTargetRounds((t) => t + roundStep);
    const nextIdx = cursor + 1 < deck.length ? cursor + 1 : 0;
    setCursor(nextIdx);
    setRevealed(null);
    setPctDelta(0);
    setCallTouched(false);
  }

  function handleSelectRoundLength(n: 3 | 5 | 10) {
    setRoundStep(n);
    setTargetRounds(n);
  }

  if (loadError) {
    return (
      <div className="border border-ink p-4 space-y-2">
        <p className="type-label-md text-ink">{loadError}</p>
        <button
          type="button"
          onClick={() => onChangeDataset(dataset)}
          className="min-h-[44px] px-4 border border-ink type-label-md cursor-pointer"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!currentCase) {
    return (
      <div className="space-y-3" aria-busy="true" aria-label="Loading market test windows">
        <div className="h-6 border border-ink bg-ink/10 w-2/3" />
        <div className="h-28 border border-ink bg-ink/10 w-full" />
        <div className="h-28 border border-ink bg-ink/10 w-full" />
      </div>
    );
  }

  if (showSummary) {
    const overall = judgeRound(totals.userAvgMase, totals.modelAvgMase);
    return (
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-3">
          <p className="type-label-lg text-ink">
            SESSION END / {dsSummary.label.toUpperCase()} ({history.length} ROUNDS)
          </p>
          <button
            type="button"
            onClick={() => onExitToSimulate()}
            className="min-h-[44px] px-3 border border-ink type-label-md cursor-pointer hover:bg-ink/10"
          >
            Back to Simulate
          </button>
        </div>

        <div className="pt-1">
          <span className="verdict-stamp type-verdict">
            {overall === "user"
              ? "Lower MASE: You"
              : overall === "model"
                ? "Lower MASE: Model"
                : "Even on MASE"}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-ink p-4 space-y-1">
            <p className="type-label-sm text-ink-muted">ROUNDS CLOSER</p>
            <p className="type-brier-lg text-ink">
              You {totals.userWins} - {totals.modelWins} Model
            </p>
            {totals.evens > 0 && (
              <p className="type-label-sm text-ink-muted">Even: {totals.evens}</p>
            )}
          </div>
          <div className="border border-ink p-4 space-y-1">
            <p className="type-label-sm text-ink-muted">AVERAGE SCALED ERROR (MASE, LOWER WINS)</p>
            <p className="type-brier-lg text-ink">
              {totals.userAvgMase.toFixed(3)} vs {totals.modelAvgMase.toFixed(3)}
            </p>
            <p className="type-label-sm text-ink-muted">
              Model 80% conformal band hit rate this session: {totals.cov80Pct.toFixed(0)}%
            </p>
          </div>
        </div>

        <div className="border border-ink p-3 text-ink space-y-1">
          <p className="type-label-sm text-ink-muted">
            FULL LOCKED 2025-2026 TEST SET ({dsSummary.n_test.toLocaleString()} FORECAST WINDOWS)
          </p>
          <p className="type-label-md">
            Model MASE {dsSummary.test_mase.toFixed(4)} (sMAPE {dsSummary.test_smape.toFixed(2)}%)
            | Seasonal Naive MASE {dsSummary.snaive_mase.toFixed(4)} | 80% band coverage{" "}
            {dsSummary.coverage_80_pct.toFixed(1)}%
          </p>
          {casesData && (
            <p className="type-label-sm text-ink-muted">
              Drawn at random (seed {casesData.meta.seed}) from {casesData.verified_full_test.n_test.toLocaleString()} held-out records.
            </p>
          )}
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={handlePlayMore}
            className="min-h-[44px] px-5 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
          >
            Play more
          </button>
          <Link
            href="/prices/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink border border-ink type-label-md inline-flex items-center hover:bg-ink/10"
          >
            See the documentation
          </Link>
        </div>
      </div>
    );
  }

  const roundNumber = revealed ? history.length : history.length + 1;
  const snaiveDeltaPct = Math.max(
    -45,
    Math.min(
      65,
      Math.round((currentCase.seasonal_naive_price / currentCase.origin_price - 1) * 100)
    )
  );

  return (
    <div className="space-y-3">
      {/* Top bar */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-ink pb-2">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="type-label-md md:type-label-lg text-ink">You vs Model vs Reality</span>
          <span className="type-label-sm text-ink-muted tabular-nums">
            R{roundNumber}/{targetRounds} | {totals.userWins}-{totals.modelWins}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex border border-ink" role="tablist" aria-label="Prices dataset">
            {(
              [
                { id: "uganda", label: "Uganda" },
                { id: "east_africa", label: "East Africa" },
              ] as const
            ).map((d) => (
              <button
                key={d.id}
                type="button"
                role="tab"
                aria-selected={dataset === d.id}
                onClick={() => onChangeDataset(d.id)}
                className={`min-h-[44px] px-2.5 type-label-sm border-r last:border-r-0 border-ink cursor-pointer ${
                  dataset === d.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          {history.length === 0 && !revealed && (
            <div className="hidden sm:inline-flex border border-ink" role="group" aria-label="Rounds">
              {([3, 5, 10] as const).map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => handleSelectRoundLength(n)}
                  className={`min-h-[44px] min-w-[44px] px-2 type-label-sm cursor-pointer border-r last:border-r-0 border-ink ${
                    roundStep === n ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={() => onExitToSimulate()}
            className="min-h-[44px] px-2.5 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
          >
            Simulate
          </button>
        </div>
      </div>

      {/* Main two-column layout on desktop */}
      <div className="grid grid-cols-1 md:grid-cols-[1.15fr_0.85fr] gap-4 items-start">
        {/* Left: Market case + history + visitor controls */}
        <div className="space-y-3">
          <div className="border border-ink p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-1.5">
              <span className="type-label-sm text-ink-muted">
                {currentCase.country_name.toUpperCase()} / {currentCase.pricetype.toUpperCase()} PER{" "}
                {currentCase.unit}
              </span>
              <span className="type-label-sm text-ink">
                {currentCase.origin_date} -&gt; {currentCase.target_date} (1M AHEAD)
              </span>
            </div>
            <h2 className="type-verdict text-ink">
              {currentCase.market}: {currentCase.commodity}
            </h2>
            <div className="grid grid-cols-2 gap-2 pt-1">
              <div className="border border-ink p-2">
                <p className="type-label-sm text-ink-muted">LAST OBSERVED ({currentCase.origin_date})</p>
                <p className="type-stat text-ink">
                  {formatPrice(currentCase.origin_price, currentCase.currency)}
                </p>
              </div>
              <div className="border border-ink p-2">
                <p className="type-label-sm text-ink-muted">SAME MONTH 1Y AGO</p>
                <p className="type-stat text-ink">
                  {formatPrice(currentCase.seasonal_naive_price, currentCase.currency)}
                </p>
              </div>
            </div>
          </div>

          <PriceSparkline
            history={currentCase.history}
            currency={currentCase.currency}
            callPrice={userCalledPrice}
            revealed={
              revealed
                ? {
                    modelPrice: revealed.modelPrice,
                    lower80: currentCase.lower_80,
                    upper80: currentCase.upper_80,
                    actualPrice: currentCase.actual_price,
                  }
                : undefined
            }
          />

          {!revealed && (
            <div className="border border-ink p-3 space-y-2">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <label htmlFor="price-delta-slider" className="type-label-md text-ink">
                  Your 1-month price call ({currentCase.target_date})
                </label>
                <span className="type-stat text-ink">
                  {formatPrice(userCalledPrice, currentCase.currency)} (
                  {pctDelta >= 0 ? `+${pctDelta}%` : `${pctDelta}%`})
                </span>
              </div>

              <input
                id="price-delta-slider"
                type="range"
                min={-45}
                max={65}
                step={1}
                value={pctDelta}
                onChange={(e) => {
                  setPctDelta(Number(e.target.value));
                  setCallTouched(true);
                }}
                className="dossier-slider"
              />

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setPctDelta((p) => Math.max(-45, p - 2));
                    setCallTouched(true);
                  }}
                  className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                >
                  -2%
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPctDelta(0);
                    setCallTouched(true);
                  }}
                  className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                >
                  Keep last (0%)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPctDelta(snaiveDeltaPct);
                    setCallTouched(true);
                  }}
                  className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                >
                  Match 1y ago ({snaiveDeltaPct >= 0 ? `+${snaiveDeltaPct}%` : `${snaiveDeltaPct}%`})
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPctDelta((p) => Math.min(65, p + 2));
                    setCallTouched(true);
                  }}
                  className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                >
                  +2%
                </button>
              </div>
            </div>
          )}

          {!revealed && (
            <button
              type="button"
              disabled={!callTouched}
              onClick={handleSealCall}
              className={`w-full min-h-[44px] px-5 border border-ink type-label-md ${
                callTouched
                  ? "bg-ink text-paper cursor-pointer hover:bg-ink/85"
                  : "bg-paper text-ink-muted cursor-not-allowed opacity-60"
              }`}
            >
              Seal my call
            </button>
          )}
        </div>

        {/* Right: Sealed model call -> Reveal */}
        <div className="border border-ink p-3 space-y-3 bg-paper">
          <div
            className={`bg-vermilion text-on-vermilion px-3 py-1.5 type-label-md text-center seal-tape ${
              revealed ? "seal-tape-torn" : ""
            }`}
          >
            Model&apos;s call sealed
          </div>

          {!revealed ? (
            <div className="space-y-2 py-4 text-ink-muted">
              <p className="type-label-md text-ink">CHAMPION FORECAST + 80% CONFORMAL BAND</p>
              <p>
                Move the slider (or choose a preset) for {currentCase.commodity} in{" "}
                {currentCase.market}, then seal your call to reveal the ensemble forecast, 80%
                interval, and true {currentCase.target_date} market price.
              </p>
              <p className="type-label-sm">
                Scored by Scaled Error (MASE = |call - actual| / {formatPrice(currentCase.series_seasonal_scale, currentCase.currency)} seasonal scale). Lower wins.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="pt-1">
                <span className="verdict-stamp type-verdict">
                  {VERDICT_TEXT[revealed.verdict]}
                </span>
              </div>

              <div className="border border-ink p-2.5 space-y-1">
                <p className="type-label-sm text-ink-muted">
                  ACTUAL MARKET PRICE ({currentCase.target_date})
                </p>
                <p className="type-stat text-ink">
                  {formatPrice(currentCase.actual_price, currentCase.currency)}
                  {currentCase.is_shock ? " (>=10% shock month)" : " (Normal month)"}
                </p>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="border border-ink p-2.5 space-y-0.5">
                  <p className="type-label-sm text-ink-muted">YOUR CALL</p>
                  <p className="type-label-md text-ink">
                    {formatPrice(revealed.userPrice, currentCase.currency)}
                  </p>
                  <p className="type-brier-lg text-ink">{revealed.userMase.toFixed(3)}</p>
                </div>
                <div className="border border-ink p-2.5 space-y-0.5">
                  <p className="type-label-sm text-ink-muted">MODEL CALL</p>
                  <p className="type-label-md text-ink">
                    {formatPrice(revealed.modelPrice, currentCase.currency)}
                  </p>
                  <p className="type-brier-lg text-ink">{revealed.modelMase.toFixed(3)}</p>
                </div>
              </div>

              <p className="type-label-sm text-ink-muted">
                Scaled Error (MASE), lower wins. Model 80% conformal interval [
                {formatPrice(currentCase.lower_80, currentCase.currency)} ..{" "}
                {formatPrice(currentCase.upper_80, currentCase.currency)}]:{" "}
                <strong className="text-ink">
                  {revealed.inside80 ? "Covered actual price" : "Outside 80% band"}
                </strong>
                .
              </p>

              <button
                type="button"
                onClick={handleNextCase}
                className="w-full min-h-[44px] px-5 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
              >
                {history.length >= targetRounds ? "See session score" : "Next case"}
              </button>

              <div className="flex flex-wrap gap-3 pt-1">
                <button
                  type="button"
                  onClick={() =>
                    onExitToSimulate({
                      dataset,
                      series_id: currentCase.series_id,
                    })
                  }
                  className="underline type-label-sm text-ink min-h-[44px] inline-flex items-center cursor-pointer"
                >
                  Change the inputs
                </button>
                <Link
                  href="/prices/documentation"
                  className="underline type-label-sm text-ink min-h-[44px] inline-flex items-center"
                >
                  See the documentation
                </Link>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
