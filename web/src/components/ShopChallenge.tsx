"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import {
  buildProbsFromPick,
  judgeRound,
  multiclassBrier,
  shuffleItems,
  type RoundVerdict,
} from "../lib/scoring";
import type {
  ShopCase,
  ShopCasesFile,
  ShopCatalogItem,
  ShopDatasetKey,
  ShopSummaryFile,
} from "../lib/types";
import { DotField, type DotSegment } from "./DotField";

interface ShopChallengeProps {
  dataset: ShopDatasetKey;
  onChangeDataset: (ds: ShopDatasetKey) => void;
  summary: ShopSummaryFile;
  onExitToSimulate: (prefill?: { dataset: ShopDatasetKey; item: ShopCatalogItem }) => void;
}

interface CompletedShopRound {
  item: ShopCase;
  pickedIndex: number;
  modelTopIndex: number;
  userProbs: number[];
  modelProbs: number[];
  userBrier: number;
  modelBrier: number;
  userHit: boolean;
  modelHit: boolean;
  verdict: RoundVerdict;
}

const ITEM_TOKENS = ["home", "draw", "away", "item-d"] as const;
const ITEM_SWATCH = [
  "bg-home border border-ink",
  "bg-draw border border-ink",
  "bg-away border border-ink",
  "bg-item-d border border-ink",
] as const;

const DS_LABEL: Record<ShopDatasetKey, string> = {
  retail: "Online retail",
  beauty: "Beauty",
  appliances: "Appliances",
};

const VERDICT_TEXT: Record<RoundVerdict, string> = {
  user: "You win the round",
  model: "Model wins the round",
  even: "Even",
};

export function ShopChallenge({
  dataset,
  onChangeDataset,
  summary,
  onExitToSimulate,
}: ShopChallengeProps) {
  const [casesData, setCasesData] = useState<ShopCasesFile | null>(null);
  const [loadedDataset, setLoadedDataset] = useState<ShopDatasetKey | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [deck, setDeck] = useState<ShopCase[]>([]);
  const [cursor, setCursor] = useState(0);
  const [roundStep, setRoundStep] = useState<3 | 5 | 10>(5);
  const [targetRounds, setTargetRounds] = useState<number>(5);

  const [pickedIndex, setPickedIndex] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<number>(50);
  const [revealed, setRevealed] = useState<CompletedShopRound | null>(null);
  const [history, setHistory] = useState<CompletedShopRound[]>([]);
  const [showSummary, setShowSummary] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`/data/shop/cases_${dataset}.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load cases (${res.status})`);
        return res.json() as Promise<ShopCasesFile>;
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
        setPickedIndex(null);
        setConfidence(50);
        setShowSummary(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load shopper cases.");
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  const currentCase = loadedDataset === dataset ? (deck[cursor] ?? null) : null;
  const dsSummary = summary.datasets[dataset];
  const scoringMode = casesData?.calibration.scoring_mode ?? dsSummary.calibration.scoring_mode;

  const userProbs = useMemo<number[]>(() => {
    if (pickedIndex === null) return [0.25, 0.25, 0.25, 0.25];
    return buildProbsFromPick(4, pickedIndex, confidence);
  }, [pickedIndex, confidence]);

  const userSegments: DotSegment[] = ["A", "B", "C", "D"].map((letter, idx) => ({
    key: letter,
    label: letter,
    prob: userProbs[idx],
    token: ITEM_TOKENS[idx],
  }));

  const modelSegments: DotSegment[] = currentCase
    ? currentCase.options.map((opt, idx) => ({
        key: opt.letter,
        label: opt.letter,
        prob: opt.model_prob,
        token: ITEM_TOKENS[idx],
      }))
    : [];

  const totals = useMemo(() => {
    let userWins = 0;
    let modelWins = 0;
    let evens = 0;
    let uBrierSum = 0;
    let mBrierSum = 0;
    let uHits = 0;
    let mHits = 0;
    for (const r of history) {
      if (r.verdict === "user") userWins += 1;
      else if (r.verdict === "model") modelWins += 1;
      else evens += 1;
      uBrierSum += r.userBrier;
      mBrierSum += r.modelBrier;
      if (r.userHit) uHits += 1;
      if (r.modelHit) mHits += 1;
    }
    const n = history.length;
    return {
      userWins,
      modelWins,
      evens,
      uHits,
      mHits,
      userAvgBrier: n > 0 ? uBrierSum / n : 0,
      modelAvgBrier: n > 0 ? mBrierSum / n : 0,
    };
  }, [history]);

  function handleSealCall() {
    if (!currentCase || pickedIndex === null || revealed) return;
    const mProbs = currentCase.options.map((o) => o.model_prob);
    const mScores = currentCase.options.map((o) => o.raw_score);
    let modelTopIdx = 0;
    for (let i = 1; i < mScores.length; i++) {
      if (mScores[i] > mScores[modelTopIdx]) modelTopIdx = i;
    }

    const uBrier = multiclassBrier(userProbs, currentCase.actual_index);
    const mBrier = multiclassBrier(mProbs, currentCase.actual_index);
    const userHit = pickedIndex === currentCase.actual_index;
    const modelHit = modelTopIdx === currentCase.actual_index;

    let verdict: RoundVerdict;
    if (scoringMode === "brier") {
      verdict = judgeRound(uBrier, mBrier);
    } else {
      verdict = userHit === modelHit ? "even" : userHit ? "user" : "model";
    }

    const round: CompletedShopRound = {
      item: currentCase,
      pickedIndex,
      modelTopIndex: modelTopIdx,
      userProbs,
      modelProbs: mProbs,
      userBrier: uBrier,
      modelBrier: mBrier,
      userHit,
      modelHit,
      verdict,
    };
    setRevealed(round);
    setHistory((prev) => [...prev, round]);
  }

  function handleNextCase() {
    if (history.length >= targetRounds && !showSummary) {
      setShowSummary(true);
      return;
    }
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(50);
    setCursor((c) => {
      if (c + 1 < deck.length) return c + 1;
      if (casesData) setDeck(shuffleItems(casesData.cases));
      return 0;
    });
  }

  function handlePlayMore() {
    setTargetRounds((prev) => prev + roundStep);
    setShowSummary(false);
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(50);
    setCursor((c) => (c + 1 < deck.length ? c + 1 : 0));
  }

  function handleSelectRoundLength(n: 3 | 5 | 10) {
    setRoundStep(n);
    setTargetRounds(n);
    setHistory([]);
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(50);
    setShowSummary(false);
    if (casesData) {
      setDeck(shuffleItems(casesData.cases));
      setCursor(0);
    }
  }

  if (loadError) {
    return (
      <div className="border border-ink p-4 space-y-3">
        <p className="type-label-lg text-ink">Could not load shopper cases</p>
        <p className="text-ink-muted">{loadError}</p>
        <button
          type="button"
          onClick={() => onExitToSimulate()}
          className="min-h-[44px] px-4 border border-ink bg-paper text-ink type-label-md cursor-pointer"
        >
          Back to Simulate
        </button>
      </div>
    );
  }

  if (!currentCase) {
    return (
      <div className="space-y-3" aria-busy="true" aria-label="Loading shopper cases">
        <div className="h-6 border border-ink bg-ink/10 w-2/3" />
        <div className="h-24 border border-ink bg-ink/10 w-full" />
        <div className="h-32 border border-ink bg-ink/10 w-full" />
      </div>
    );
  }

  if (showSummary) {
    const overall: RoundVerdict =
      scoringMode === "brier"
        ? judgeRound(totals.userAvgBrier, totals.modelAvgBrier)
        : totals.uHits === totals.mHits
          ? "even"
          : totals.uHits > totals.mHits
            ? "user"
            : "model";

    return (
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-3">
          <p className="type-label-lg text-ink">
            SESSION END / {DS_LABEL[dataset].toUpperCase()} ({history.length} ROUNDS)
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
            {scoringMode === "brier"
              ? overall === "user"
                ? "Lower Brier: You"
                : overall === "model"
                  ? "Lower Brier: Model"
                  : "Even on Brier"
              : overall === "user"
                ? "More hits: You"
                : overall === "model"
                  ? "More hits: Model"
                  : "Even on hits"}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-ink p-4 space-y-1">
            <p className="type-label-sm text-ink-muted">ROUNDS WON</p>
            <p className="type-brier-lg text-ink">
              You {totals.userWins} - {totals.modelWins} Model
            </p>
            {totals.evens > 0 && <p className="type-label-sm text-ink-muted">Even: {totals.evens}</p>}
          </div>

          <div className="border border-ink p-4 space-y-1">
            {scoringMode === "brier" ? (
              <>
                <p className="type-label-sm text-ink-muted">AVERAGE BRIER (LOWER WINS)</p>
                <p className="type-brier-lg text-ink">
                  {totals.userAvgBrier.toFixed(3)} vs {totals.modelAvgBrier.toFixed(3)}
                </p>
                <p className="type-label-sm text-ink-muted">
                  Yours vs Model. Rounds won and average Brier can disagree.
                </p>
              </>
            ) : (
              <>
                <p className="type-label-sm text-ink-muted">TOP-1 HITS (RIGHT / WRONG)</p>
                <p className="type-brier-lg text-ink">
                  You {totals.uHits}/{history.length} vs Model {totals.mHits}/{history.length}
                </p>
                <p className="type-label-sm text-ink-muted">
                  Scored right/wrong because validation softmax log loss did not beat uniform under
                  high sparsity.
                </p>
              </>
            )}
          </div>
        </div>

        <div className="border border-ink p-3 text-ink">
          <p className="type-label-sm text-ink-muted">
            FULL CATALOGUE TEST SET ({dsSummary.n_eval_users.toLocaleString()} SHOPPERS,{" "}
            {dsSummary.n_catalog_items.toLocaleString()} ITEMS)
          </p>
          <p className="type-label-md">
            Discovery NDCG@10 {dsSummary.test_ndcg_at_10.toFixed(4)} vs Global popularity{" "}
            {dsSummary.popularity_ndcg_at_10.toFixed(4)}
          </p>
        </div>

        <div className="border border-ink p-3 space-y-1.5 text-ink">
          <p className="type-label-sm text-ink-muted">HOW TO READ THIS SCORE</p>
          <ul className="list-disc pl-5 space-y-1 type-label-sm">
            {scoringMode === "brier" ? (
              <li>
                <strong>4-item Brier scale:</strong> 0.000 is perfect; 0.750 is a blind 25/25/25/25
                guess. Confident wrong picks cost quadratically, so rounds won and average Brier can
                disagree.
              </li>
            ) : (
              <li>
                <strong>Top-1 hit rate:</strong> random 1-in-4 guessing averages 25%. Scored
                right/wrong here because ultra-sparse ranker logits did not beat uniform log loss on
                validation.
              </li>
            )}
            <li>
              <strong>Why full-catalogue NDCG@10 looks small:</strong> choosing 1 of 4 items here is
              far easier than ranking all {dsSummary.n_catalog_items.toLocaleString()} catalogue
              items so real future purchases land in the top 10.
            </li>
          </ul>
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
            href="/shop/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink border border-ink type-label-md inline-flex items-center hover:bg-ink/10"
          >
            See the documentation
          </Link>
        </div>
      </div>
    );
  }

  const roundNumber = revealed ? history.length : history.length + 1;

  return (
    <div className="space-y-3">
      {/* Row 1: Header + dataset switch + rounds + exit */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-ink pb-1.5">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="type-label-md md:type-label-lg text-ink">You vs Model vs Reality</span>
          <span className="type-label-sm text-ink-muted tabular-nums">
            R{roundNumber}/{targetRounds} | {totals.userWins}-{totals.modelWins}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex border border-ink" role="tablist" aria-label="Shop dataset">
            {(["retail", "beauty", "appliances"] as const).map((k) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={dataset === k}
                onClick={() => onChangeDataset(k)}
                className={`min-h-[44px] px-2 type-label-sm border-r last:border-r-0 border-ink cursor-pointer ${
                  dataset === k ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                }`}
              >
                {DS_LABEL[k]}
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

      {/* Honest scope label */}
      <p className="type-label-sm text-ink-muted">
        Easier than the real task: 4 items instead of the whole catalogue (
        {dsSummary.n_catalog_items.toLocaleString()} items).{" "}
        {scoringMode === "top1"
          ? "Scored right/wrong (top-1 pick) because validation softmax log loss did not beat uniform under ultra-high sparsity."
          : `4-class Brier scoring (out-of-sample validation softmax T=${dsSummary.calibration.temperature}).`}
      </p>

      {/* Main 2-column desktop / stacked phone */}
      <div className="grid grid-cols-1 md:grid-cols-[1.15fr_0.85fr] gap-3 md:gap-6 items-start">
        <div className="space-y-2.5">
          {/* Shopper history */}
          <div className="border border-ink p-2.5 space-y-1.5">
            <p className="type-label-md text-ink">
              {currentCase.shopper_label.toUpperCase()} - PREVIOUS PURCHASES
            </p>
            {currentCase.history.length === 0 ? (
              <p className="type-label-sm text-ink-muted">Cold-start shopper (no prior history).</p>
            ) : (
              <ul className="space-y-0.5 text-ink">
                {currentCase.history.map((h, i) => (
                  <li key={`${h.title}-${i}`} className="type-label-sm">
                    · {h.title}
                    {h.price !== null ? ` ($${h.price.toFixed(2)})` : ""}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* 4 candidate items A-D */}
          <div className="space-y-1.5" role="radiogroup" aria-label="Pick next item bought">
            <p className="type-label-sm text-ink-muted">
              Which new item did {currentCase.shopper_label} buy next?
            </p>
            {currentCase.options.map((opt, idx) => {
              const selected = pickedIndex === idx;
              return (
                <button
                  key={opt.letter}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  disabled={Boolean(revealed)}
                  onClick={() => setPickedIndex(idx)}
                  className={`w-full text-left min-h-[44px] px-3 py-2 border border-ink flex items-start gap-2.5 cursor-pointer transition-colors disabled:cursor-default ${
                    selected
                      ? "bg-ink text-paper"
                      : "bg-paper text-ink hover:bg-ink/10"
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`w-3 h-3 mt-1 shrink-0 inline-block ${ITEM_SWATCH[idx]}`}
                  />
                  <span className="type-label-md shrink-0">{opt.letter}.</span>
                  <span className="type-label-sm flex-1">
                    {opt.title}
                    {opt.price !== null ? ` ($${opt.price.toFixed(2)})` : ""}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Dot field & confidence slider when in brier mode */}
          {scoringMode === "brier" && (
            <div className="border border-ink p-2.5 space-y-2">
              <DotField
                compact
                caption="Your 100-shopper split across A, B, C, D"
                segments={userSegments}
              />
              {!revealed && (
                <div className="space-y-0">
                  <div className="flex items-center justify-between">
                    <label htmlFor="shop-confidence" className="type-label-sm text-ink">
                      Confidence on{" "}
                      {pickedIndex !== null ? `Item ${currentCase.options[pickedIndex].letter}` : "pick"}
                    </label>
                    <span className="type-label-md text-ink tabular-nums">
                      {pickedIndex !== null ? `${confidence}%` : "Pick first"}
                    </span>
                  </div>
                  <input
                    id="shop-confidence"
                    type="range"
                    min={26}
                    max={99}
                    step={1}
                    value={confidence}
                    disabled={pickedIndex === null}
                    onChange={(e) => setConfidence(Number(e.target.value))}
                    className="dossier-slider disabled:opacity-40"
                  />
                </div>
              )}
            </div>
          )}

          {!revealed && (
            <div className="space-y-2">
              <div className="md:hidden bg-vermilion text-on-vermilion px-3 py-1 type-label-sm text-center border border-ink">
                Model&apos;s call sealed
              </div>
              <button
                type="button"
                disabled={pickedIndex === null}
                onClick={handleSealCall}
                className="w-full min-h-[44px] md:min-h-[48px] px-4 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85 disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Seal my call
              </button>
            </div>
          )}
        </div>

        {/* Right column: sealed model call + Reveal */}
        <div className={`border border-ink p-3 md:p-4 space-y-4 ${!revealed ? "hidden md:block" : ""}`}>
          <div className="flex items-center justify-between gap-2 border-b border-ink pb-2">
            <p className="type-label-md text-ink">MODEL&apos;S CALL</p>
            <p className="type-label-sm text-ink-muted">HYBRID LTR</p>
          </div>

          <div className="relative">
            {scoringMode === "brier" || !revealed ? (
              <DotField
                hollow={!revealed}
                caption={revealed ? "Model's 4-item calibrated split" : undefined}
                segments={modelSegments}
              />
            ) : (
              <div className="space-y-1.5">
                <p className="type-label-sm text-ink-muted">Model&apos;s top-1 ranker scores</p>
                {currentCase.options.map((opt, idx) => (
                  <div
                    key={opt.letter}
                    className={`flex items-center justify-between border border-ink px-2.5 py-1.5 ${
                      idx === revealed.modelTopIndex ? "bg-ink text-paper" : "bg-paper text-ink"
                    }`}
                  >
                    <span className="inline-flex items-center gap-2 type-label-md">
                      <span aria-hidden="true" className={`w-2.5 h-2.5 inline-block ${ITEM_SWATCH[idx]}`} />
                      Item {opt.letter}
                      {idx === revealed.modelTopIndex ? " (top pick)" : ""}
                    </span>
                    <span className="type-label-sm tabular-nums">{opt.raw_score.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            )}

            {!revealed && (
              <div
                aria-hidden="true"
                className="seal-tape hidden md:flex absolute inset-x-0 top-1/2 -translate-y-1/2 bg-vermilion text-on-vermilion border border-ink py-2 px-3 items-center justify-center type-label-md"
              >
                Model&apos;s call sealed
              </div>
            )}
            {revealed && (
              <div
                aria-hidden="true"
                className="seal-tape seal-tape-torn absolute inset-x-0 top-1/2 -translate-y-1/2 bg-vermilion text-on-vermilion border border-ink py-2 px-3 flex items-center justify-center type-label-md"
              >
                Model&apos;s call sealed
              </div>
            )}
          </div>

          {revealed && (
            <div className="space-y-4 border-t border-ink pt-3" aria-live="polite">
              <div>
                <p className="type-label-sm text-ink-muted">REAL NEXT PURCHASE</p>
                <p className="type-stat text-ink">
                  Item {revealed.item.options[revealed.item.actual_index].letter}:{" "}
                  {revealed.item.options[revealed.item.actual_index].title}
                </p>
              </div>

              <div className="py-1">
                <span className="verdict-stamp type-verdict">
                  {VERDICT_TEXT[revealed.verdict]}
                </span>
              </div>

              {scoringMode === "brier" ? (
                <div className="grid grid-cols-2 gap-3 border border-ink p-3">
                  <div>
                    <p className="type-label-sm text-ink-muted">YOUR BRIER</p>
                    <p className="type-brier-lg text-ink">{revealed.userBrier.toFixed(3)}</p>
                  </div>
                  <div className="border-l border-ink pl-3">
                    <p className="type-label-sm text-ink-muted">MODEL BRIER</p>
                    <p className="type-brier-lg text-ink">{revealed.modelBrier.toFixed(3)}</p>
                  </div>
                  <p className="col-span-2 type-label-sm text-ink-muted border-t border-ink/30 pt-1.5">
                    Brier {revealed.userBrier.toFixed(2)} vs {revealed.modelBrier.toFixed(2)} (lower
                    wins · 0.00 = perfect, 0.75 = blind 4-way guess; confident misses cost
                    quadratically)
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-3 border border-ink p-3">
                  <div>
                    <p className="type-label-sm text-ink-muted">YOUR PICK</p>
                    <p className="type-stat text-ink">
                      Item {revealed.item.options[revealed.pickedIndex].letter} (
                      {revealed.userHit ? "Right" : "Wrong"})
                    </p>
                  </div>
                  <div className="border-l border-ink pl-3">
                    <p className="type-label-sm text-ink-muted">MODEL TOP PICK</p>
                    <p className="type-stat text-ink">
                      Item {revealed.item.options[revealed.modelTopIndex].letter} (
                      {revealed.modelHit ? "Right" : "Wrong"})
                    </p>
                  </div>
                  <p className="col-span-2 type-label-sm text-ink-muted border-t border-ink/30 pt-1.5">
                    1-in-4 random guess = 25% hits (scored right/wrong under ultra-high sparsity)
                  </p>
                </div>
              )}

              <button
                type="button"
                onClick={handleNextCase}
                className="w-full min-h-[48px] px-4 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85"
              >
                {history.length >= targetRounds ? "See session summary" : "Next case"}
              </button>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    const realOpt = revealed.item.options[revealed.item.actual_index];
                    onExitToSimulate({
                      dataset,
                      item: {
                        item_idx: realOpt.item_idx,
                        title: realOpt.title,
                        category: realOpt.category,
                        price: realOpt.price,
                      },
                    });
                  }}
                  className="min-h-[44px] underline type-label-sm text-ink cursor-pointer"
                >
                  Open in cart simulator
                </button>
                <Link
                  href="/shop/documentation"
                  className="min-h-[44px] inline-flex items-center underline type-label-sm text-ink"
                >
                  See the documentation
                </Link>
              </div>
            </div>
          )}

          <p className="type-label-sm text-ink-muted border-t border-ink/30 pt-2">
            Full catalogue test NDCG@10: {dsSummary.test_ndcg_at_10.toFixed(4)} vs popularity{" "}
            {dsSummary.popularity_ndcg_at_10.toFixed(4)}
          </p>
        </div>
      </div>
    </div>
  );
}
