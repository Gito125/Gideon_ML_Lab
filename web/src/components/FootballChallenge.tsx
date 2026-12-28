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
import type { FootballCase, FootballCasesFile, FootballSummaryFile } from "../lib/types";
import { DotField, type DotSegment } from "./DotField";

interface FootballChallengeProps {
  summary: FootballSummaryFile;
  onExitToSimulate: (prefill?: { homeTeam: string; awayTeam: string }) => void;
}

interface CompletedRound {
  match: FootballCase;
  userProbs: [number, number, number];
  modelProbs: [number, number, number];
  userBrier: number;
  modelBrier: number;
  verdict: RoundVerdict;
}

const ACTUAL_INDEX: Record<FootballCase["actual"], number> = {
  H: 0,
  D: 1,
  A: 2,
};

const OUTCOME_LABEL: Record<FootballCase["actual"], string> = {
  H: "Home win",
  D: "Draw",
  A: "Away win",
};

const VERDICT_TEXT: Record<RoundVerdict, string> = {
  user: "You win the round",
  model: "Model wins the round",
  even: "Even",
};

export function FootballChallenge({ summary, onExitToSimulate }: FootballChallengeProps) {
  const [casesData, setCasesData] = useState<FootballCasesFile | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [deck, setDeck] = useState<FootballCase[]>([]);
  const [cursor, setCursor] = useState(0);
  const [roundStep, setRoundStep] = useState<3 | 5 | 10>(5);
  const [targetRounds, setTargetRounds] = useState<number>(5);

  const [pickedIndex, setPickedIndex] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<number>(60);
  const [revealed, setRevealed] = useState<CompletedRound | null>(null);
  const [history, setHistory] = useState<CompletedRound[]>([]);
  const [showSummary, setShowSummary] = useState(false);

  useEffect(() => {
    let active = true;
    fetch("/data/football/cases.json")
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load cases (${res.status})`);
        return res.json() as Promise<FootballCasesFile>;
      })
      .then((data) => {
        if (!active) return;
        setCasesData(data);
        setDeck(shuffleItems(data.cases));
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load test cases.");
      });
    return () => {
      active = false;
    };
  }, []);

  const currentCase = deck[cursor] ?? null;

  const userProbs = useMemo<[number, number, number]>(() => {
    if (pickedIndex === null) {
      return [1 / 3, 1 / 3, 1 / 3];
    }
    const p = buildProbsFromPick(3, pickedIndex, confidence);
    return [p[0], p[1], p[2]];
  }, [pickedIndex, confidence]);

  const userSegments: DotSegment[] = [
    { key: "H", label: "Home", prob: userProbs[0], token: "home" },
    { key: "D", label: "Draw", prob: userProbs[1], token: "draw" },
    { key: "A", label: "Away", prob: userProbs[2], token: "away" },
  ];

  const modelSegments: DotSegment[] = currentCase
    ? [
        { key: "H", label: "Home", prob: currentCase.model_probs.home, token: "home" },
        { key: "D", label: "Draw", prob: currentCase.model_probs.draw, token: "draw" },
        { key: "A", label: "Away", prob: currentCase.model_probs.away, token: "away" },
      ]
    : [];

  const totals = useMemo(() => {
    let userWins = 0;
    let modelWins = 0;
    let evens = 0;
    let userBrierSum = 0;
    let modelBrierSum = 0;
    for (const r of history) {
      if (r.verdict === "user") userWins += 1;
      else if (r.verdict === "model") modelWins += 1;
      else evens += 1;
      userBrierSum += r.userBrier;
      modelBrierSum += r.modelBrier;
    }
    const n = history.length;
    return {
      userWins,
      modelWins,
      evens,
      userAvgBrier: n > 0 ? userBrierSum / n : 0,
      modelAvgBrier: n > 0 ? modelBrierSum / n : 0,
    };
  }, [history]);

  function handleSealCall() {
    if (!currentCase || pickedIndex === null || revealed) return;
    const actualIdx = ACTUAL_INDEX[currentCase.actual];
    const mProbs: [number, number, number] = [
      currentCase.model_probs.home,
      currentCase.model_probs.draw,
      currentCase.model_probs.away,
    ];
    const uBrier = multiclassBrier(userProbs, actualIdx);
    const mBrier = multiclassBrier(mProbs, actualIdx);
    const verdict = judgeRound(uBrier, mBrier);
    const round: CompletedRound = {
      match: currentCase,
      userProbs,
      modelProbs: mProbs,
      userBrier: uBrier,
      modelBrier: mBrier,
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
    setConfidence(60);
    setCursor((c) => {
      if (c + 1 < deck.length) return c + 1;
      // Exhausted all 380 cases: reshuffle
      if (casesData) setDeck(shuffleItems(casesData.cases));
      return 0;
    });
  }

  function handlePlayMore() {
    setTargetRounds((prev) => prev + roundStep);
    setShowSummary(false);
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(60);
    setCursor((c) => (c + 1 < deck.length ? c + 1 : 0));
  }

  function handleSelectRoundLength(n: 3 | 5 | 10) {
    setRoundStep(n);
    setTargetRounds(n);
    setHistory([]);
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(60);
    setShowSummary(false);
    if (casesData) {
      setDeck(shuffleItems(casesData.cases));
      setCursor(0);
    }
  }

  if (loadError) {
    return (
      <div className="border border-ink p-4 space-y-3">
        <p className="type-label-lg text-ink">Could not load test cases</p>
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
      <div className="space-y-3" aria-busy="true" aria-label="Loading test cases">
        <div className="h-6 border border-ink bg-ink/10 w-2/3" />
        <div className="h-14 border border-ink bg-ink/10 w-full" />
        <div className="h-32 border border-ink bg-ink/10 w-full" />
      </div>
    );
  }

  // Session end screen (DESIGN.md §3)
  if (showSummary) {
    const overallVerdict: RoundVerdict = judgeRound(totals.userAvgBrier, totals.modelAvgBrier);
    return (
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink pb-3">
          <p className="type-label-lg text-ink">SESSION END / {history.length} ROUNDS</p>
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
            {overallVerdict === "user"
              ? "Lower Brier: You"
              : overallVerdict === "model"
                ? "Lower Brier: Model"
                : "Even on Brier"}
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
            <p className="type-label-sm text-ink-muted">AVERAGE BRIER (LOWER WINS)</p>
            <p className="type-brier-lg text-ink">
              {totals.userAvgBrier.toFixed(3)} vs {totals.modelAvgBrier.toFixed(3)}
            </p>
            <p className="type-label-sm text-ink-muted">
              Yours vs Model. Rounds won and average Brier can disagree.
            </p>
          </div>
        </div>

        <div className="border border-ink p-3 text-ink">
          <p className="type-label-sm text-ink-muted">FULL LOCKED TEST SET (380 MATCHES)</p>
          <p className="type-label-md">
            Model Brier {summary.headline.test_brier.toFixed(4)} | Equal-thirds guess{" "}
            {summary.headline.equal_thirds_brier.toFixed(4)}
          </p>
        </div>

        <div className="border border-ink p-3 space-y-1.5 text-ink">
          <p className="type-label-sm text-ink-muted">HOW TO READ THIS SCORE</p>
          <ul className="list-disc pl-5 space-y-1 type-label-sm">
            <li>
              <strong>Scale:</strong> 0.000 is perfect; 0.667 is a blind 33/33/33 guess. Lower is
              better.
            </li>
            <li>
              <strong>Why Brier matters:</strong> confident wrong calls cost quadratically, so the
              score rewards honest probabilities that hold up across a 380-match season simulation.
            </li>
            <li>
              <strong>Rounds won vs average Brier:</strong> winning 3 narrow rounds can still lose
              on average if one confident call misses badly.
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
            href="/football/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink border border-ink type-label-md inline-flex items-center hover:bg-ink/10"
          >
            See the documentation
          </Link>
        </div>
      </div>
    );
  }

  const roundNumber = revealed ? history.length : history.length + 1;
  const choiceLabels = ["Home", "Draw", "Away"] as const;

  return (
    <div className="space-y-3">
      {/* Row 1: Header + round + score + round selector + exit */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-ink pb-1.5">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="type-label-md md:type-label-lg text-ink">You vs Model vs Reality</span>
          <span className="type-label-sm text-ink-muted tabular-nums">
            R{roundNumber}/{targetRounds} | {totals.userWins}-{totals.modelWins}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {history.length === 0 && !revealed && (
            <div className="hidden sm:inline-flex border border-ink" role="group" aria-label="Rounds per session">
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

      {/* Main 2-column desktop / compact stacked phone layout */}
      <div className="grid grid-cols-1 md:grid-cols-[1.15fr_0.85fr] gap-3 md:gap-6 items-start">
        {/* LEFT COLUMN: Case, visitor dots, controls, seal button */}
        <div className="space-y-2 md:space-y-3">
          {/* Case teams with HOME / AWAY tags (square + word) */}
          <div className="border border-ink p-2 md:p-3 space-y-1.5">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 md:gap-2">
              <div className="space-y-0.5 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1">
                    <span aria-hidden="true" className="w-2.5 h-2.5 bg-home border border-ink inline-block shrink-0" />
                    <span className="type-label-sm text-ink">HOME</span>
                  </span>
                  <span className="type-label-sm text-ink-muted tabular-nums">
                    Elo {currentCase.pre_match.home_elo.toFixed(0)}
                    {currentCase.pre_match.home_pts_last5 !== null
                      ? ` · ${currentCase.pre_match.home_pts_last5.toFixed(0)}p/5`
                      : ""}
                  </span>
                </div>
                <p className="type-team text-ink">{currentCase.home_team}</p>
              </div>

              <div className="space-y-0.5 border-t sm:border-t-0 sm:border-l border-ink pt-1.5 sm:pt-0 sm:pl-3 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1">
                    <span aria-hidden="true" className="w-2.5 h-2.5 bg-away border border-ink inline-block shrink-0" />
                    <span className="type-label-sm text-ink">AWAY</span>
                  </span>
                  <span className="type-label-sm text-ink-muted tabular-nums">
                    Elo {currentCase.pre_match.away_elo.toFixed(0)}
                    {currentCase.pre_match.away_pts_last5 !== null
                      ? ` · ${currentCase.pre_match.away_pts_last5.toFixed(0)}p/5`
                      : ""}
                  </span>
                </div>
                <p className="type-team text-ink">{currentCase.away_team}</p>
              </div>
            </div>

            <p className="type-label-sm text-ink-muted border-t border-ink/30 pt-1">
              {revealed
                ? `2025-26 Matchweek ${currentCase.matchday} (${currentCase.date})`
                : "You may remember this one. The model never saw it."}
            </p>
          </div>

          {/* Visitor dot field */}
          <div className="border border-ink p-2 md:p-3">
            <DotField
              compact
              caption="If this match were played 100 times"
              segments={userSegments}
            />
          </div>

          {/* Controls when calling */}
          {!revealed && (
            <div className="space-y-2">
              <div className="grid grid-cols-3 gap-1.5 md:gap-2" role="radiogroup" aria-label="Pick outcome">
                {choiceLabels.map((lbl, idx) => {
                  const selected = pickedIndex === idx;
                  const swatch =
                    idx === 0 ? "bg-home" : idx === 1 ? "bg-draw" : "bg-away";
                  return (
                    <button
                      key={lbl}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => setPickedIndex(idx)}
                      className={`min-h-[44px] px-2 border border-ink type-label-md flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                        selected
                          ? "bg-ink text-paper"
                          : "bg-paper text-ink hover:bg-ink/10"
                      }`}
                    >
                      <span
                        aria-hidden="true"
                        className={`w-2.5 h-2.5 border border-ink inline-block shrink-0 ${swatch}`}
                      />
                      <span>{lbl}</span>
                    </button>
                  );
                })}
              </div>

              <div className="space-y-0">
                <div className="flex items-center justify-between">
                  <label htmlFor="football-confidence" className="type-label-sm text-ink">
                    Confidence on {pickedIndex !== null ? choiceLabels[pickedIndex] : "pick"}
                  </label>
                  <span className="type-label-md text-ink tabular-nums">
                    {pickedIndex !== null ? `${confidence}%` : "Pick first"}
                  </span>
                </div>
                <input
                  id="football-confidence"
                  type="range"
                  min={34}
                  max={99}
                  step={1}
                  value={confidence}
                  disabled={pickedIndex === null}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                  className="dossier-slider disabled:opacity-40"
                />
              </div>

              {/* Mobile slim vermilion tape strip (desktop shows right column tape) */}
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

        {/* RIGHT COLUMN (desktop sealed panel, and Reveal panel on both phone & desktop) */}
        <div className={`border border-ink p-3 md:p-4 space-y-4 ${!revealed ? "hidden md:block" : ""}`}>
          <div className="flex items-center justify-between gap-2 border-b border-ink pb-2">
            <p className="type-label-md text-ink">MODEL&apos;S CALL</p>
            <p className="type-label-sm text-ink-muted">STACKING</p>
          </div>

          {/* 1 & 2: Tape tears, model's 100 dots fill */}
          <div className="relative">
            <DotField
              hollow={!revealed}
              caption={revealed ? "Model's 100-match split" : undefined}
              segments={modelSegments}
            />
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

          {/* 3-7: Reveal details */}
          {revealed && (
            <div className="space-y-4 border-t border-ink pt-3" aria-live="polite">
              {/* 3. Real result */}
              <div>
                <p className="type-label-sm text-ink-muted">REAL RESULT</p>
                <p className="type-stat text-ink">
                  {OUTCOME_LABEL[revealed.match.actual]} ({revealed.match.home_team} vs{" "}
                  {revealed.match.away_team})
                </p>
              </div>

              {/* 4. Rotated vermilion stamp */}
              <div className="py-1">
                <span className="verdict-stamp type-verdict">
                  {VERDICT_TEXT[revealed.verdict]}
                </span>
              </div>

              {/* 5. Two large Brier numbers */}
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
                  wins · 0.00 = perfect, 0.67 = blind 33/33/33 guess; confident misses cost
                  quadratically)
                </p>
              </div>

              {/* 6. Primary button Next case */}
              <button
                type="button"
                onClick={handleNextCase}
                className="w-full min-h-[48px] px-4 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85"
              >
                {history.length >= targetRounds ? "See session summary" : "Next case"}
              </button>

              {/* 7. Links */}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <button
                  type="button"
                  onClick={() =>
                    onExitToSimulate({
                      homeTeam: revealed.match.home_team,
                      awayTeam: revealed.match.away_team,
                    })
                  }
                  className="min-h-[44px] underline type-label-sm text-ink cursor-pointer"
                >
                  Change the inputs
                </button>
                <Link
                  href="/football/documentation"
                  className="min-h-[44px] inline-flex items-center underline type-label-sm text-ink"
                >
                  See the documentation
                </Link>
              </div>
            </div>
          )}

          {/* Context line */}
          <p className="type-label-sm text-ink-muted border-t border-ink/30 pt-2">
            Over 380 test matches: Model Brier {summary.headline.test_brier.toFixed(4)} |
            Equal-thirds guess {summary.headline.equal_thirds_brier.toFixed(4)}
          </p>
        </div>
      </div>
    </div>
  );
}
