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
  CropCase,
  CropCasesFile,
  CropClassSpec,
  CropDatasetKey,
  CropSummaryFile,
} from "../lib/types";
import { DotField, type DotSegment } from "./DotField";

interface CropChallengeProps {
  dataset: CropDatasetKey;
  onChangeDataset: (ds: CropDatasetKey) => void;
  summary: CropSummaryFile;
  onExitToSimulate: (prefill?: { dataset: CropDatasetKey; sample_id: string }) => void;
}

interface CompletedCropRound {
  item: CropCase;
  pickedIndex: number;
  modelTopIndex: number;
  userProbs: number[];
  modelProbs: number[];
  userBrier: number;
  modelBrier: number;
  verdict: RoundVerdict;
}

const LEAF_TOKENS: DotSegment["token"][] = ["home", "draw", "away", "item-d", "hollow-muted"];
const ROOT_TOKENS: DotSegment["token"][] = ["hollow-muted", "draw", "away", "item-d"];

const SWATCH_CLASS: Record<DotSegment["token"], string> = {
  home: "bg-home border border-ink",
  draw: "bg-draw border border-ink",
  away: "bg-away border border-ink",
  "item-d": "bg-item-d border border-ink",
  "hollow-muted": "bg-transparent border border-ink-muted",
};

const VERDICT_TEXT: Record<RoundVerdict, string> = {
  user: "You win the round",
  model: "Model wins the round",
  even: "Even",
};

export function tokensForCropDataset(dataset: CropDatasetKey): DotSegment["token"][] {
  return dataset === "leaf" ? LEAF_TOKENS : ROOT_TOKENS;
}

export function CropChallenge({
  dataset,
  onChangeDataset,
  summary,
  onExitToSimulate,
}: CropChallengeProps) {
  const [casesData, setCasesData] = useState<CropCasesFile | null>(null);
  const [loadedDataset, setLoadedDataset] = useState<CropDatasetKey | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [deck, setDeck] = useState<CropCase[]>([]);
  const [cursor, setCursor] = useState(0);
  const [roundStep, setRoundStep] = useState<3 | 5 | 10>(5);
  const [targetRounds, setTargetRounds] = useState<number>(5);

  const minConf = dataset === "leaf" ? 21 : 26;
  const [pickedIndex, setPickedIndex] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<number>(60);
  const [showGradCam, setShowGradCam] = useState(false);
  const [revealed, setRevealed] = useState<CompletedCropRound | null>(null);
  const [history, setHistory] = useState<CompletedCropRound[]>([]);
  const [showSummary, setShowSummary] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`/data/crop/cases_${dataset}.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load field imagery cases (${res.status})`);
        return res.json() as Promise<CropCasesFile>;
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
        setConfidence(60);
        setShowGradCam(false);
        setShowSummary(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load field photo cases.");
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  const dsSummary = summary.datasets[dataset];
  const classes: CropClassSpec[] = casesData?.classes ?? dsSummary.classes;
  const nClasses = classes.length;
  const tokens = tokensForCropDataset(dataset);
  const currentCase = loadedDataset === dataset ? (deck[cursor] ?? null) : null;

  const userProbs = useMemo<number[]>(() => {
    if (pickedIndex === null || pickedIndex >= nClasses) {
      return Array.from({ length: nClasses }, () => 1 / nClasses);
    }
    const clampedConf = Math.max(minConf, Math.min(99, confidence));
    return buildProbsFromPick(nClasses, pickedIndex, clampedConf);
  }, [pickedIndex, confidence, nClasses, minConf]);

  const userSegments: DotSegment[] = classes.map((cls, idx) => ({
    key: cls.code,
    label: cls.code,
    prob: userProbs[idx] ?? 0,
    token: tokens[idx] ?? "home",
  }));

  const modelSegments: DotSegment[] = currentCase
    ? classes.map((cls, idx) => ({
        key: cls.code,
        label: cls.code,
        prob: currentCase.model_probs[idx] ?? 0,
        token: tokens[idx] ?? "home",
      }))
    : [];

  const totals = useMemo(() => {
    let userWins = 0;
    let modelWins = 0;
    let evens = 0;
    let uSum = 0;
    let mSum = 0;
    for (const r of history) {
      if (r.verdict === "user") userWins += 1;
      else if (r.verdict === "model") modelWins += 1;
      else evens += 1;
      uSum += r.userBrier;
      mSum += r.modelBrier;
    }
    const n = history.length;
    return {
      userWins,
      modelWins,
      evens,
      userAvgBrier: n > 0 ? uSum / n : 0,
      modelAvgBrier: n > 0 ? mSum / n : 0,
    };
  }, [history]);

  function handleSealCall() {
    if (!currentCase || pickedIndex === null || revealed) return;
    const uBrier = multiclassBrier(userProbs, currentCase.actual_index);
    const mBrier = multiclassBrier(currentCase.model_probs, currentCase.actual_index);
    const verdict = judgeRound(uBrier, mBrier);
    const round: CompletedCropRound = {
      item: currentCase,
      pickedIndex,
      modelTopIndex: currentCase.model_pred_index,
      userProbs,
      modelProbs: currentCase.model_probs,
      userBrier: uBrier,
      modelBrier: mBrier,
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
    setPickedIndex(null);
    setConfidence(60);
    setShowGradCam(false);
  }

  function handlePlayMore() {
    setShowSummary(false);
    setTargetRounds((t) => t + roundStep);
    const nextIdx = cursor + 1 < deck.length ? cursor + 1 : 0;
    setCursor(nextIdx);
    setRevealed(null);
    setPickedIndex(null);
    setConfidence(60);
    setShowGradCam(false);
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
      <div className="space-y-3" aria-busy="true" aria-label="Loading cassava field photos">
        <div className="h-6 border border-ink bg-ink/10 w-2/3" />
        <div className="h-44 border border-ink bg-ink/10 w-full" />
        <div className="h-28 border border-ink bg-ink/10 w-full" />
      </div>
    );
  }

  if (showSummary) {
    const overall = judgeRound(totals.userAvgBrier, totals.modelAvgBrier);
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
              ? "Lower Brier: You"
              : overall === "model"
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
            {totals.evens > 0 && (
              <p className="type-label-sm text-ink-muted">Even: {totals.evens}</p>
            )}
          </div>
          <div className="border border-ink p-4 space-y-1">
            <p className="type-label-sm text-ink-muted">AVERAGE MULTI-CLASS BRIER (LOWER WINS)</p>
            <p className="type-brier-lg text-ink">
              {totals.userAvgBrier.toFixed(3)} vs {totals.modelAvgBrier.toFixed(3)}
            </p>
            <p className="type-label-sm text-ink-muted">
              Yours vs Model (range 0.000 perfect to 2.000 worst).
            </p>
          </div>
        </div>

        <div className="border border-ink p-3 text-ink space-y-1">
          <p className="type-label-sm text-ink-muted">
            FULL LOCKED TEST SET ({dsSummary.n_test.toLocaleString()} FIELD PHOTOS)
          </p>
          <p className="type-label-md">
            {dsSummary.headline_model_name}: Macro-F1 {dsSummary.test_macro_f1.toFixed(4)} | Brier{" "}
            {dsSummary.test_brier.toFixed(4)} | Top-1 Acc {(dsSummary.test_accuracy * 100).toFixed(1)}%
          </p>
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
            href="/crop/documentation"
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
      {/* Top bar */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-ink pb-2">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="type-label-md md:type-label-lg text-ink">You vs Model vs Reality</span>
          <span className="type-label-sm text-ink-muted tabular-nums">
            R{roundNumber}/{targetRounds} | {totals.userWins}-{totals.modelWins}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex border border-ink" role="tablist" aria-label="Crop dataset">
            {(
              [
                { id: "leaf", label: "Leaves (5)" },
                { id: "root", label: "Roots (4)" },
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
                  onClick={() => {
                    setRoundStep(n);
                    setTargetRounds(n);
                  }}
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

      {/* Two-column desktop layout */}
      <div className="grid grid-cols-1 md:grid-cols-[1.15fr_0.85fr] gap-4 items-start">
        {/* Left: Field photo + diagnosis choices + visitor 100-dot split */}
        <div className="space-y-3">
          <div className="border border-ink p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-1.5">
              <span className="type-label-sm text-ink-muted">
                HELD-OUT FIELD PHOTO / {currentCase.sample_id.toUpperCase()} (
                {currentCase.orig_resolution})
              </span>
              {revealed && (
                <button
                  type="button"
                  onClick={() => setShowGradCam((v) => !v)}
                  className="min-h-[44px] px-2.5 border border-ink type-label-sm cursor-pointer bg-paper text-ink hover:bg-ink/10"
                >
                  {showGradCam ? "Show raw photo" : "Show Grad-CAM heatmap"}
                </button>
              )}
            </div>

            <div className="flex flex-col sm:flex-row gap-3 items-start">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={revealed && showGradCam ? currentCase.gradcam_url : currentCase.image_url}
                alt={
                  dataset === "leaf"
                    ? `Ugandan cassava leaf sample ${currentCase.sample_id}`
                    : `Cassava root cross-section sample ${currentCase.sample_id}`
                }
                width={224}
                height={224}
                className="w-full max-w-[224px] h-auto border border-ink"
              />
              <div className="space-y-2 flex-1">
                <p className="type-label-md text-ink">
                  {dataset === "leaf"
                    ? "Inspect leaf venation, chlorosis mosaic, brown streaks, or blight burn."
                    : "Inspect the harvested root cross-section for brown corky CBSD necrosis."}
                </p>
                <p className="type-label-sm text-ink-muted">
                  Brightness {(currentCase.brightness * 100).toFixed(0)}% | Edge sharpness{" "}
                  {currentCase.sharpness.toFixed(1)}
                </p>
                <DotField
                  compact
                  caption="YOUR 100-SAMPLE CALL"
                  segments={userSegments}
                />
              </div>
            </div>
          </div>

          {/* Class picker + confidence slider */}
          {!revealed && (
            <div className="border border-ink p-3 space-y-3">
              <p className="type-label-md text-ink">1. Pick the primary diagnosis</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                {classes.map((cls, idx) => {
                  const selected = pickedIndex === idx;
                  const tok = tokens[idx] ?? "home";
                  return (
                    <button
                      key={cls.code}
                      type="button"
                      onClick={() => setPickedIndex(idx)}
                      className={`min-h-[44px] px-2.5 py-1.5 border border-ink text-left flex items-center gap-2 cursor-pointer ${
                        selected ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                      }`}
                    >
                      <span
                        aria-hidden="true"
                        className={`w-3 h-3 shrink-0 ${SWATCH_CLASS[tok]}`}
                      />
                      <span className="type-label-sm">{cls.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="space-y-1">
                <div className="flex justify-between">
                  <label htmlFor="crop-conf-slider" className="type-label-md text-ink">
                    2. Confidence in your pick ({minConf}% to 99%)
                  </label>
                  <span className="type-stat text-ink">{confidence}%</span>
                </div>
                <input
                  id="crop-conf-slider"
                  type="range"
                  min={minConf}
                  max={99}
                  step={1}
                  value={Math.max(minConf, confidence)}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                  className="dossier-slider"
                />
              </div>
            </div>
          )}

          {!revealed && (
            <button
              type="button"
              disabled={pickedIndex === null}
              onClick={handleSealCall}
              className={`w-full min-h-[44px] px-5 border border-ink type-label-md ${
                pickedIndex !== null
                  ? "bg-ink text-paper cursor-pointer hover:bg-ink/85"
                  : "bg-paper text-ink-muted cursor-not-allowed opacity-60"
              }`}
            >
              Seal my call
            </button>
          )}
        </div>

        {/* Right: Model's 100 dots under vermilion tape -> Reveal */}
        <div className="border border-ink p-3 space-y-3 bg-paper">
          <div
            className={`bg-vermilion text-on-vermilion px-3 py-1.5 type-label-md text-center seal-tape ${
              revealed ? "seal-tape-torn" : ""
            }`}
          >
            Model&apos;s call sealed
          </div>

          <DotField
            hollow={!revealed}
            caption={revealed ? "MODEL'S 100-SAMPLE CALL" : "100 SEALED DOTS"}
            segments={modelSegments}
          />

          {revealed && (
            <div className="space-y-3 pt-1">
              <div>
                <span className="verdict-stamp type-verdict">
                  {VERDICT_TEXT[revealed.verdict]}
                </span>
              </div>

              <div className="border border-ink p-2.5 space-y-1">
                <p className="type-label-sm text-ink-muted">GROUND-TRUTH FIELD LABEL</p>
                <p className="type-label-lg text-ink">{currentCase.actual_label}</p>
                {typeof currentCase.necrosis_pct === "number" && (
                  <p className="type-label-sm text-ink-muted">
                    Expert pixel-mask necrosis area: {currentCase.necrosis_pct.toFixed(2)}% of root
                  </p>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="border border-ink p-2.5 space-y-0.5">
                  <p className="type-label-sm text-ink-muted">YOUR BRIER</p>
                  <p className="type-brier-lg text-ink">{revealed.userBrier.toFixed(3)}</p>
                  <p className="type-label-sm text-ink-muted">
                    Picked {classes[revealed.pickedIndex]?.code}
                  </p>
                </div>
                <div className="border border-ink p-2.5 space-y-0.5">
                  <p className="type-label-sm text-ink-muted">MODEL BRIER</p>
                  <p className="type-brier-lg text-ink">{revealed.modelBrier.toFixed(3)}</p>
                  <p className="type-label-sm text-ink-muted">
                    Top: {classes[revealed.modelTopIndex]?.code} (
                    {((revealed.modelProbs[revealed.modelTopIndex] ?? 0) * 100).toFixed(0)}%)
                  </p>
                </div>
              </div>

              <p className="type-label-sm text-ink-muted">
                Multi-class Brier score (0.000 perfect, lower wins). Toggle &quot;Show Grad-CAM
                heatmap&quot; on the photo to inspect which leaf or root pixels drove the neural
                network.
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
                      sample_id: currentCase.sample_id,
                    })
                  }
                  className="underline type-label-sm text-ink min-h-[44px] inline-flex items-center cursor-pointer"
                >
                  Change the inputs
                </button>
                <Link
                  href="/crop/documentation"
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
