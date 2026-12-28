"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import {
  binaryBrier,
  buildBinaryProbsFromSlider,
  judgeRound,
  shuffleItems,
  type RoundVerdict,
} from "../lib/scoring";
import type {
  HealthCase,
  HealthCasesFile,
  HealthDatasetKey,
  HealthSummaryFile,
} from "../lib/types";
import { DotField, type DotSegment } from "./DotField";

interface HealthChallengeProps {
  dataset: HealthDatasetKey;
  onChangeDataset: (ds: HealthDatasetKey) => void;
  summary: HealthSummaryFile;
  onExitToSimulate: (prefill?: { dataset: HealthDatasetKey; fields: Record<string, number> }) => void;
}

interface CompletedHealthRound {
  record: HealthCase;
  userProb: number;
  modelProb: number;
  userBrier: number;
  modelBrier: number;
  verdict: RoundVerdict;
}

const CHOL_GLUC_LABEL: Record<number, string> = {
  1: "Normal",
  2: "Above normal",
  3: "Well above normal",
};

const GEN_HLTH_LABEL: Record<number, string> = {
  1: "Excellent",
  2: "Very good",
  3: "Good",
  4: "Fair",
  5: "Poor",
};

const AGE_BRACKET_LABEL: Record<number, string> = {
  1: "18-24",
  2: "25-29",
  3: "30-34",
  4: "35-39",
  5: "40-44",
  6: "45-49",
  7: "50-54",
  8: "55-59",
  9: "60-64",
  10: "65-69",
  11: "70-74",
  12: "75-79",
  13: "80+",
};

const VERDICT_TEXT: Record<RoundVerdict, string> = {
  user: "Your call was closer",
  model: "The model was closer",
  even: "Even",
};

function formatPatientFacts(dataset: HealthDatasetKey, f: Record<string, number>): Array<[string, string]> {
  if (dataset === "clinic") {
    const bmi = f.height > 0 ? f.weight / ((f.height / 100) * (f.height / 100)) : 0;
    return [
      ["Age / Sex", `${Math.round(f.age_years)}y, ${f.sex === 1 ? "Male" : "Female"}`],
      ["Blood pressure", `${Math.round(f.ap_hi)}/${Math.round(f.ap_lo)} mm Hg`],
      ["Height / Weight", `${Math.round(f.height)} cm, ${Math.round(f.weight)} kg (BMI ${bmi.toFixed(1)})`],
      ["Cholesterol", CHOL_GLUC_LABEL[f.cholesterol] ?? String(f.cholesterol)],
      ["Glucose", CHOL_GLUC_LABEL[f.gluc] ?? String(f.gluc)],
      [
        "Lifestyle",
        `${f.smoke ? "Smoker" : "Non-smoker"}, ${f.alco ? "Alcohol" : "No alcohol"}, ${f.active ? "Active" : "Inactive"}`,
      ],
    ];
  }
  const bmiStr = typeof f.bmi === "number" ? f.bmi.toFixed(1) : "—";
  return [
    ["Age / Sex", `${AGE_BRACKET_LABEL[f.age_bracket] ?? f.age_bracket ?? "—"}, ${f.sex === 1 ? "Male" : "Female"}`],
    ["BMI / General health", `BMI ${bmiStr}, ${GEN_HLTH_LABEL[f.gen_hlth] ?? f.gen_hlth ?? "—"}`],
    ["BP / Cholesterol", `${f.high_bp ? "High BP" : "Normal BP"}, ${f.high_chol ? "High chol" : "Normal chol"}`],
    ["Diabetes / Stroke", `${f.diabetes_status ? "Diabetes" : "No diabetes"}, ${f.stroke ? "Prior stroke" : "No stroke"}`],
    ["Mobility / Days ill", `${f.diff_walk ? "Diff walking" : "No walk diff"}, ${Math.round(f.phys_hlth ?? 0)} phys / ${Math.round(f.ment_hlth ?? 0)} ment days`],
    ["Lifestyle", `${f.smoker ? "Smoker" : "Non-smoker"}, ${f.phys_activity ? "Active" : "Inactive"}`],
  ];
}

export function HealthChallenge({
  dataset,
  onChangeDataset,
  summary,
  onExitToSimulate,
}: HealthChallengeProps) {
  const [casesData, setCasesData] = useState<HealthCasesFile | null>(null);
  const [loadedDataset, setLoadedDataset] = useState<HealthDatasetKey | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [deck, setDeck] = useState<HealthCase[]>([]);
  const [cursor, setCursor] = useState(0);
  const [roundStep, setRoundStep] = useState<3 | 5 | 10>(5);
  const [targetRounds, setTargetRounds] = useState<number>(5);

  const defaultSlider = dataset === "clinic" ? 50 : 10;
  const [sliderVal, setSliderVal] = useState<number>(defaultSlider);
  const [sliderMoved, setSliderMoved] = useState(false);
  const [revealed, setRevealed] = useState<CompletedHealthRound | null>(null);
  const [history, setHistory] = useState<CompletedHealthRound[]>([]);
  const [showSummary, setShowSummary] = useState(false);

  useEffect(() => {
    let active = true;
    const url = `/data/health/cases_${dataset}.json`;
    fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load cases (${res.status})`);
        return res.json() as Promise<HealthCasesFile>;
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
        setSliderVal(dataset === "clinic" ? 50 : 10);
        setSliderMoved(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load test records.");
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  const currentRecord = loadedDataset === dataset ? (deck[cursor] ?? null) : null;
  const dsSummary = summary.datasets[dataset];

  const [userPosProb, userNegProb] = buildBinaryProbsFromSlider(sliderVal);
  const userSegments: DotSegment[] = [
    { key: "pos", label: "Disease", prob: userPosProb, token: "home" },
    { key: "neg", label: "No disease", prob: userNegProb, token: "hollow-muted" },
  ];

  const modelSegments: DotSegment[] = currentRecord
    ? [
        { key: "pos", label: "Disease", prob: currentRecord.model_prob, token: "home" },
        { key: "neg", label: "No disease", prob: 1 - currentRecord.model_prob, token: "hollow-muted" },
      ]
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
    if (!currentRecord || !sliderMoved || revealed) return;
    const uBrier = binaryBrier(userPosProb, currentRecord.actual);
    const mBrier = binaryBrier(currentRecord.model_prob, currentRecord.actual);
    const verdict = judgeRound(uBrier, mBrier);
    const round: CompletedHealthRound = {
      record: currentRecord,
      userProb: userPosProb,
      modelProb: currentRecord.model_prob,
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
    setSliderVal(dataset === "clinic" ? 50 : 10);
    setSliderMoved(false);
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
    setSliderVal(dataset === "clinic" ? 50 : 10);
    setSliderMoved(false);
    setCursor((c) => (c + 1 < deck.length ? c + 1 : 0));
  }

  function handleSelectRoundLength(n: 3 | 5 | 10) {
    setRoundStep(n);
    setTargetRounds(n);
    setHistory([]);
    setRevealed(null);
    setSliderVal(dataset === "clinic" ? 50 : 10);
    setSliderMoved(false);
    setShowSummary(false);
    if (casesData) {
      setDeck(shuffleItems(casesData.cases));
      setCursor(0);
    }
  }

  if (loadError) {
    return (
      <div className="border border-ink p-4 space-y-3">
        <p className="type-label-lg text-ink">Could not load test records</p>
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

  if (!currentRecord) {
    return (
      <div className="space-y-3" aria-busy="true" aria-label="Loading test records">
        <div className="h-6 border border-ink bg-ink/10 w-2/3" />
        <div className="h-24 border border-ink bg-ink/10 w-full" />
        <div className="h-28 border border-ink bg-ink/10 w-full" />
      </div>
    );
  }

  if (showSummary) {
    const overall: RoundVerdict = judgeRound(totals.userAvgBrier, totals.modelAvgBrier);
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
            <p className="type-label-sm text-ink-muted">ROUNDS CLOSER</p>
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
              Yours vs Model. Rounds closer and average Brier can disagree.
            </p>
          </div>
        </div>

        <div className="border border-ink p-3 text-ink">
          <p className="type-label-sm text-ink-muted">
            FULL LOCKED TEST SET ({dsSummary.n_test.toLocaleString()} RECORDS)
          </p>
          <p className="type-label-md">
            Model Brier {dsSummary.test_brier.toFixed(4)} | Prevalence prior Brier{" "}
            {dsSummary.baselines.prevalence_prior_brier.toFixed(4)}
          </p>
        </div>

        <div className="border border-ink p-3 space-y-1.5 text-ink">
          <p className="type-label-sm text-ink-muted">HOW TO READ THIS SCORE</p>
          <ul className="list-disc pl-5 space-y-1 type-label-sm">
            <li>
              <strong>Scale:</strong> 0.000 is perfect; 0.250 is a 50/50 coin flip; Prior Brier (
              {dsSummary.baselines.prevalence_prior_brier.toFixed(3)}) is guessing the cohort base
              rate ({(dsSummary.prevalence * 100).toFixed(1)}%) every time. Lower is better.
            </li>
            <li>
              <strong>Why Brier matters here:</strong> calibrated risk probabilities let screening
              tools set a ~90% sensitivity cutoff instead of a bare yes/no guess.
            </li>
            <li>
              <strong>Rounds closer vs average Brier:</strong> one overconfident miss penalizes your
              average quadratically, so the two tallies can disagree.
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
            href="/health/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink border border-ink type-label-md inline-flex items-center hover:bg-ink/10"
          >
            See the documentation
          </Link>
        </div>
      </div>
    );
  }

  const roundNumber = revealed ? history.length : history.length + 1;
  const facts = formatPatientFacts(dataset, currentRecord.fields);

  return (
    <div className="space-y-2.5">
      {/* Row 1: Header + round + dataset toggle + exit */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-ink pb-1.5">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="type-label-md md:type-label-lg text-ink">You vs Model vs Reality</span>
          <span className="type-label-sm text-ink-muted tabular-nums">
            R{roundNumber}/{targetRounds} | {totals.userWins}-{totals.modelWins}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex border border-ink" role="tablist" aria-label="Health dataset">
            {(
              [
                { id: "clinic", label: "Clinic" },
                { id: "survey", label: "Survey" },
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

      {/* Main 2-column desktop / stacked phone */}
      <div className="grid grid-cols-1 md:grid-cols-[1.15fr_0.85fr] gap-3 md:gap-6 items-start">
        <div className="space-y-2 md:space-y-3">
          {/* Anonymised patient record */}
          <div className="border border-ink p-2.5 space-y-1.5">
            <div className="flex items-baseline justify-between gap-2 border-b border-ink/40 pb-1">
              <p className="type-label-md text-ink">
                ANONYMISED {dsSummary.label.toUpperCase()} RECORD
              </p>
              <span className="type-label-sm text-ink-muted">
                Base rate {(dsSummary.prevalence * 100).toFixed(1)}%
              </span>
            </div>
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1">
              {facts.map(([k, v]) => (
                <div key={k} className="flex justify-between sm:block gap-2">
                  <dt className="type-label-sm text-ink-muted">{k}</dt>
                  <dd className="type-label-md text-ink">{v}</dd>
                </div>
              ))}
            </dl>
          </div>

          {/* Visitor 10x10 dot field */}
          <div className="border border-ink p-2 md:p-3">
            <DotField
              compact
              caption="Of 100 patients like this, how many have heart disease?"
              segments={userSegments}
            />
          </div>

          {/* Single 1..99 slider */}
          {!revealed && (
            <div className="space-y-2">
              <div className="space-y-0">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor="health-slider" className="type-label-sm text-ink">
                    Your estimate (1 to 99 of 100)
                  </label>
                  <span className="type-label-md text-ink tabular-nums">
                    {sliderMoved ? `${sliderVal} / 100` : "Move slider"}
                  </span>
                </div>
                <input
                  id="health-slider"
                  type="range"
                  min={1}
                  max={99}
                  step={1}
                  value={sliderVal}
                  onPointerDown={() => setSliderMoved(true)}
                  onKeyDown={() => setSliderMoved(true)}
                  onChange={(e) => {
                    setSliderVal(Number(e.target.value));
                    setSliderMoved(true);
                  }}
                  className="dossier-slider"
                />
                {dataset === "survey" && (
                  <p className="text-ink-muted">
                    Survey base rate is ~10%; very low-risk records can score under 1%.
                  </p>
                )}
              </div>

              <div className="md:hidden bg-vermilion text-on-vermilion px-3 py-1 type-label-sm text-center border border-ink">
                Model&apos;s call sealed
              </div>

              <button
                type="button"
                disabled={!sliderMoved}
                onClick={handleSealCall}
                className="w-full min-h-[44px] md:min-h-[48px] px-4 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85 disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Seal my call
              </button>
            </div>
          )}
        </div>

        {/* Right column (desktop sealed panel, Reveal on both phone & desktop) */}
        <div className={`border border-ink p-3 md:p-4 space-y-4 ${!revealed ? "hidden md:block" : ""}`}>
          <div className="flex items-center justify-between gap-2 border-b border-ink pb-2">
            <p className="type-label-md text-ink">MODEL&apos;S CALL</p>
            <p className="type-label-sm text-ink-muted">{dsSummary.label.toUpperCase()}</p>
          </div>

          <div className="relative">
            <DotField
              hollow={!revealed}
              caption={
                revealed
                  ? `Model output: ${(revealed.modelProb * 100).toFixed(1)}% (cutoff ${(dsSummary.cutoff * 100).toFixed(1)}%)`
                  : undefined
              }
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

          {revealed && (
            <div className="space-y-4 border-t border-ink pt-3" aria-live="polite">
              <div>
                <p className="type-label-sm text-ink-muted">RECORDED OUTCOME</p>
                <p className="type-stat text-ink">
                  {revealed.record.actual === 1
                    ? "Heart disease recorded"
                    : "No heart disease recorded"}
                </p>
              </div>

              <div className="py-1">
                <span className="verdict-stamp type-verdict">
                  {VERDICT_TEXT[revealed.verdict]}
                </span>
              </div>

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
                  wins · 0.00 = perfect, 0.25 = 50/50 flip; confident misses cost quadratically)
                </p>
              </div>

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
                  onClick={() =>
                    onExitToSimulate({ dataset, fields: { ...revealed.record.fields } })
                  }
                  className="min-h-[44px] underline type-label-sm text-ink cursor-pointer"
                >
                  Change the inputs
                </button>
                <Link
                  href="/health/documentation"
                  className="min-h-[44px] inline-flex items-center underline type-label-sm text-ink"
                >
                  See the documentation
                </Link>
              </div>
            </div>
          )}

          <p className="type-label-sm text-ink-muted border-t border-ink/30 pt-2">
            Over {dsSummary.n_test.toLocaleString()} test records: Model Brier{" "}
            {dsSummary.test_brier.toFixed(4)} | Prior Brier{" "}
            {dsSummary.baselines.prevalence_prior_brier.toFixed(4)}
          </p>
        </div>
      </div>
    </div>
  );
}
