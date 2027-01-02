"use client";

import { useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import { postHealthPredict, type ApiMode } from "../lib/api";
import type {
  HealthDatasetKey,
  HealthExamplesFile,
  HealthPredictResult,
  HealthSummaryFile,
} from "../lib/types";
import { DossierShell } from "./DossierShell";
import { DotField } from "./DotField";
import { SimulateQuickGuide } from "./GlossaryBlocks";
import { HealthChallenge } from "./HealthChallenge";
import { HealthMedicalNotice } from "./HealthMedicalNotice";

interface HealthSimulateClientProps {
  summary: HealthSummaryFile;
  examples: HealthExamplesFile;
}

export function HealthSimulateClient({ summary, examples }: HealthSimulateClientProps) {
  const searchParams = useSearchParams();
  const [apiMode, setApiMode] = useState<ApiMode>("saved");
  const [inChallenge, setInChallenge] = useState(
    () => searchParams.get("mode") === "challenge"
  );
  const [dataset, setDataset] = useState<HealthDatasetKey>("clinic");

  const [selectedExId, setSelectedExId] = useState<Record<HealthDatasetKey, string>>({
    clinic: examples.clinic[2]?.id ?? examples.clinic[0]?.id ?? "demo-high",
    survey: examples.survey[1]?.id ?? examples.survey[0]?.id ?? "demo-mod",
  });

  // Live fields state (initialized from selected example)
  const [liveFields, setLiveFields] = useState<Record<HealthDatasetKey, Record<string, number>>>({
    clinic: { ...(examples.clinic[2]?.result.fields ?? examples.clinic[0].result.fields) },
    survey: { ...(examples.survey[1]?.result.fields ?? examples.survey[0].result.fields) },
  });
  const [liveResult, setLiveResult] = useState<HealthPredictResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleModeResolved = useCallback((mode: ApiMode) => {
    setApiMode(mode);
  }, []);

  const isLive = apiMode === "live";
  const dsExamples = examples[dataset];
  const activeSaved =
    dsExamples.find((e) => e.id === selectedExId[dataset]) ?? dsExamples[0];
  const displayed: HealthPredictResult =
    isLive && liveResult && liveResult.dataset === dataset ? liveResult : activeSaved.result;

  const currentFields = liveFields[dataset];
  const bpInvalid =
    dataset === "clinic" && currentFields.ap_lo >= currentFields.ap_hi;

  function updateField(key: string, val: number) {
    setLiveFields((prev) => ({
      ...prev,
      [dataset]: { ...prev[dataset], [key]: val },
    }));
  }

  function handleReset() {
    const baseEx = dsExamples[0];
    setSelectedExId((prev) => ({ ...prev, [dataset]: baseEx.id }));
    setLiveFields((prev) => ({ ...prev, [dataset]: { ...baseEx.result.fields } }));
    setLiveResult(null);
    setError(null);
  }

  async function runLivePredictFor(ds: HealthDatasetKey, fields: Record<string, number>) {
    if (!isLive) return;
    if (ds === "clinic" && fields.ap_lo >= fields.ap_hi) return;
    setLoading(true);
    setError(null);
    try {
      const res = await postHealthPredict({ dataset: ds, fields });
      setLiveResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Live prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  async function runLivePredict() {
    await runLivePredictFor(dataset, currentFields);
  }

  function handleExitChallenge(prefill?: {
    dataset: HealthDatasetKey;
    fields: Record<string, number>;
  }) {
    setInChallenge(false);
    if (prefill) {
      setDataset(prefill.dataset);
      setLiveFields((prev) => ({ ...prev, [prefill.dataset]: prefill.fields }));
      setLiveResult(null);
      if (isLive) {
        void runLivePredictFor(prefill.dataset, prefill.fields);
      }
    }
  }

  return (
    <DossierShell
      project="health"
      activeTab="simulate"
      showModeBanner={!inChallenge}
      onModeResolved={handleModeResolved}
    >
      <div className="space-y-4">
        <HealthMedicalNotice />

        {inChallenge ? (
          <HealthChallenge
            dataset={dataset}
            onChangeDataset={setDataset}
            summary={summary}
            onExitToSimulate={handleExitChallenge}
          />
        ) : (
          <div className="space-y-5">
            {/* Header + Challenge button */}
            <div className="border-b border-ink pb-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="space-y-1">
                <p className="type-label-sm text-ink-muted">PROJECT 02 / SIMULATE</p>
                <h1 className="type-verdict text-ink">SCREENING WHAT-IF SIMULATOR</h1>
              </div>
              <button
                type="button"
                onClick={() => setInChallenge(true)}
                className="min-h-[48px] px-5 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85 shrink-0"
              >
                Challenge the model
              </button>
            </div>

            {/* Dataset switch */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex border border-ink" role="tablist" aria-label="Dataset">
                {(
                  [
                    { id: "clinic", label: "Clinic exam (70k)" },
                    { id: "survey", label: "Health survey (253k)" },
                  ] as const
                ).map((d) => (
                  <button
                    key={d.id}
                    type="button"
                    role="tab"
                    aria-selected={dataset === d.id}
                    onClick={() => {
                      setDataset(d.id);
                      setLiveResult(null);
                      setError(null);
                    }}
                    className={`min-h-[44px] px-4 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                      dataset === d.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                    }`}
                  >
                    {d.label}
                  </button>
                ))}
              </div>
              <p className="type-label-sm text-ink-muted">
                Shows how the model&apos;s output changes for modified inputs, not causal treatment
                effects.
              </p>
            </div>

            {/* Main 2-column grid */}
            <div className="grid grid-cols-1 md:grid-cols-[1fr_1fr] gap-6 items-start">
              {/* Left: inputs or saved examples */}
              <div className="border border-ink p-4 space-y-4">
                {isLive ? (
                  <>
                    <div className="flex items-center justify-between border-b border-ink pb-2">
                      <p className="type-label-md text-ink">LIVE INPUTS</p>
                      <button
                        type="button"
                        onClick={handleReset}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>

                    {dataset === "clinic" ? (
                      <div className="space-y-3">
                        <p className="text-ink-muted">
                          Systolic (pumping) and diastolic (resting) blood pressure in mm Hg;
                          typical normal is ~120/80.
                        </p>
                        <div className="grid grid-cols-2 gap-3">
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Systolic BP (70-240)</span>
                            <input
                              type="number"
                              min={70}
                              max={240}
                              value={currentFields.ap_hi}
                              onChange={(e) => updateField("ap_hi", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            />
                          </label>
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Diastolic BP (40-180)</span>
                            <input
                              type="number"
                              min={40}
                              max={180}
                              value={currentFields.ap_lo}
                              onChange={(e) => updateField("ap_lo", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            />
                          </label>
                        </div>
                        {bpInvalid && (
                          <p role="alert" className="type-label-sm text-ink border border-ink p-2">
                            Diastolic BP must be lower than systolic BP.
                          </p>
                        )}
                        <div className="grid grid-cols-2 gap-3">
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Age (30-65)</span>
                            <input
                              type="number"
                              min={30}
                              max={65}
                              value={Math.round(currentFields.age_years)}
                              onChange={(e) => updateField("age_years", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            />
                          </label>
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Weight kg (35-200)</span>
                            <input
                              type="number"
                              min={35}
                              max={200}
                              value={Math.round(currentFields.weight)}
                              onChange={(e) => updateField("weight", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            />
                          </label>
                        </div>
                        <p className="text-ink-muted">
                          Cholesterol and glucose are recorded as lab tiers (1 normal to 3 well
                          above normal).
                        </p>
                        <div className="grid grid-cols-2 gap-3">
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Cholesterol</span>
                            <select
                              value={currentFields.cholesterol}
                              onChange={(e) => updateField("cholesterol", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            >
                              <option value={1}>Normal</option>
                              <option value={2}>Above normal</option>
                              <option value={3}>Well above normal</option>
                            </select>
                          </label>
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">Glucose</span>
                            <select
                              value={currentFields.gluc}
                              onChange={(e) => updateField("gluc", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            >
                              <option value={1}>Normal</option>
                              <option value={2}>Above normal</option>
                              <option value={3}>Well above normal</option>
                            </select>
                          </label>
                        </div>
                        <div className="flex flex-wrap gap-3">
                          {(
                            [
                              ["smoke", "Smoker"],
                              ["alco", "Alcohol"],
                              ["active", "Physically active"],
                            ] as const
                          ).map(([k, lbl]) => (
                            <label
                              key={k}
                              className="inline-flex items-center gap-2 min-h-[44px] border border-ink px-3 cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={currentFields[k] === 1}
                                onChange={(e) => updateField(k, e.target.checked ? 1 : 0)}
                              />
                              <span className="type-label-sm">{lbl}</span>
                            </label>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-3">
                        <p className="text-ink-muted">
                          BMI is weight/height² (kg/m²); general health is self-rated from 1
                          (excellent) to 5 (poor).
                        </p>
                        <div className="grid grid-cols-2 gap-3">
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">BMI (12-98)</span>
                            <input
                              type="number"
                              min={12}
                              max={98}
                              step={0.5}
                              value={currentFields.bmi}
                              onChange={(e) => updateField("bmi", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            />
                          </label>
                          <label className="space-y-1 block">
                            <span className="type-label-sm block">General health (1-5)</span>
                            <select
                              value={currentFields.gen_hlth}
                              onChange={(e) => updateField("gen_hlth", Number(e.target.value))}
                              className="w-full min-h-[44px] border border-ink bg-paper px-2"
                            >
                              <option value={1}>1 - Excellent</option>
                              <option value={2}>2 - Very good</option>
                              <option value={3}>3 - Good</option>
                              <option value={4}>4 - Fair</option>
                              <option value={5}>5 - Poor</option>
                            </select>
                          </label>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {(
                            [
                              ["high_bp", "High BP"],
                              ["high_chol", "High chol"],
                              ["diabetes_status", "Diabetes"],
                              ["smoker", "Smoker"],
                              ["phys_activity", "Active"],
                              ["diff_walk", "Walk diff"],
                            ] as const
                          ).map(([k, lbl]) => (
                            <label
                              key={k}
                              className="inline-flex items-center gap-2 min-h-[44px] border border-ink px-3 cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={currentFields[k] === 1}
                                onChange={(e) => updateField(k, e.target.checked ? 1 : 0)}
                              />
                              <span className="type-label-sm">{lbl}</span>
                            </label>
                          ))}
                        </div>
                      </div>
                    )}

                    <button
                      type="button"
                      disabled={loading || bpInvalid}
                      onClick={runLivePredict}
                      className="w-full min-h-[44px] bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85 disabled:opacity-40"
                    >
                      {loading ? "Scoring..." : "Update model output"}
                    </button>

                    {error && (
                      <div role="alert" className="border border-ink p-2.5 space-y-2">
                        <p className="type-label-sm">
                          Live request failed: {error}. Showing saved example.
                        </p>
                        <button
                          type="button"
                          onClick={runLivePredict}
                          className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer"
                        >
                          Retry
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between border-b border-ink pb-2">
                      <p className="type-label-md text-ink">PREPARED PATIENT EXAMPLES</p>
                      <button
                        type="button"
                        onClick={handleReset}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>
                    <p className="text-ink-muted">
                      Saved on {examples.meta.generated_at_utc.slice(0, 10)}. Run the local API to
                      edit measurements live.
                    </p>
                    <div className="space-y-2">
                      {dsExamples.map((ex) => (
                        <button
                          key={ex.id}
                          type="button"
                          onClick={() =>
                            setSelectedExId((prev) => ({ ...prev, [dataset]: ex.id }))
                          }
                          className={`w-full text-left min-h-[44px] px-3 py-2 border border-ink type-label-sm cursor-pointer ${
                            selectedExId[dataset] === ex.id
                              ? "bg-ink text-paper"
                              : "bg-paper text-ink hover:bg-ink/10"
                          }`}
                        >
                          {ex.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Right: Model output */}
              <div className="border border-ink p-4 space-y-4">
                <div className="border-b border-ink pb-2 space-y-1">
                  <p className="type-label-sm text-ink-muted">
                    {isLive && liveResult && liveResult.dataset === dataset
                      ? "LIVE MODEL OUTPUT"
                      : `SAVED EXAMPLE (${examples.meta.generated_at_utc.slice(0, 10)})`}
                  </p>
                  <p className="type-brier-lg text-ink">
                    {(displayed.probability * 100).toFixed(1)}%
                  </p>
                  <p className="type-label-md text-ink">
                    Screening cutoff {(displayed.cutoff * 100).toFixed(1)}% -{" "}
                    <strong>{displayed.flagged ? "FLAGGED FOR FOLLOW-UP" : "BELOW CUTOFF"}</strong>
                  </p>
                  <p className="type-label-sm text-ink-muted">
                    {displayed.risk_tier} | {displayed.model_name}. Screening cutoff is tuned on
                    validation for ~90% sensitivity.
                  </p>
                </div>

                <DotField
                  caption="Model's calibrated probability (per 100 similar records)"
                  segments={[
                    { key: "pos", label: "Disease", prob: displayed.probability, token: "home" },
                    {
                      key: "neg",
                      label: "No disease",
                      prob: 1 - displayed.probability,
                      token: "hollow-muted",
                    },
                  ]}
                />

                <p className="type-label-sm text-ink-muted border-t border-ink/30 pt-2">
                  This shows how the model&apos;s output changes for a given profile, not a medical
                  diagnosis or causal risk reduction.
                </p>
              </div>
            </div>

            <SimulateQuickGuide project="health" />
          </div>
        )}
      </div>
    </DossierShell>
  );
}
