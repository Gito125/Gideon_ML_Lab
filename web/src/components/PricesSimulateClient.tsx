"use client";

import { useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import { postPricesForecast, type ApiMode } from "../lib/api";
import type {
  PricesDatasetKey,
  PricesExamplesFile,
  PricesForecastResult,
  PricesSummaryFile,
} from "../lib/types";
import { DossierShell } from "./DossierShell";
import { SimulateQuickGuide } from "./GlossaryBlocks";
import { PriceSparkline, PricesChallenge } from "./PricesChallenge";

interface PricesSimulateClientProps {
  summary: PricesSummaryFile;
  examples: PricesExamplesFile;
}

function fmtMoney(val: number, currency: string): string {
  const digits = val >= 100 ? 0 : 2;
  return `${val.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} ${currency}`;
}

export function PricesSimulateClient({ summary, examples }: PricesSimulateClientProps) {
  const searchParams = useSearchParams();
  const [apiMode, setApiMode] = useState<ApiMode>("saved");
  const [inChallenge, setInChallenge] = useState(
    () => searchParams.get("mode") === "challenge"
  );
  const [dataset, setDataset] = useState<PricesDatasetKey>("uganda");

  const [selectedExId, setSelectedExId] = useState<Record<PricesDatasetKey, string>>({
    uganda: examples.uganda[0]?.id ?? "base-h1",
    east_africa: examples.east_africa[0]?.id ?? "base-h1",
  });

  const [seriesId, setSeriesId] = useState<Record<PricesDatasetKey, string>>({
    uganda:
      examples.uganda[0]?.result.series_id ??
      summary.series_catalog.uganda[0]?.series_id ??
      "",
    east_africa:
      examples.east_africa[0]?.result.series_id ??
      summary.series_catalog.east_africa[0]?.series_id ??
      "",
  });
  const [horizon, setHorizon] = useState<1 | 3 | 6>(1);
  const [localShock, setLocalShock] = useState<number>(0);
  const [regionalShock, setRegionalShock] = useState<number>(0);
  const [fxShock, setFxShock] = useState<number>(0);

  const [liveResult, setLiveResult] = useState<PricesForecastResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleModeResolved = useCallback((mode: ApiMode) => {
    setApiMode(mode);
  }, []);

  const isLive = apiMode === "live";
  const dsExamples = examples[dataset];
  const activeSaved =
    dsExamples.find((e) => e.id === selectedExId[dataset]) ?? dsExamples[0];
  const displayed: PricesForecastResult =
    isLive && liveResult && liveResult.dataset === dataset ? liveResult : activeSaved.result;

  const catalog = summary.series_catalog[dataset];

  async function runLiveForecast(
    ds: PricesDatasetKey,
    sid: string,
    h: 1 | 3 | 6,
    ls: number,
    rs: number,
    fs: number
  ) {
    if (!isLive) return;
    setLoading(true);
    setError(null);
    try {
      const res = await postPricesForecast({
        dataset: ds,
        series_id: sid,
        horizon: h,
        local_shock_pct: ls,
        regional_shock_pct: rs,
        fx_shock_pct: fs,
      });
      setLiveResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Live forecast request failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    const firstEx = dsExamples[0];
    setSelectedExId((prev) => ({ ...prev, [dataset]: firstEx.id }));
    setSeriesId((prev) => ({ ...prev, [dataset]: firstEx.result.series_id }));
    setHorizon(1);
    setLocalShock(0);
    setRegionalShock(0);
    setFxShock(0);
    setLiveResult(null);
    setError(null);
  }

  function handleExitChallenge(prefill?: { dataset: PricesDatasetKey; series_id: string }) {
    setInChallenge(false);
    if (prefill) {
      setDataset(prefill.dataset);
      const existsInCatalog = summary.series_catalog[prefill.dataset].some(
        (s) => s.series_id === prefill.series_id
      );
      const targetSid = existsInCatalog
        ? prefill.series_id
        : summary.series_catalog[prefill.dataset][0]?.series_id ?? "";
      setSeriesId((prev) => ({ ...prev, [prefill.dataset]: targetSid }));
      setHorizon(1);
      setLocalShock(0);
      setRegionalShock(0);
      setFxShock(0);
      setLiveResult(null);
      if (isLive && targetSid) {
        void runLiveForecast(prefill.dataset, targetSid, 1, 0, 0, 0);
      }
    }
  }

  return (
    <DossierShell
      project="prices"
      activeTab="simulate"
      showModeBanner={!inChallenge}
      onModeResolved={handleModeResolved}
    >
      <div className="space-y-4">
        {inChallenge ? (
          <PricesChallenge
            dataset={dataset}
            onChangeDataset={setDataset}
            summary={summary}
            onExitToSimulate={handleExitChallenge}
          />
        ) : (
          <div className="space-y-5">
            {/* Header + Challenge CTA */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ink pb-3">
              <div>
                <p className="type-label-sm text-ink-muted">PROJECT 04 / SIMULATE &amp; CHALLENGE</p>
                <h1 className="type-verdict text-ink">MARKET SHOCK &amp; HORIZON SIMULATOR</h1>
              </div>
              <button
                type="button"
                onClick={() => setInChallenge(true)}
                className="min-h-[44px] px-5 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
              >
                Challenge the model
              </button>
            </div>

            {/* Dataset tabs + Reset */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex border border-ink" role="tablist" aria-label="Market scope">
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
                    aria-selected={dataset === tab.id}
                    onClick={() => {
                      setDataset(tab.id);
                      setLiveResult(null);
                      setError(null);
                    }}
                    className={`min-h-[44px] px-3 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                      dataset === tab.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={handleReset}
                className="min-h-[44px] px-4 border border-ink type-label-md cursor-pointer hover:bg-ink/10"
              >
                Reset
              </button>
            </div>

            {/* Controls vs Forecast readout */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 items-start">
              {/* Left: Prepared scenarios (saved mode) or live shock controls */}
              <div className="border border-ink p-4 space-y-4">
                {!isLive ? (
                  <div className="space-y-2">
                    <p className="type-label-md text-ink">Prepared market &amp; shock scenarios</p>
                    <p className="text-ink-muted">
                      Select a saved scenario below, or run <code>pnpm dev:all</code> locally to
                      query any market, horizon, and custom supply or FX shock live.
                    </p>
                    <div className="space-y-1.5 pt-1">
                      {dsExamples.map((ex) => {
                        const active = ex.id === activeSaved.id;
                        return (
                          <button
                            key={ex.id}
                            type="button"
                            onClick={() =>
                              setSelectedExId((prev) => ({ ...prev, [dataset]: ex.id }))
                            }
                            className={`w-full min-h-[44px] px-3 py-2 text-left border border-ink type-label-sm cursor-pointer ${
                              active ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                            }`}
                          >
                            {ex.label} ({ex.result.market} - {ex.result.commodity})
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="space-y-1">
                      <label htmlFor="prices-series-select" className="type-label-md text-ink block">
                        Market &amp; commodity series
                      </label>
                      <select
                        id="prices-series-select"
                        value={seriesId[dataset]}
                        onChange={(e) => {
                          const nextSid = e.target.value;
                          setSeriesId((prev) => ({ ...prev, [dataset]: nextSid }));
                          void runLiveForecast(
                            dataset,
                            nextSid,
                            horizon,
                            localShock,
                            regionalShock,
                            fxShock
                          );
                        }}
                        className="w-full min-h-[44px] px-2.5 border border-ink bg-paper text-ink type-label-sm"
                      >
                        {catalog.map((s) => (
                          <option key={s.series_id} value={s.series_id}>
                            {s.country_iso} | {s.market} - {s.commodity} ({s.pricetype}/{s.unit},{" "}
                            {s.currency})
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1">
                      <span className="type-label-md text-ink block">Forecast horizon</span>
                      <div className="inline-flex border border-ink">
                        {([1, 3, 6] as const).map((h) => (
                          <button
                            key={h}
                            type="button"
                            onClick={() => {
                              setHorizon(h);
                              void runLiveForecast(
                                dataset,
                                seriesId[dataset],
                                h,
                                localShock,
                                regionalShock,
                                fxShock
                              );
                            }}
                            className={`min-h-[44px] px-4 type-label-sm border-r last:border-r-0 border-ink cursor-pointer ${
                              horizon === h
                                ? "bg-ink text-paper"
                                : "bg-paper text-ink hover:bg-ink/10"
                            }`}
                          >
                            {h} month{h > 1 ? "s" : ""}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="local-shock" className="type-label-sm text-ink">
                          Local price jump / drop
                        </label>
                        <span className="type-label-md text-ink tabular-nums">
                          {localShock >= 0 ? `+${localShock}%` : `${localShock}%`}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Simulates a sudden local shortage (+%) or bumper harvest (-%) in this market.
                      </p>
                      <input
                        id="local-shock"
                        type="range"
                        min={-30}
                        max={40}
                        step={5}
                        value={localShock}
                        onChange={(e) => setLocalShock(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="regional-shock" className="type-label-sm text-ink">
                          Neighboring-country price spike
                        </label>
                        <span className="type-label-md text-ink tabular-nums">
                          {regionalShock >= 0 ? `+${regionalShock}%` : `${regionalShock}%`}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Simulates food prices rising or falling across neighboring East African markets.
                      </p>
                      <input
                        id="regional-shock"
                        type="range"
                        min={-30}
                        max={40}
                        step={5}
                        value={regionalShock}
                        onChange={(e) => setRegionalShock(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="fx-shock" className="type-label-sm text-ink">
                          Currency weakening (FX)
                        </label>
                        <span className="type-label-md text-ink tabular-nums">
                          {fxShock >= 0 ? `+${fxShock}%` : `${fxShock}%`}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Simulates local currency losing value against USD (+%), raising import and transport costs.
                      </p>
                      <input
                        id="fx-shock"
                        type="range"
                        min={-20}
                        max={30}
                        step={5}
                        value={fxShock}
                        onChange={(e) => setFxShock(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <button
                      type="button"
                      disabled={loading}
                      onClick={() =>
                        void runLiveForecast(
                          dataset,
                          seriesId[dataset],
                          horizon,
                          localShock,
                          regionalShock,
                          fxShock
                        )
                      }
                      className="w-full min-h-[44px] px-4 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
                    >
                      {loading ? "Running forecast..." : "Update live forecast"}
                    </button>
                  </div>
                )}
              </div>

              {/* Right: Forecast + conformal interval readout */}
              <div className="border border-ink p-4 space-y-4">
                {error ? (
                  <div className="border border-ink p-3 space-y-2">
                    <p className="type-label-md text-ink">{error}</p>
                    <button
                      type="button"
                      onClick={() =>
                        void runLiveForecast(
                          dataset,
                          seriesId[dataset],
                          horizon,
                          localShock,
                          regionalShock,
                          fxShock
                        )
                      }
                      className="min-h-[44px] px-4 border border-ink type-label-sm cursor-pointer"
                    >
                      Retry
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="border-b border-ink/40 pb-2 space-y-1">
                      <p className="type-label-sm text-ink-muted">
                        {displayed.country_name.toUpperCase()} | {displayed.pricetype.toUpperCase()}{" "}
                        PER {displayed.unit} | H={displayed.horizon}M ({displayed.origin_date} -&gt;{" "}
                        {displayed.target_date})
                      </p>
                      <h2 className="type-verdict text-ink">
                        {displayed.market}: {displayed.commodity}
                      </h2>
                      <p className="text-ink-muted">{displayed.model_name}</p>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="border border-ink p-3 space-y-1">
                        <p className="type-label-sm text-ink-muted">OBSERVED BASELINE FORECAST</p>
                        <p className="type-stat text-ink">
                          {fmtMoney(displayed.baseline.pred_price, displayed.currency)}
                        </p>
                        <p className="type-label-sm text-ink-muted">
                          80% band: [{fmtMoney(displayed.baseline.lower_80, displayed.currency)} ..{" "}
                          {fmtMoney(displayed.baseline.upper_80, displayed.currency)}]
                        </p>
                      </div>

                      <div className="border border-ink p-3 space-y-1">
                        <p className="type-label-sm text-ink-muted">SHOCK-ADJUSTED FORECAST</p>
                        <p className="type-stat text-ink">
                          {fmtMoney(displayed.adjusted.pred_price, displayed.currency)} (
                          {displayed.adjusted.delta_vs_baseline_pct >= 0
                            ? `+${displayed.adjusted.delta_vs_baseline_pct.toFixed(1)}%`
                            : `${displayed.adjusted.delta_vs_baseline_pct.toFixed(1)}%`}
                          )
                        </p>
                        <p className="type-label-sm text-ink-muted">
                          80% band: [{fmtMoney(displayed.adjusted.lower_80, displayed.currency)} ..{" "}
                          {fmtMoney(displayed.adjusted.upper_80, displayed.currency)}]
                        </p>
                      </div>
                    </div>

                    <div className="border border-ink p-2.5 flex flex-wrap justify-between gap-2 type-label-sm">
                      <span>
                        Origin ({displayed.origin_date}):{" "}
                        <strong>{fmtMoney(displayed.origin_price, displayed.currency)}</strong>
                      </span>
                      <span>
                        Seasonal Naive:{" "}
                        <strong>
                          {fmtMoney(displayed.seasonal_naive_price, displayed.currency)}
                        </strong>
                      </span>
                      <span>
                        90% band: [{fmtMoney(displayed.adjusted.lower_90, displayed.currency)} ..{" "}
                        {fmtMoney(displayed.adjusted.upper_90, displayed.currency)}]
                      </span>
                    </div>

                    <PriceSparkline
                      history={displayed.history}
                      currency={displayed.currency}
                      revealed={{
                        modelPrice: displayed.adjusted.pred_price,
                        lower80: displayed.adjusted.lower_80,
                        upper80: displayed.adjusted.upper_80,
                        actualPrice: displayed.baseline.pred_price,
                      }}
                    />

                    <p className="type-label-sm text-ink-muted">
                      Observational feature perturbation only: shows how the fitted log-return
                      ensemble responds to altered price momentum and regional spread inputs, not a
                      causal economic intervention.
                    </p>
                  </>
                )}
              </div>
            </div>

            <SimulateQuickGuide project="prices" />
          </div>
        )}
      </div>
    </DossierShell>
  );
}
