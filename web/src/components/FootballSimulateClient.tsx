"use client";

import { useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  postFootballMatch,
  postFootballProjectionRefresh,
  postFootballSeason,
  type ApiMode,
} from "../lib/api";
import type {
  FootballExamplesFile,
  FootballMatchResult,
  FootballSeasonResult,
  FootballSummaryFile,
} from "../lib/types";
import { DossierShell } from "./DossierShell";
import { DotField } from "./DotField";
import { FootballChallenge } from "./FootballChallenge";
import { SimulateQuickGuide } from "./GlossaryBlocks";

interface FootballSimulateClientProps {
  summary: FootballSummaryFile;
  examples: FootballExamplesFile;
}

type SimTab = "match" | "season" | "projection";

export function FootballSimulateClient({ summary, examples }: FootballSimulateClientProps) {
  const searchParams = useSearchParams();
  const [apiMode, setApiMode] = useState<ApiMode>("saved");
  const [inChallenge, setInChallenge] = useState(
    () => searchParams.get("mode") === "challenge"
  );
  const [simTab, setSimTab] = useState<SimTab>("match");

  // Saved example selectors
  const [selectedMatchExId, setSelectedMatchExId] = useState(
    examples.match_examples[0]?.id ?? "top-clash"
  );
  const [selectedSeasonExId, setSelectedSeasonExId] = useState(
    examples.season_examples[0]?.id ?? "baseline"
  );

  // Live Match state
  const defaultClubs = summary.clubs.map((c) => c.team);
  const [homeTeam, setHomeTeam] = useState(defaultClubs[0] ?? "Arsenal");
  const [awayTeam, setAwayTeam] = useState(defaultClubs[1] ?? "Aston Villa");
  const [homeEloDelta, setHomeEloDelta] = useState(0);
  const [awayEloDelta, setAwayEloDelta] = useState(0);
  const [homeFormDelta, setHomeFormDelta] = useState(0);
  const [awayFormDelta, setAwayFormDelta] = useState(0);
  const [liveMatch, setLiveMatch] = useState<FootballMatchResult | null>(null);
  const [matchLoading, setMatchLoading] = useState(false);
  const [matchError, setMatchError] = useState<string | null>(null);

  // Live Season state
  const [seasonClub, setSeasonClub] = useState(defaultClubs[0] ?? "Arsenal");
  const [seasonEloDelta, setSeasonEloDelta] = useState(0);
  const [seasonFormDelta, setSeasonFormDelta] = useState(0);
  const [seasonRuns, setSeasonRuns] = useState(2000);
  const [liveSeason, setLiveSeason] = useState<FootballSeasonResult | null>(null);
  const [seasonLoading, setSeasonLoading] = useState(false);
  const [seasonError, setSeasonError] = useState<string | null>(null);

  // Live 2026-27 Projection refresh state
  const [projectionData, setProjectionData] = useState(examples.projection_2026_27);
  const [projLoading, setProjLoading] = useState(false);
  const [projError, setProjError] = useState<string | null>(null);

  const handleModeResolved = useCallback((mode: ApiMode) => {
    setApiMode(mode);
  }, []);

  const isLive = apiMode === "live";

  const activeSavedMatch =
    examples.match_examples.find((m) => m.id === selectedMatchExId) ?? examples.match_examples[0];
  const activeSavedSeason =
    examples.season_examples.find((s) => s.id === selectedSeasonExId) ??
    examples.season_examples[0];

  const displayedMatch = isLive && liveMatch ? liveMatch : activeSavedMatch;
  const displayedSeason = isLive && liveSeason ? liveSeason : activeSavedSeason;

  async function runLiveMatchFor(
    ht: string,
    at: string,
    hed: number,
    aed: number,
    hfd: number,
    afd: number
  ) {
    if (!isLive || ht === at) return;
    setMatchLoading(true);
    setMatchError(null);
    try {
      const res = await postFootballMatch({
        home_team: ht,
        away_team: at,
        home_elo_delta: hed,
        away_elo_delta: aed,
        home_form_delta: hfd,
        away_form_delta: afd,
      });
      setLiveMatch(res);
    } catch (err: unknown) {
      setMatchError(err instanceof Error ? err.message : "Live match request failed.");
    } finally {
      setMatchLoading(false);
    }
  }

  async function runLiveMatch() {
    await runLiveMatchFor(
      homeTeam,
      awayTeam,
      homeEloDelta,
      awayEloDelta,
      homeFormDelta,
      awayFormDelta
    );
  }

  async function runLiveSeason() {
    if (!isLive) return;
    setSeasonLoading(true);
    setSeasonError(null);
    try {
      const changes =
        seasonEloDelta !== 0 || seasonFormDelta !== 0
          ? { [seasonClub]: { elo_delta: seasonEloDelta, form_delta: seasonFormDelta } }
          : {};
      const res = await postFootballSeason({
        club_changes: changes,
        seed: 42,
        n_runs: seasonRuns,
      });
      setLiveSeason(res);
    } catch (err: unknown) {
      setSeasonError(err instanceof Error ? err.message : "Live season request failed.");
    } finally {
      setSeasonLoading(false);
    }
  }

  async function runRefreshProjection() {
    if (!isLive) return;
    setProjLoading(true);
    setProjError(null);
    try {
      const updated = await postFootballProjectionRefresh(2000);
      setProjectionData(updated);
    } catch (err: unknown) {
      setProjError(err instanceof Error ? err.message : "Could not refresh 2026-27 projection.");
    } finally {
      setProjLoading(false);
    }
  }

  function resetMatchControls() {
    setHomeEloDelta(0);
    setAwayEloDelta(0);
    setHomeFormDelta(0);
    setAwayFormDelta(0);
    setMatchError(null);
    setLiveMatch(null);
  }

  function resetSeasonControls() {
    setSeasonEloDelta(0);
    setSeasonFormDelta(0);
    setSeasonRuns(2000);
    setSeasonError(null);
    setLiveSeason(null);
  }

  function handleExitChallenge(prefill?: { homeTeam: string; awayTeam: string }) {
    setInChallenge(false);
    setSimTab("match");
    if (prefill) {
      setHomeTeam(prefill.homeTeam);
      setAwayTeam(prefill.awayTeam);
      setHomeEloDelta(0);
      setAwayEloDelta(0);
      setHomeFormDelta(0);
      setAwayFormDelta(0);
      if (isLive) {
        void runLiveMatchFor(prefill.homeTeam, prefill.awayTeam, 0, 0, 0, 0);
      }
    }
  }

  return (
    <DossierShell
      project="football"
      activeTab="simulate"
      showModeBanner={!inChallenge}
      onModeResolved={handleModeResolved}
    >
      {inChallenge ? (
        <FootballChallenge summary={summary} onExitToSimulate={handleExitChallenge} />
      ) : (
        <div className="space-y-6">
          {/* Header + big Challenge the model button */}
          <div className="border-b border-ink pb-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <p className="type-label-sm text-ink-muted">
                PROJECT 01 / SIMULATE (VALUES AS OF {summary.cutoff_date}, 2025-26)
              </p>
              <h1 className="type-verdict text-ink">MATCH &amp; SEASON SIMULATOR</h1>
            </div>
            <button
              type="button"
              onClick={() => setInChallenge(true)}
              className="min-h-[48px] px-5 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85 shrink-0"
            >
              Challenge the model
            </button>
          </div>

          {/* Sub-mode switcher */}
          <div className="flex flex-wrap border border-ink w-fit" role="tablist" aria-label="Simulation mode">
            {(
              [
                { id: "match", label: "Match" },
                { id: "season", label: "Season (2025-26)" },
                { id: "projection", label: "2026-27 Projection" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={simTab === t.id}
                onClick={() => setSimTab(t.id)}
                className={`min-h-[44px] px-4 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                  simTab === t.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {/* MATCH MODE */}
          {simTab === "match" && displayedMatch && (
            <div className="grid grid-cols-1 md:grid-cols-[0.95fr_1.05fr] gap-6 items-start">
              {/* Left: inputs or saved example picker */}
              <div className="border border-ink p-4 space-y-4">
                {isLive ? (
                  <>
                    <div className="flex items-center justify-between border-b border-ink pb-2">
                      <p className="type-label-md text-ink">LIVE INPUTS</p>
                      <button
                        type="button"
                        onClick={resetMatchControls}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <label className="space-y-1 block">
                        <span className="type-label-sm text-ink block">Home club</span>
                        <select
                          value={homeTeam}
                          onChange={(e) => setHomeTeam(e.target.value)}
                          className="w-full min-h-[44px] border border-ink bg-paper text-ink px-2"
                        >
                          {defaultClubs.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="space-y-1 block">
                        <span className="type-label-sm text-ink block">Away club</span>
                        <select
                          value={awayTeam}
                          onChange={(e) => setAwayTeam(e.target.value)}
                          className="w-full min-h-[44px] border border-ink bg-paper text-ink px-2"
                        >
                          {defaultClubs.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </label>
                    </div>

                    <div className="space-y-2">
                      <p className="text-ink-muted">
                        Club strength (Elo) tracks long-term power (+100 is roughly a title
                        contender vs upper mid-table).
                      </p>
                      <div className="flex justify-between">
                        <label htmlFor="home-elo" className="type-label-sm">
                          Home club strength shift (Elo)
                        </label>
                        <span className="type-label-md tabular-nums">
                          {homeEloDelta >= 0 ? `+${homeEloDelta}` : homeEloDelta}
                        </span>
                      </div>
                      <input
                        id="home-elo"
                        type="range"
                        min={-250}
                        max={250}
                        step={10}
                        value={homeEloDelta}
                        onChange={(e) => setHomeEloDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />

                      <div className="flex justify-between">
                        <label htmlFor="away-elo" className="type-label-sm">
                          Away Elo change
                        </label>
                        <span className="type-label-md tabular-nums">
                          {awayEloDelta >= 0 ? `+${awayEloDelta}` : awayEloDelta}
                        </span>
                      </div>
                      <input
                        id="away-elo"
                        type="range"
                        min={-250}
                        max={250}
                        step={10}
                        value={awayEloDelta}
                        onChange={(e) => setAwayEloDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />

                      <p className="text-ink-muted pt-1">
                        Form is recent 5-match momentum in points per game (+1.0 equals +5 extra
                        points over the last 5 matches).
                      </p>
                      <div className="flex justify-between">
                        <label htmlFor="home-form" className="type-label-sm">
                          Home form (pts/game)
                        </label>
                        <span className="type-label-md tabular-nums">
                          {homeFormDelta >= 0 ? `+${homeFormDelta.toFixed(1)}` : homeFormDelta.toFixed(1)}
                        </span>
                      </div>
                      <input
                        id="home-form"
                        type="range"
                        min={-1.5}
                        max={1.5}
                        step={0.1}
                        value={homeFormDelta}
                        onChange={(e) => setHomeFormDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />

                      <div className="flex justify-between">
                        <label htmlFor="away-form" className="type-label-sm">
                          Away form (pts/game)
                        </label>
                        <span className="type-label-md tabular-nums">
                          {awayFormDelta >= 0 ? `+${awayFormDelta.toFixed(1)}` : awayFormDelta.toFixed(1)}
                        </span>
                      </div>
                      <input
                        id="away-form"
                        type="range"
                        min={-1.5}
                        max={1.5}
                        step={0.1}
                        value={awayFormDelta}
                        onChange={(e) => setAwayFormDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <button
                      type="button"
                      disabled={matchLoading || homeTeam === awayTeam}
                      onClick={runLiveMatch}
                      className="w-full min-h-[44px] bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85 disabled:opacity-40"
                    >
                      {matchLoading ? "Running model..." : "Run match prediction"}
                    </button>

                    {homeTeam === awayTeam && (
                      <p className="type-label-sm text-ink">Choose two different clubs.</p>
                    )}

                    {matchError && (
                      <div role="alert" className="border border-ink p-2.5 space-y-2">
                        <p className="type-label-sm text-ink">
                          Live request failed: {matchError}. Showing saved example below.
                        </p>
                        <button
                          type="button"
                          onClick={runLiveMatch}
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
                      <p className="type-label-md text-ink">PREPARED MATCH EXAMPLES</p>
                      <button
                        type="button"
                        onClick={() => setSelectedMatchExId(examples.match_examples[0]?.id ?? "top-clash")}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>
                    <p className="text-ink-muted">
                      Saved on {examples.meta.generated_at_utc.slice(0, 10)}. Run the local API to
                      edit any club&apos;s Elo and form live.
                    </p>
                    <div className="space-y-2">
                      {examples.match_examples.map((ex) => (
                        <button
                          key={ex.id}
                          type="button"
                          onClick={() => setSelectedMatchExId(ex.id ?? "")}
                          className={`w-full text-left min-h-[44px] px-3 py-2 border border-ink type-label-sm cursor-pointer ${
                            selectedMatchExId === ex.id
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

              {/* Right: Original vs Adjusted output */}
              <div className="border border-ink p-4 space-y-4">
                <div className="border-b border-ink pb-2 space-y-1">
                  <p className="type-label-sm text-ink-muted">
                    {isLive && liveMatch
                      ? "LIVE MODEL OUTPUT"
                      : `SAVED EXAMPLE (${examples.meta.generated_at_utc.slice(0, 10)})`}
                  </p>
                  <p className="type-verdict text-ink">
                    {displayedMatch.home_team} vs {displayedMatch.away_team}
                  </p>
                </div>

                <DotField
                  caption="Adjusted 100-match split"
                  segments={[
                    { key: "H", label: "Home", prob: displayedMatch.adjusted.probs.home, token: "home" },
                    { key: "D", label: "Draw", prob: displayedMatch.adjusted.probs.draw, token: "draw" },
                    { key: "A", label: "Away", prob: displayedMatch.adjusted.probs.away, token: "away" },
                  ]}
                />

                {/* Original vs Adjusted comparison table */}
                <div className="overflow-x-auto border-t border-ink pt-3">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-ink">
                        <th className="py-1 pr-2 type-label-md">Metric</th>
                        <th className="py-1 px-2 type-label-md text-right">Original</th>
                        <th className="py-1 pl-2 type-label-md text-right">Adjusted</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-b border-ink/30">
                        <td className="py-1 pr-2">Home win</td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {(displayedMatch.original.probs.home * 100).toFixed(1)}%
                        </td>
                        <td className="py-1 pl-2 text-right tabular-nums font-bold">
                          {(displayedMatch.adjusted.probs.home * 100).toFixed(1)}%
                        </td>
                      </tr>
                      <tr className="border-b border-ink/30">
                        <td className="py-1 pr-2">Draw</td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {(displayedMatch.original.probs.draw * 100).toFixed(1)}%
                        </td>
                        <td className="py-1 pl-2 text-right tabular-nums font-bold">
                          {(displayedMatch.adjusted.probs.draw * 100).toFixed(1)}%
                        </td>
                      </tr>
                      <tr className="border-b border-ink/30">
                        <td className="py-1 pr-2">Away win</td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {(displayedMatch.original.probs.away * 100).toFixed(1)}%
                        </td>
                        <td className="py-1 pl-2 text-right tabular-nums font-bold">
                          {(displayedMatch.adjusted.probs.away * 100).toFixed(1)}%
                        </td>
                      </tr>
                      <tr className="border-b border-ink/30">
                        <td className="py-1 pr-2">Home / Away Elo</td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {displayedMatch.original.home_elo} / {displayedMatch.original.away_elo}
                        </td>
                        <td className="py-1 pl-2 text-right tabular-nums">
                          {displayedMatch.adjusted.home_elo} / {displayedMatch.adjusted.away_elo}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {/* Likely scorelines */}
                <div className="border-t border-ink pt-3 space-y-2">
                  <div>
                    <p className="type-label-md text-ink">Likely scorelines (Dixon-Coles grid)</p>
                    <p className="text-ink-muted">
                      Most probable exact scores calibrated to match the H/D/A odds above.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {displayedMatch.adjusted.scorelines.map((sc) => (
                      <div key={sc.score} className="border border-ink px-2.5 py-1.5">
                        <span className="type-label-md text-ink">{sc.score}</span>{" "}
                        <span className="type-label-sm text-ink-muted tabular-nums">
                          {(sc.prob * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* SEASON MODE */}
          {simTab === "season" && displayedSeason && (
            <div className="grid grid-cols-1 md:grid-cols-[0.85fr_1.15fr] gap-6 items-start">
              <div className="border border-ink p-4 space-y-4">
                {isLive ? (
                  <>
                    <div className="flex items-center justify-between border-b border-ink pb-2">
                      <p className="type-label-md text-ink">SEASON MONTE CARLO</p>
                      <button
                        type="button"
                        onClick={resetSeasonControls}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>

                    <label className="space-y-1 block">
                      <span className="type-label-sm block">Club to adjust</span>
                      <span className="text-ink-muted block">
                        Applies your strength and form shift to all 38 fixtures for this club.
                      </span>
                      <select
                        value={seasonClub}
                        onChange={(e) => setSeasonClub(e.target.value)}
                        className="w-full min-h-[44px] border border-ink bg-paper text-ink px-2"
                      >
                        {defaultClubs.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </label>

                    <div className="space-y-2">
                      <div className="flex justify-between">
                        <label htmlFor="season-elo" className="type-label-sm">
                          Elo change
                        </label>
                        <span className="type-label-md tabular-nums">
                          {seasonEloDelta >= 0 ? `+${seasonEloDelta}` : seasonEloDelta}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Long-term club strength (+100 is roughly title contender vs upper mid-table).
                      </p>
                      <input
                        id="season-elo"
                        type="range"
                        min={-250}
                        max={250}
                        step={10}
                        value={seasonEloDelta}
                        onChange={(e) => setSeasonEloDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />

                      <div className="flex justify-between">
                        <label htmlFor="season-form" className="type-label-sm">
                          Form change (pts/game)
                        </label>
                        <span className="type-label-md tabular-nums">
                          {seasonFormDelta >= 0
                            ? `+${seasonFormDelta.toFixed(1)}`
                            : seasonFormDelta.toFixed(1)}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Recent 5-match momentum in points per game (+1.0 is +5 pts over 5 matches).
                      </p>
                      <input
                        id="season-form"
                        type="range"
                        min={-1.5}
                        max={1.5}
                        step={0.1}
                        value={seasonFormDelta}
                        onChange={(e) => setSeasonFormDelta(Number(e.target.value))}
                        className="dossier-slider"
                      />

                      <label className="space-y-1 block">
                        <span className="type-label-sm block">Simulation runs</span>
                        <span className="text-ink-muted block">
                          How many full 380-match seasons to replay; more runs give steadier odds.
                        </span>
                        <select
                          value={seasonRuns}
                          onChange={(e) => setSeasonRuns(Number(e.target.value))}
                          className="w-full min-h-[44px] border border-ink bg-paper text-ink px-2"
                        >
                          <option value={1000}>1,000 runs</option>
                          <option value={2000}>2,000 runs</option>
                          <option value={5000}>5,000 runs</option>
                          <option value={10000}>10,000 runs</option>
                        </select>
                      </label>
                    </div>

                    <button
                      type="button"
                      disabled={seasonLoading}
                      onClick={runLiveSeason}
                      className="w-full min-h-[44px] bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85 disabled:opacity-40"
                    >
                      {seasonLoading ? "Simulating season..." : "Run season simulation"}
                    </button>

                    {seasonError && (
                      <div role="alert" className="border border-ink p-2.5 space-y-2">
                        <p className="type-label-sm">
                          Live request failed: {seasonError}. Showing saved example.
                        </p>
                        <button
                          type="button"
                          onClick={runLiveSeason}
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
                      <p className="type-label-md text-ink">PREPARED SEASON RUNS</p>
                      <button
                        type="button"
                        onClick={() => setSelectedSeasonExId(examples.season_examples[0]?.id ?? "baseline")}
                        className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                      >
                        Reset
                      </button>
                    </div>
                    <p className="text-ink-muted">
                      Saved on {examples.meta.generated_at_utc.slice(0, 10)} (seed 42, 2,000 runs).
                      Run the local API to shock any club live.
                    </p>
                    <div className="space-y-2">
                      {examples.season_examples.map((ex) => (
                        <button
                          key={ex.id}
                          type="button"
                          onClick={() => setSelectedSeasonExId(ex.id ?? "")}
                          className={`w-full text-left min-h-[44px] px-3 py-2 border border-ink type-label-sm cursor-pointer ${
                            selectedSeasonExId === ex.id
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

              <div className="border border-ink p-4 space-y-3">
                <p className="type-label-sm text-ink-muted">
                  2025-26 TABLE ({displayedSeason.n_runs.toLocaleString()} RUNS, SEED{" "}
                  {displayedSeason.seed})
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-ink">
                        <th className="py-1 pr-2 type-label-md">#</th>
                        <th className="py-1 px-2 type-label-md">Club</th>
                        <th className="py-1 px-2 type-label-md text-right">Exp pts</th>
                        <th className="py-1 px-2 type-label-md text-right">Title%</th>
                        <th className="py-1 px-2 type-label-md text-right">Top 4%</th>
                        <th className="py-1 pl-2 type-label-md text-right">Rel%</th>
                      </tr>
                    </thead>
                    <tbody>
                      {displayedSeason.table.map((row) => (
                        <tr key={row.team} className="border-b border-ink/30">
                          <td className="py-1 pr-2 tabular-nums">{row.rank}</td>
                          <td className="py-1 px-2">{row.team}</td>
                          <td className="py-1 px-2 text-right tabular-nums">
                            {row.exp_points.toFixed(1)}
                          </td>
                          <td className="py-1 px-2 text-right tabular-nums">
                            {row.title_pct.toFixed(1)}
                          </td>
                          <td className="py-1 px-2 text-right tabular-nums">
                            {row.top4_pct.toFixed(1)}
                          </td>
                          <td className="py-1 pl-2 text-right tabular-nums">
                            {row.relegation_pct.toFixed(1)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 2026-27 PROJECTION SNAPSHOT */}
          {simTab === "projection" && (
            <div className="border border-ink p-4 space-y-3">
              <div className="border-b border-ink pb-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="space-y-1">
                  <p className="type-label-lg text-ink">
                    Projection as of {projectionData.as_of_date}
                  </p>
                  <p className="text-ink-muted">
                    2026-27 season ({projectionData.matches_played} matches played,{" "}
                    {projectionData.matches_remaining} remaining) using{" "}
                    {projectionData.model_name}. Locks played results and simulates remaining
                    fixtures.
                  </p>
                </div>
                {isLive && (
                  <button
                    type="button"
                    disabled={projLoading}
                    onClick={runRefreshProjection}
                    className="min-h-[44px] px-4 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85 disabled:opacity-40 shrink-0"
                  >
                    {projLoading ? "Updating..." : "Refresh from latest results"}
                  </button>
                )}
              </div>

              {projError && (
                <div role="alert" className="border border-ink p-2.5 space-y-2">
                  <p className="type-label-sm">Refresh failed: {projError}</p>
                  <button
                    type="button"
                    onClick={runRefreshProjection}
                    className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer"
                  >
                    Retry
                  </button>
                </div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-ink">
                      <th className="py-1 pr-2 type-label-md">#</th>
                      <th className="py-1 px-2 type-label-md">Club</th>
                      <th className="py-1 px-2 type-label-md text-right">Pl</th>
                      <th className="py-1 px-2 type-label-md text-right">Pts</th>
                      <th className="py-1 px-2 type-label-md text-right">Exp pts</th>
                      <th className="py-1 px-2 type-label-md text-right">Title%</th>
                      <th className="py-1 px-2 type-label-md text-right">Top 4%</th>
                      <th className="py-1 pl-2 type-label-md text-right">Rel%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {projectionData.table.map((row) => (
                      <tr key={row.team} className="border-b border-ink/30">
                        <td className="py-1 pr-2 tabular-nums">{row.rank}</td>
                        <td className="py-1 px-2">{row.team}</td>
                        <td className="py-1 px-2 text-right tabular-nums">{row.played}</td>
                        <td className="py-1 px-2 text-right tabular-nums">{row.current_points}</td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {row.exp_points.toFixed(1)}
                        </td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {row.title_pct.toFixed(1)}
                        </td>
                        <td className="py-1 px-2 text-right tabular-nums">
                          {row.top4_pct.toFixed(1)}
                        </td>
                        <td className="py-1 pl-2 text-right tabular-nums">
                          {row.relegation_pct.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <SimulateQuickGuide project="football" />
        </div>
      )}
    </DossierShell>
  );
}
