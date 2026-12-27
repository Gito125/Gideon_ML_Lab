export interface ExportMeta {
  project: string;
  model_name: string;
  phase: number;
  dataset_label: string;
  git_commit: string;
  generated_at_utc: string;
  source_files: string[];
  seed?: number;
}

export interface FootballProbs {
  home: number;
  draw: number;
  away: number;
}

export interface FootballCase {
  id: string;
  season: string;
  date: string;
  matchday: number;
  home_team: string;
  away_team: string;
  pre_match: {
    home_elo: number;
    away_elo: number;
    home_elo_change_5: number;
    away_elo_change_5: number;
    home_pts_last5: number | null;
    away_pts_last5: number | null;
    home_gf_last5: number | null;
    home_ga_last5: number | null;
    away_gf_last5: number | null;
    away_ga_last5: number | null;
  };
  model_probs: FootballProbs;
  actual: "H" | "D" | "A";
}

export interface FootballCasesFile {
  meta: ExportMeta;
  verified_metrics: {
    n_matches: number;
    log_loss: number;
    brier: number;
    ece: number;
    accuracy: number;
  };
  cases: FootballCase[];
}

export interface FootballSummaryFile {
  meta: ExportMeta;
  headline: {
    champion_name: string;
    test_season: string;
    n_test_matches: number;
    n_total_matches: number;
    n_features: number;
    test_log_loss: number;
    test_brier: number;
    test_ece: number;
    test_accuracy: number;
    val_log_loss: number;
    temperature: number;
    runner_up: {
      name: string;
      test_log_loss: number;
      test_brier: number;
    };
    bookmaker: {
      test_log_loss: number;
      test_brier: number;
      test_ece: number;
    };
    prior_floor: {
      test_log_loss: number;
      test_brier: number;
      test_ece: number;
    };
    equal_thirds_brier: number;
    monte_carlo: {
      n_sims: number;
      points_mae: number;
      rank_spearman: number;
    };
  };
  clubs: Array<{
    team: string;
    elo: number;
    form_pts5: number;
  }>;
  cutoff_date: string;
  pipeline_steps: Array<{
    id: string;
    label: string;
    detail: string;
  }>;
}

export interface ScorelineProb {
  score: string;
  prob: number;
}

export interface FootballMatchSnapshot {
  probs: FootballProbs;
  home_elo: number;
  away_elo: number;
  home_form_pts5: number;
  away_form_pts5: number;
  scorelines: ScorelineProb[];
}

export interface FootballMatchResult {
  id?: string;
  label?: string;
  home_team: string;
  away_team: string;
  model_name: string;
  season: string;
  cutoff_date: string;
  original: FootballMatchSnapshot;
  adjusted: FootballMatchSnapshot;
  deltas: {
    home_elo_delta: number;
    away_elo_delta: number;
    home_form_delta: number;
    away_form_delta: number;
  };
}

export interface SeasonTableRow {
  rank: number;
  team: string;
  exp_points: number;
  pts_p05: number;
  pts_p95: number;
  exp_gd?: number;
  played?: number;
  current_points?: number;
  title_pct: number;
  top4_pct: number;
  relegation_pct: number;
}

export interface FootballSeasonResult {
  id?: string;
  label?: string;
  model_name: string;
  season: string;
  cutoff_date: string;
  seed: number;
  n_runs: number;
  club_changes: Record<string, { elo_delta: number; form_delta: number }>;
  table: SeasonTableRow[];
}

export interface FootballExamplesFile {
  meta: ExportMeta;
  selection_rule: string;
  match_examples: FootballMatchResult[];
  season_examples: FootballSeasonResult[];
  projection_2026_27: {
    as_of_utc: string;
    as_of_date: string;
    matches_played: number;
    matches_remaining: number;
    model_name: string;
    table: SeasonTableRow[];
  };
}

export interface ModelComparisonChart {
  meta: ExportMeta;
  test_showdown: Array<{
    name: string;
    group: string;
    log_loss: number;
    brier: number;
    ece: number;
  }>;
  val_leaderboard: Array<{
    name: string;
    log_loss: number;
    brier: number;
    ece: number;
  }>;
  omitted_note: string;
}

export interface ReliabilityChart {
  meta: ExportMeta;
  macro_ece: number;
  bins: Array<{
    bin: string;
    mean_pred: number;
    empirical_freq: number;
    count: number;
  }>;
}

export interface LeagueTableChart {
  meta: ExportMeta;
  rows: Array<{
    team: string;
    sim_rank: number;
    actual_rank: number;
    exp_points: number;
    actual_points: number;
    pts_p05: number;
    pts_p95: number;
    points_error: number;
  }>;
}

export interface FeatureImportanceChart {
  meta: ExportMeta;
  model_note: string;
  rows: Array<{
    feature: string;
    label: string;
    importance: number;
    std: number;
  }>;
}

export interface CrossPhaseChart {
  meta: ExportMeta;
  rows: Array<{
    history: string;
    train_matches: number;
    champion: string;
    test_log_loss: number;
    test_brier: number;
    test_ece: number;
    sim_points_mae: number;
  }>;
}
