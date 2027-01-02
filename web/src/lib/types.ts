export interface ResearchBrief {
  problem: string;
  research_question: string;
  test_finding: string;
  limitations: string[];
}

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
  research: ResearchBrief;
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

/* ---------- HealthML (Stage 2) ---------- */

export type HealthDatasetKey = "clinic" | "survey";

export interface HealthCase {
  id: string;
  label: string;
  fields: Record<string, number>;
  model_prob: number;
  actual: 0 | 1;
}

export interface HealthCasesFile {
  meta: ExportMeta;
  verified_full_test: {
    n_test: number;
    prevalence: number;
    roc_auc: number;
    brier: number;
    pr_auc: number;
    ece: number;
    cutoff: number;
    sensitivity: number;
    specificity: number;
  };
  sample_size: number;
  cases: HealthCase[];
}

export interface HealthDatasetSummary {
  dataset: HealthDatasetKey;
  label: string;
  champion_name: string;
  n_test: number;
  prevalence: number;
  test_roc_auc: number;
  test_brier: number;
  test_pr_auc: number;
  test_ece: number;
  cutoff: number;
  sensitivity: number;
  specificity: number;
  xgboost_tie: {
    roc_auc: number;
    brier: number;
  };
  baselines: {
    prevalence_prior_brier: number;
    clinical_rule_roc_auc: number;
  };
}

export interface HealthSummaryFile {
  meta: ExportMeta;
  datasets: {
    clinic: HealthDatasetSummary;
    survey: HealthDatasetSummary;
  };
  ranges: {
    clinic: Record<string, [number, number]>;
    survey: Record<string, [number, number]>;
  };
  research: ResearchBrief;
  pipeline_steps: Array<{
    id: string;
    label: string;
    detail: string;
  }>;
}

export interface HealthPredictResult {
  dataset: HealthDatasetKey;
  model_name: string;
  probability: number;
  cutoff: number;
  flagged: boolean;
  risk_tier: string;
  fields: Record<string, number>;
}

export interface HealthExampleItem {
  id: string;
  label: string;
  result: HealthPredictResult;
}

export interface HealthExamplesFile {
  meta: ExportMeta;
  selection_rule: string;
  clinic: HealthExampleItem[];
  survey: HealthExampleItem[];
}

export interface HealthModelComparisonChart {
  meta: ExportMeta;
  clinic: Array<{
    name: string;
    family: string;
    roc_auc: number;
    brier: number;
    ece: number;
  }>;
  survey: Array<{
    name: string;
    family: string;
    roc_auc: number;
    brier: number;
    ece: number;
  }>;
}

export interface HealthReliabilityChart {
  meta: ExportMeta;
  clinic: {
    ece: number;
    bins: Array<{ bin: string; mean_pred: number; empirical_freq: number; count: number }>;
  };
  survey: {
    ece: number;
    bins: Array<{ bin: string; mean_pred: number; empirical_freq: number; count: number }>;
  };
}

export interface HealthThresholdChart {
  meta: ExportMeta;
  clinic: {
    chosen_cutoff: number;
    points: Array<{
      cutoff: number;
      sensitivity: number;
      specificity: number;
      is_chosen: boolean;
    }>;
  };
  survey: {
    chosen_cutoff: number;
    points: Array<{
      cutoff: number;
      sensitivity: number;
      specificity: number;
      is_chosen: boolean;
    }>;
  };
}

export interface HealthSubgroupFairnessChart {
  meta: ExportMeta;
  clinic: Array<{
    axis: string;
    subgroup: string;
    n: number;
    prevalence: number;
    roc_auc: number;
    sensitivity: number;
    specificity: number;
    sensitivity_gap: number;
    flag: string;
  }>;
  survey: Array<{
    axis: string;
    subgroup: string;
    n: number;
    prevalence: number;
    roc_auc: number;
    sensitivity: number;
    specificity: number;
    sensitivity_gap: number;
    flag: string;
  }>;
}

/* ---------- ShopML (Stage 3) ---------- */

export type ShopDatasetKey = "retail" | "beauty" | "appliances";

export interface ShopCatalogItem {
  item_idx: number;
  title: string;
  category: string;
  price: number | null;
}

export interface ShopRecommendationItem extends ShopCatalogItem {
  rank: number;
  score: number;
}

export interface ShopRecommendResult {
  dataset: ShopDatasetKey;
  model_name: string;
  cart_indices: number[];
  recommendations: ShopRecommendationItem[];
}

export interface ShopCalibrationRecord {
  scoring_mode: "brier" | "top1";
  temperature: number;
  val_n_cases: number;
  val_log_loss: number;
  val_ece: number;
  val_top1_acc: number;
  test_4item_top1_acc: number;
  test_4item_brier: number;
  uniform_log_loss: number;
  uniform_brier: number;
  note: string;
}

export interface ShopCaseOption {
  letter: "A" | "B" | "C" | "D";
  item_idx: number;
  title: string;
  category: string;
  price: number | null;
  model_prob: number;
  raw_score: number;
}

export interface ShopCase {
  id: string;
  shopper_label: string;
  history: Array<{ title: string; category: string; price: number | null }>;
  options: ShopCaseOption[];
  actual_index: number;
}

export interface ShopCasesFile {
  meta: ExportMeta;
  verified_full_test: {
    n_eval_users: number;
    n_catalog_items: number;
    ndcg_at_10: number;
    recall_at_10: number;
    hit_rate_at_10: number;
  };
  calibration: ShopCalibrationRecord;
  sample_size: number;
  cases: ShopCase[];
}

export interface ShopDatasetSummary {
  dataset: ShopDatasetKey;
  label: string;
  champion_name: string;
  n_catalog_items: number;
  n_eval_users: number;
  test_ndcg_at_10: number;
  test_coverage_at_10: number;
  test_repeat_ndcg_at_10: number;
  best_pure_name: string;
  best_pure_ndcg_at_10: number;
  popularity_ndcg_at_10: number;
  calibration: ShopCalibrationRecord;
}

export interface ShopSummaryFile {
  meta: ExportMeta;
  datasets: Record<ShopDatasetKey, ShopDatasetSummary>;
  research: ResearchBrief;
  pipeline_steps: Array<{ id: string; label: string; detail: string }>;
}

export interface ShopPreparedCart {
  id: string;
  label: string;
  cart_items: ShopCatalogItem[];
  result: ShopRecommendResult;
}

export interface ShopExamplesFile {
  meta: ExportMeta;
  selection_rule: string;
  retail: { catalog: ShopCatalogItem[]; carts: ShopPreparedCart[] };
  beauty: { catalog: ShopCatalogItem[]; carts: ShopPreparedCart[] };
  appliances: { catalog: ShopCatalogItem[]; carts: ShopPreparedCart[] };
}

export interface ShopNdcgChart {
  meta: ExportMeta;
  retail: Array<{ name: string; family: string; ndcg_at_10: number; recall_at_10: number }>;
  beauty: Array<{ name: string; family: string; ndcg_at_10: number; recall_at_10: number }>;
  appliances: Array<{ name: string; family: string; ndcg_at_10: number; recall_at_10: number }>;
}

export interface ShopCoverageChart {
  meta: ExportMeta;
  retail: Array<{ name: string; family: string; ndcg_at_10: number; coverage_at_10: number; exposure_gini: number }>;
  beauty: Array<{ name: string; family: string; ndcg_at_10: number; coverage_at_10: number; exposure_gini: number }>;
  appliances: Array<{ name: string; family: string; ndcg_at_10: number; coverage_at_10: number; exposure_gini: number }>;
}

export interface ShopColdStartChart {
  meta: ExportMeta;
  retail: Array<{ group: string; n_users: number; ndcg_at_10: number; hit_rate_at_10: number }>;
  beauty: Array<{ group: string; n_users: number; ndcg_at_10: number; hit_rate_at_10: number }>;
  appliances: Array<{ group: string; n_users: number; ndcg_at_10: number; hit_rate_at_10: number }>;
}

export interface ShopPopularityBiasChart {
  meta: ExportMeta;
  retail: Array<{ model_name: string; coverage_at_10: number; exposure_gini: number; long_tail_share: number }>;
  beauty: Array<{ model_name: string; coverage_at_10: number; exposure_gini: number; long_tail_share: number }>;
  appliances: Array<{ model_name: string; coverage_at_10: number; exposure_gini: number; long_tail_share: number }>;
}

/* ---------- Additional Documentation Charts ---------- */

export interface FootballMatchweekRaceChart {
  meta: ExportMeta;
  points: Array<{
    matchday: number;
    n_matches: number;
    champion_ll: number;
    bookmaker_ll: number;
    prior_ll: number;
  }>;
}

export interface FootballOutcomeMixChart {
  meta: ExportMeta;
  rows: Array<{
    outcome: string;
    actual_pct: number;
    avg_prob_pct: number;
    argmax_pct: number;
  }>;
}

export interface HealthLearningCurveChart {
  meta: ExportMeta;
  clinic: Array<{
    model: string;
    train_fraction: number;
    n_train: number;
    roc_auc: number;
    pr_auc: number;
    brier: number;
  }>;
  survey: Array<{
    model: string;
    train_fraction: number;
    n_train: number;
    roc_auc: number;
    pr_auc: number;
    brier: number;
  }>;
}

export interface HealthWhatIfChart {
  meta: ExportMeta;
  clinic: Array<{
    key: string;
    label: string;
    risk_pct: number;
    abs_change_pp: number;
    cutoff_pct: number;
  }>;
  survey: Array<{
    key: string;
    label: string;
    risk_pct: number;
    abs_change_pp: number;
    cutoff_pct: number;
  }>;
}

export interface ShopLearningCurveChart {
  meta: ExportMeta;
  retail: Array<{ model: string; fraction: number; events: number; ndcg_at_10: number; coverage_at_10: number }>;
  beauty: Array<{ model: string; fraction: number; events: number; ndcg_at_10: number; coverage_at_10: number }>;
  appliances: Array<{ model: string; fraction: number; events: number; ndcg_at_10: number; coverage_at_10: number }>;
}

export interface ShopDiscoveryVsRepeatChart {
  meta: ExportMeta;
  retail: Array<{ model: string; discovery_ndcg: number; repeat_ndcg: number }>;
  beauty: Array<{ model: string; discovery_ndcg: number; repeat_ndcg: number }>;
  appliances: Array<{ model: string; discovery_ndcg: number; repeat_ndcg: number }>;
}

/* ---------- AgriPrices (Project 04) ---------- */

export type PricesDatasetKey = "uganda" | "east_africa";

export interface PriceHistoryPoint {
  date: string;
  price: number;
}

export interface PricesHorizonSummary {
  horizon: number;
  champion_name: string;
  val_mase: number;
  test_mase: number;
  test_smape: number;
  directional_acc_pct: number;
  snaive_mase: number;
  gain_vs_snaive_pct: number;
}

export interface PricesDatasetSummary {
  dataset: PricesDatasetKey;
  label: string;
  champion_name: string;
  n_countries: number;
  n_markets: number;
  n_commodities: number;
  n_series: number;
  n_train: number;
  n_val: number;
  n_test: number;
  test_mase: number;
  test_smape: number;
  directional_acc_pct: number;
  coverage_80_pct: number;
  coverage_90_pct: number;
  snaive_mase: number;
  snaive_smape: number;
  gain_vs_snaive_pct: number;
  best_stat: { name: string; mase: number };
  best_linear: { name: string; mase: number };
  best_single_ml: { name: string; mase: number };
  horizons: PricesHorizonSummary[];
}

export interface PricesSeriesCatalogItem {
  series_id: string;
  country_iso: string;
  country_name: string;
  market: string;
  commodity: string;
  pricetype: string;
  unit: string;
  currency: string;
  latest_date: string;
  latest_price: number;
  n_months: number;
}

export interface PricesSummaryFile {
  meta: ExportMeta;
  datasets: Record<PricesDatasetKey, PricesDatasetSummary>;
  series_catalog: Record<PricesDatasetKey, PricesSeriesCatalogItem[]>;
  uganda_overlap: Array<{
    model: string;
    mase: number;
    smape: number;
    directional_acc_pct: number;
    coverage_80_pct: number | null;
  }>;
  research: ResearchBrief;
  pipeline_steps: Array<{ id: string; label: string; detail: string }>;
}

export interface PricesCase {
  id: string;
  series_id: string;
  country_iso: string;
  country_name: string;
  market: string;
  commodity: string;
  pricetype: string;
  unit: string;
  currency: string;
  origin_date: string;
  target_date: string;
  horizon: number;
  origin_price: number;
  seasonal_naive_price: number;
  series_seasonal_scale: number;
  model_pred_price: number;
  lower_80: number;
  upper_80: number;
  actual_price: number;
  is_shock: boolean;
  history: PriceHistoryPoint[];
}

export interface PricesCasesFile {
  meta: ExportMeta;
  verified_full_test: {
    n_test: number;
    mase: number;
    smape: number;
    directional_acc_pct: number;
    coverage_80_pct: number;
    coverage_90_pct: number;
    snaive_mase: number;
  };
  sample_size: number;
  cases: PricesCase[];
}

export interface PricesForecastBand {
  pred_log_return: number;
  pred_price: number;
  lower_80: number;
  upper_80: number;
  lower_90: number;
  upper_90: number;
}

export interface PricesForecastResult {
  dataset: PricesDatasetKey;
  series_id: string;
  country_iso: string;
  country_name: string;
  market: string;
  commodity: string;
  pricetype: string;
  unit: string;
  currency: string;
  horizon: number;
  model_name: string;
  origin_date: string;
  target_date: string;
  origin_price: number;
  seasonal_naive_price: number;
  series_seasonal_scale: number;
  shocks: {
    local_shock_pct: number;
    regional_shock_pct: number;
    fx_shock_pct: number;
  };
  baseline: PricesForecastBand;
  adjusted: PricesForecastBand & { delta_vs_baseline_pct: number };
  history: PriceHistoryPoint[];
}

export interface PricesExampleItem {
  id: string;
  label: string;
  result: PricesForecastResult;
}

export interface PricesExamplesFile {
  meta: ExportMeta;
  selection_rule: string;
  uganda: PricesExampleItem[];
  east_africa: PricesExampleItem[];
}

export interface PricesModelComparisonChart {
  meta: ExportMeta;
  uganda: Array<{
    name: string;
    family: string;
    val_mase: number;
    test_mase: number;
    smape: number;
    has_test: boolean;
  }>;
  east_africa: Array<{
    name: string;
    family: string;
    val_mase: number;
    test_mase: number;
    smape: number;
    has_test: boolean;
  }>;
}

export interface PricesHorizonDecayChart {
  meta: ExportMeta;
  uganda: PricesHorizonSummary[];
  east_africa: PricesHorizonSummary[];
}

export interface PricesShockRegimesChart {
  meta: ExportMeta;
  uganda: Array<{
    group: string;
    slice: string;
    n_obs: number;
    mase: number;
    snaive_mase: number;
    gain_pct: number;
    smape: number;
    coverage_80_pct: number;
  }>;
  east_africa: Array<{
    group: string;
    slice: string;
    n_obs: number;
    mase: number;
    snaive_mase: number;
    gain_pct: number;
    smape: number;
    coverage_80_pct: number;
  }>;
}

export interface PricesCrossPhaseChart {
  meta: ExportMeta;
  rows: PricesSummaryFile["uganda_overlap"];
}

export interface PricesLearningCurveChart {
  meta: ExportMeta;
  uganda: Array<{
    train_fraction: number;
    n_train_rows: number;
    val_mase: number;
    test_mase: number;
    test_smape: number;
  }>;
  east_africa: Array<{
    train_fraction: number;
    n_train_rows: number;
    val_mase: number;
    test_mase: number;
    test_smape: number;
  }>;
}

export interface PricesWhatIfShocksChart {
  meta: ExportMeta;
  uganda: Array<{
    scenario: string;
    market: string;
    commodity: string;
    currency: string;
    origin_price: number;
    pred_price: number;
    delta_vs_baseline_pct: number;
    lower_80: number;
    upper_80: number;
  }>;
  east_africa: Array<{
    scenario: string;
    market: string;
    commodity: string;
    currency: string;
    origin_price: number;
    pred_price: number;
    delta_vs_baseline_pct: number;
    lower_80: number;
    upper_80: number;
  }>;
}

/* ---------- CropDisease (Project 05) ---------- */

export type CropDatasetKey = "leaf" | "root";

export interface CropClassSpec {
  index: number;
  code: string;
  label: string;
}

export interface CropOnnxSummary {
  backbone_name: string;
  fp32_size_mb: number;
  fp32_ms: number;
  pytorch_ms: number;
  speedup: number;
  fp32_macro_f1: number;
  int8_size_mb: number;
  int8_ms: number;
  int8_macro_f1: number;
}

export interface CropDatasetSummary {
  dataset: CropDatasetKey;
  label: string;
  classes: CropClassSpec[];
  n_train: number;
  n_val: number;
  n_test: number;
  headline_model_name: string;
  test_macro_f1: number;
  test_balanced_accuracy: number;
  test_accuracy: number;
  test_brier: number;
  test_ece: number;
  ensemble_name: string;
  ensemble_val_macro_f1: number;
  ensemble_test_macro_f1: number;
  best_backbone_name: string;
  best_backbone_test_macro_f1: number;
  best_probe_name: string;
  best_probe_test_macro_f1: number;
  best_classical_name: string;
  best_classical_test_macro_f1: number;
  prior_floor_macro_f1: number;
  prior_floor_accuracy: number;
  onnx: CropOnnxSummary;
}

export interface CropTransferRow {
  init_mode: string;
  label: string;
  ep2_val_f1: number;
  best_val_f1: number;
  test_macro_f1: number;
  test_bal_acc: number;
  test_accuracy: number;
  test_ece: number;
}

export interface CropSummaryFile {
  meta: ExportMeta;
  datasets: Record<CropDatasetKey, CropDatasetSummary>;
  gradcam_mask_audit: {
    n_necrotic_roots: number;
    pointing_game_hit_rate_pct: number;
    median_cam_ratio: number;
  };
  cross_organ_transfer: CropTransferRow[];
  attribution: string;
  research: ResearchBrief;
  pipeline_steps: Array<{ id: string; label: string; detail: string }>;
}

export interface CropCase {
  id: string;
  sample_id: string;
  dataset: CropDatasetKey;
  image_url: string;
  gradcam_url: string;
  orig_resolution: string;
  brightness: number;
  sharpness: number;
  necrosis_pct: number | null;
  model_probs: number[];
  model_pred_index: number;
  actual_index: number;
  actual_code: string;
  actual_label: string;
}

export interface CropCasesFile {
  meta: ExportMeta;
  verified_full_test: {
    n_test: number;
    macro_f1: number;
    balanced_accuracy: number;
    accuracy: number;
    brier: number;
    ece: number;
  };
  classes: CropClassSpec[];
  sample_size: number;
  cases: CropCase[];
}

export interface CropDiagnosePrediction {
  pred_index: number;
  pred_code: string;
  pred_label: string;
  confidence: number;
  needs_human_review: boolean;
  latency_ms: number;
  probs: number[];
}

export interface CropDiagnoseResult {
  dataset: CropDatasetKey;
  sample_id: string;
  model_name: string;
  use_tta: boolean;
  stress: {
    brightness_factor: number;
    blur_radius: number;
    jpeg_quality: number;
  };
  baseline: CropDiagnosePrediction;
  stressed: CropDiagnosePrediction;
}

export interface CropExampleItem {
  id: string;
  label: string;
  sample: CropCase;
  result: CropDiagnoseResult;
}

export interface CropExamplesFile {
  meta: ExportMeta;
  selection_rule: string;
  leaf: CropExampleItem[];
  root: CropExampleItem[];
}

export interface CropModelComparisonChart {
  meta: ExportMeta;
  leaf: Array<{
    name: string;
    family: string;
    val_macro_f1: number;
    test_macro_f1: number;
    test_accuracy: number;
    test_ece: number;
  }>;
  root: Array<{
    name: string;
    family: string;
    val_macro_f1: number;
    test_macro_f1: number;
    test_accuracy: number;
    test_ece: number;
  }>;
}

export interface CropPerClassF1Chart {
  meta: ExportMeta;
  leaf: Array<{
    class_label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  root: Array<{
    class_label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
}

export interface CropFieldStressChart {
  meta: ExportMeta;
  leaf: Array<{
    scenario: string;
    n_images: number;
    macro_f1: number;
    delta_macro_f1: number;
    accuracy: number;
    ece: number;
  }>;
  root: Array<{
    scenario: string;
    n_images: number;
    macro_f1: number;
    delta_macro_f1: number;
    accuracy: number;
    ece: number;
  }>;
}

export interface CropRobustnessSlicesChart {
  meta: ExportMeta;
  leaf: Array<{
    group: string;
    slice: string;
    n_images: number;
    macro_f1: number;
    accuracy: number;
    ece: number;
  }>;
  root: Array<{
    group: string;
    slice: string;
    n_images: number;
    macro_f1: number;
    accuracy: number;
    ece: number;
  }>;
}

export interface CropOnnxBenchmarkChart {
  meta: ExportMeta;
  leaf: CropOnnxSummary;
  root: CropOnnxSummary;
}

export interface CropCrossOrganTransferChart {
  meta: ExportMeta;
  gradcam_mask_audit: CropSummaryFile["gradcam_mask_audit"];
  rows: CropTransferRow[];
}



