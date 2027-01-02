/**
 * Single API client module for Gideon ML Lab.
 * Reports one of three states: "live" | "saved" | "unreachable".
 * Every live request times out after ~4 seconds.
 */

import type {
  CropDatasetKey,
  CropDiagnoseResult,
  FootballExamplesFile,
  FootballMatchResult,
  FootballSeasonResult,
  HealthDatasetKey,
  HealthPredictResult,
  PricesDatasetKey,
  PricesForecastResult,
  ShopDatasetKey,
  ShopRecommendResult,
} from "./types";

export type ApiMode = "live" | "saved" | "unreachable";

const API_TIMEOUT_MS = 4000;

export function getApiBaseUrl(): string {
  const networkPort = process.env.NEXT_PUBLIC_API_PORT?.trim();
  if (networkPort && typeof window !== "undefined" && window.location.hostname) {
    return `http://${window.location.hostname}:${networkPort}`;
  }

  const raw = process.env.NEXT_PUBLIC_API_URL ?? "";
  return raw.trim().replace(/\/+$/, "");
}

async function fetchWithTimeout(
  url: string,
  init?: RequestInit,
  timeoutMs = API_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function checkApiMode(): Promise<ApiMode> {
  const base = getApiBaseUrl();
  if (!base) {
    return "saved";
  }
  try {
    const res = await fetchWithTimeout(`${base}/health`, { method: "GET" }, API_TIMEOUT_MS);
    if (!res.ok) return "unreachable";
    const data = (await res.json()) as { status?: string };
    return data.status === "ok" ? "live" : "unreachable";
  } catch {
    return "unreachable";
  }
}

export interface MatchPredictPayload {
  home_team: string;
  away_team: string;
  home_elo_delta: number;
  away_elo_delta: number;
  home_form_delta: number;
  away_form_delta: number;
}

export async function postFootballMatch(
  payload: MatchPredictPayload
): Promise<FootballMatchResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(`${base}/football/match`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as FootballMatchResult;
}

export interface SeasonSimPayload {
  club_changes: Record<string, { elo_delta: number; form_delta: number }>;
  seed: number;
  n_runs: number;
}

export async function postFootballSeason(
  payload: SeasonSimPayload
): Promise<FootballSeasonResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  // Allow slightly longer budget (6s) for 10,000-run Monte Carlo while keeping fail-fast behavior
  const res = await fetchWithTimeout(
    `${base}/football/season`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    6000
  );
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as FootballSeasonResult;
}

export async function postFootballProjectionRefresh(
  nRuns = 2000
): Promise<FootballExamplesFile["projection_2026_27"]> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(
    `${base}/football/projection/refresh`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n_runs: nRuns, download: true }),
    },
    25000
  );
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as FootballExamplesFile["projection_2026_27"];
}

export interface HealthPredictPayload {
  dataset: HealthDatasetKey;
  fields: Record<string, number>;
}

export async function postHealthPredict(
  payload: HealthPredictPayload
): Promise<HealthPredictResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(`${base}/health/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as HealthPredictResult;
}

export interface ShopRecommendPayload {
  dataset: ShopDatasetKey;
  item_indices: number[];
  k?: number;
}

export async function postShopRecommend(
  payload: ShopRecommendPayload
): Promise<ShopRecommendResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(`${base}/shop/recommend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ k: 8, ...payload }),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as ShopRecommendResult;
}

export interface PricesForecastPayload {
  dataset: PricesDatasetKey;
  series_id: string;
  horizon: number;
  local_shock_pct: number;
  regional_shock_pct: number;
  fx_shock_pct: number;
}

export async function postPricesForecast(
  payload: PricesForecastPayload
): Promise<PricesForecastResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(`${base}/prices/forecast`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as PricesForecastResult;
}

export interface CropDiagnosePayload {
  dataset: CropDatasetKey;
  sample_id?: string;
  image_base64?: string;
  brightness_factor: number;
  blur_radius: number;
  jpeg_quality: number;
  use_tta: boolean;
}

export async function postCropDiagnose(
  payload: CropDiagnosePayload
): Promise<CropDiagnoseResult> {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("No local API address configured.");
  }
  const res = await fetchWithTimeout(
    `${base}/crop/diagnose`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    6000
  );
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as CropDiagnoseResult;
}
