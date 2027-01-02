/**
 * Pure scoring, probability construction, and 100-dot allocation module.
 * All Brier scores are computed from exact floating-point probabilities,
 * never from rounded dot counts.
 */

export const EVEN_EPSILON = 1e-9;

export type RoundVerdict = "user" | "model" | "even";

/**
 * Multi-class Brier score: sum_k (p_k - y_k)^2, where y_k is 1 at actualIndex and 0 elsewhere.
 * Range: [0, 2]. Lower is better. Matches 01_EPL_Predictor/scripts/evaluation/metrics.py.
 */
export function multiclassBrier(probs: readonly number[], actualIndex: number): number {
  if (probs.length < 2) {
    throw new Error("probs must contain at least 2 classes");
  }
  if (!Number.isInteger(actualIndex) || actualIndex < 0 || actualIndex >= probs.length) {
    throw new Error(`actualIndex ${actualIndex} out of bounds for ${probs.length} classes`);
  }
  let sum = 0;
  for (let i = 0; i < probs.length; i++) {
    const y = i === actualIndex ? 1 : 0;
    const diff = probs[i] - y;
    sum += diff * diff;
  }
  return sum;
}

/**
 * Binary Brier score (HealthML): (p - y)^2.
 * Range: [0, 1]. Lower is better.
 */
export function binaryBrier(probPositive: number, actualPositive: 0 | 1): number {
  const diff = probPositive - actualPositive;
  return diff * diff;
}

/**
 * Single-case Mean Absolute Scaled Error (MASE) contribution for AgriPrices:
 * |predPrice - actualPrice| / seasonalScale.
 * Scale-free and comparable across currencies (UGX, KES, TZS, RWF, ETB). Lower is better.
 */
export function scaledPriceError(
  predPrice: number,
  actualPrice: number,
  seasonalScale: number
): number {
  if (!Number.isFinite(seasonalScale) || seasonalScale <= 0) {
    throw new Error(`seasonalScale ${seasonalScale} must be positive`);
  }
  return Math.abs(predPrice - actualPrice) / seasonalScale;
}

/**
 * Check whether actual price falls inside [lower, upper] prediction interval (inclusive).
 */
export function isInsideBand(actualPrice: number, lower: number, upper: number): boolean {
  return actualPrice >= lower && actualPrice <= upper;
}

/**
 * Compare user vs model Brier scores (lower wins).
 * Equal within 1e-9 produces "even".
 */
export function judgeRound(userBrier: number, modelBrier: number): RoundVerdict {
  const delta = userBrier - modelBrier;
  if (Math.abs(delta) < EVEN_EPSILON) {
    return "even";
  }
  return delta < 0 ? "user" : "model";
}

/**
 * Build a multi-class probability vector from a chosen option and confidence percentage.
 * The picked option gets confidencePct / 100; the remainder is split evenly over the others.
 *
 * Ranges from docs/PLAN.md §6:
 * - 3-class (Football): confidencePct in [34, 99]
 * - 4-class (ShopML):   confidencePct in [26, 99]
 */
export function buildProbsFromPick(
  nOptions: number,
  pickedIndex: number,
  confidencePct: number
): number[] {
  if (!Number.isInteger(nOptions) || nOptions < 2) {
    throw new Error("nOptions must be an integer >= 2");
  }
  if (!Number.isInteger(pickedIndex) || pickedIndex < 0 || pickedIndex >= nOptions) {
    throw new Error(`pickedIndex ${pickedIndex} out of bounds for ${nOptions} options`);
  }
  if (!Number.isFinite(confidencePct) || confidencePct <= 0 || confidencePct >= 100) {
    throw new Error(`confidencePct ${confidencePct} must be strictly between 0 and 100`);
  }
  const pPick = confidencePct / 100;
  const pOther = (1 - pPick) / (nOptions - 1);
  return Array.from({ length: nOptions }, (_, i) => (i === pickedIndex ? pPick : pOther));
}

/**
 * Build binary probabilities [positive, negative] from a 1..99 slider (HealthML).
 */
export function buildBinaryProbsFromSlider(sliderPct: number): [number, number] {
  if (!Number.isFinite(sliderPct) || sliderPct < 1 || sliderPct > 99) {
    throw new Error(`sliderPct ${sliderPct} must be between 1 and 99`);
  }
  return [sliderPct / 100, (100 - sliderPct) / 100];
}

/**
 * Largest-remainder (Hamilton) method to allocate exactly `total` integer dots (default 100)
 * from a probability vector summing to ~1.
 */
export function allocateDots(probs: readonly number[], total = 100): number[] {
  if (probs.length === 0) return [];
  const sum = probs.reduce((acc, v) => acc + v, 0);
  if (sum <= 0) {
    throw new Error("Probability sum must be positive");
  }
  const exact = probs.map((p) => (p / sum) * total);
  const floors = exact.map((x) => Math.floor(x));
  const remainder = total - floors.reduce((acc, v) => acc + v, 0);

  const ranked = exact
    .map((x, idx) => ({ idx, frac: x - floors[idx] }))
    .sort((a, b) => (b.frac !== a.frac ? b.frac - a.frac : a.idx - b.idx));

  for (let i = 0; i < remainder; i++) {
    floors[ranked[i].idx] += 1;
  }
  return floors;
}

/**
 * Deterministic Fisher-Yates shuffle returning a new array (for random no-repeat case order).
 */
export function shuffleItems<T>(items: readonly T[], rng: () => number = Math.random): T[] {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}
