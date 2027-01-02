import { describe, expect, it } from "vitest";
import {
  allocateDots,
  binaryBrier,
  buildBinaryProbsFromSlider,
  buildProbsFromPick,
  isInsideBand,
  judgeRound,
  multiclassBrier,
  scaledPriceError,
} from "./scoring";

describe("multiclassBrier (PLAN.md §6 reference cases)", () => {
  const visitor = [0.7, 0.15, 0.15];
  const model = [0.48, 0.27, 0.25];

  it("matches Home outcome: visitor 0.135 vs model 0.4058", () => {
    expect(multiclassBrier(visitor, 0)).toBeCloseTo(0.135, 6);
    expect(multiclassBrier(model, 0)).toBeCloseTo(0.4058, 6);
    expect(judgeRound(multiclassBrier(visitor, 0), multiclassBrier(model, 0))).toBe("user");
  });

  it("matches Draw outcome: visitor 1.235 vs model 0.8258", () => {
    expect(multiclassBrier(visitor, 1)).toBeCloseTo(1.235, 6);
    expect(multiclassBrier(model, 1)).toBeCloseTo(0.8258, 6);
    expect(judgeRound(multiclassBrier(visitor, 1), multiclassBrier(model, 1))).toBe("model");
  });

  it("matches Away outcome: visitor 1.235 vs model 0.8658", () => {
    expect(multiclassBrier(visitor, 2)).toBeCloseTo(1.235, 6);
    expect(multiclassBrier(model, 2)).toBeCloseTo(0.8658, 6);
    expect(judgeRound(multiclassBrier(visitor, 2), multiclassBrier(model, 2))).toBe("model");
  });

  it("scores equal-thirds guess at 2/3 (0.66667)", () => {
    const third = 1 / 3;
    expect(multiclassBrier([third, third, third], 0)).toBeCloseTo(2 / 3, 6);
  });
});

describe("binaryBrier (HealthML)", () => {
  it("computes (p - y)^2 for positive and negative outcomes", () => {
    expect(binaryBrier(0.8, 1)).toBeCloseTo(0.04, 6);
    expect(binaryBrier(0.8, 0)).toBeCloseTo(0.64, 6);
    expect(binaryBrier(0.25, 0)).toBeCloseTo(0.0625, 6);
  });
});

describe("judgeRound evenness rule", () => {
  it("returns even when scores differ by less than 1e-9", () => {
    expect(judgeRound(0.4, 0.4 + 5e-10)).toBe("even");
    expect(judgeRound(0.4, 0.4 - 5e-10)).toBe("even");
  });

  it("distinguishes differences >= 1e-9", () => {
    expect(judgeRound(0.4, 0.4 + 2e-9)).toBe("user");
    expect(judgeRound(0.4 + 2e-9, 0.4)).toBe("model");
  });
});

describe("allocateDots (largest-remainder method)", () => {
  it("always sums to 100 including equal thirds (33.3/33.3/33.3)", () => {
    const dots = allocateDots([1 / 3, 1 / 3, 1 / 3]);
    expect(dots).toEqual([34, 33, 33]);
    expect(dots.reduce((a, b) => a + b, 0)).toBe(100);
  });

  it("handles 4-class ShopML splits summing to 100", () => {
    const dots = allocateDots([0.26, 0.2466667, 0.2466667, 0.2466666]);
    expect(dots.reduce((a, b) => a + b, 0)).toBe(100);
    expect(dots[0]).toBe(26);
  });

  it("handles extreme probabilities", () => {
    const dots = allocateDots([0.99, 0.005, 0.005]);
    expect(dots).toEqual([99, 1, 0]);
    expect(dots.reduce((a, b) => a + b, 0)).toBe(100);
  });
});

describe("buildProbsFromPick and buildBinaryProbsFromSlider", () => {
  it("builds 3-class probabilities at both ends of [34, 99]", () => {
    const low = buildProbsFromPick(3, 0, 34);
    expect(low[0]).toBeCloseTo(0.34, 6);
    expect(low[1]).toBeCloseTo(0.33, 6);
    expect(low[2]).toBeCloseTo(0.33, 6);

    const high = buildProbsFromPick(3, 2, 99);
    expect(high[2]).toBeCloseTo(0.99, 6);
    expect(high[0]).toBeCloseTo(0.005, 6);
    expect(high[1]).toBeCloseTo(0.005, 6);
  });

  it("builds 4-class probabilities at both ends of [26, 99]", () => {
    const low = buildProbsFromPick(4, 1, 26);
    expect(low[1]).toBeCloseTo(0.26, 6);
    expect(low[0]).toBeCloseTo(0.74 / 3, 6);
    expect(low.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);

    const high = buildProbsFromPick(4, 3, 99);
    expect(high[3]).toBeCloseTo(0.99, 6);
    expect(high[0]).toBeCloseTo(0.01 / 3, 6);
  });

  it("builds binary probabilities at both ends of [1, 99]", () => {
    expect(buildBinaryProbsFromSlider(1)).toEqual([0.01, 0.99]);
    expect(buildBinaryProbsFromSlider(99)).toEqual([0.99, 0.01]);
  });

  it("builds 5-class CropDisease probabilities at both ends of [21, 99] and allocates 100 dots", () => {
    const low = buildProbsFromPick(5, 3, 21);
    expect(low[3]).toBeCloseTo(0.21, 6);
    expect(low[0]).toBeCloseTo(0.79 / 4, 6);
    expect(low.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    const dots = allocateDots(low);
    expect(dots.reduce((a, b) => a + b, 0)).toBe(100);
    expect(dots[3]).toBe(21);

    const high = buildProbsFromPick(5, 0, 99);
    expect(high[0]).toBeCloseTo(0.99, 6);
    expect(allocateDots(high).reduce((a, b) => a + b, 0)).toBe(100);
  });
});

describe("scaledPriceError and isInsideBand (AgriPrices)", () => {
  it("computes scale-free MASE contribution and judges lower error as winner", () => {
    const userErr = scaledPriceError(3100, 3000, 500);
    const modelErr = scaledPriceError(3250, 3000, 500);
    expect(userErr).toBeCloseTo(0.2, 6);
    expect(modelErr).toBeCloseTo(0.5, 6);
    expect(judgeRound(userErr, modelErr)).toBe("user");
  });

  it("checks inclusive conformal interval coverage", () => {
    expect(isInsideBand(2800, 2500, 3100)).toBe(true);
    expect(isInsideBand(2500, 2500, 3100)).toBe(true);
    expect(isInsideBand(3200, 2500, 3100)).toBe(false);
  });
});
