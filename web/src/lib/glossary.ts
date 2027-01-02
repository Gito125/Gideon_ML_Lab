export type GlossaryProjectKey = "football" | "health" | "shop" | "prices" | "crop";

export interface GlossaryTerm {
  plainLabel: string;
  technicalTerm: string;
  shortHint: string;
  detail: string;
}

export interface ProjectGlossary {
  docHref: string;
  quickSummary: string;
  terms: GlossaryTerm[];
}

export const PROJECT_GLOSSARIES: Record<GlossaryProjectKey, ProjectGlossary> = {
  football: {
    docHref: "/football/documentation#key-terms",
    quickSummary:
      "Pick any two clubs, shift their strength or recent form, and see how pre-match win/draw/loss odds and the 380-match league table respond.",
    terms: [
      {
        plainLabel: "Club strength (Elo)",
        technicalTerm: "Pre-match Elo rating",
        shortHint: "Long-term club power score. +100 is roughly a title contender vs upper mid-table.",
        detail:
          "Elo updates after every historical match: beating a strong club away earns more points than beating a bottom club at home. Promoted clubs start with a Championship prior so the model never guesses blind on Matchday 1.",
      },
      {
        plainLabel: "Recent form (last 5)",
        technicalTerm: "Rolling 5-match points per game",
        shortHint: "Short-term hot or cold streak over the club's last 5 matches (0.0 to 3.0 pts/game).",
        detail:
          "Captures short-run momentum separately from long-term Elo. Every rolling average uses strictly prior matches (shift(1) verified) so zero match-day information ever leaks into pre-match predictions.",
      },
      {
        plainLabel: "100-match dot split",
        technicalTerm: "Calibrated 3-class probabilities",
        shortHint: "If this fixture were played 100 times, how many end in Home win, Draw, or Away win.",
        detail:
          "Probabilities are temperature-calibrated on the 2024-25 validation season so that matches rated 60% Home win actually finish as Home wins roughly 60% of the time.",
      },
      {
        plainLabel: "Season simulation",
        technicalTerm: "10,000-run Dixon-Coles Monte Carlo",
        shortHint: "Plays all 380 fixtures 10,000 times with realistic scorelines to estimate Title, Top-4, and Relegation odds.",
        detail:
          "Couples the match-outcome probabilities with a low-score-adjusted Negative Binomial (Dixon-Coles) scoreline grid and official Premier League Points -> Goal Difference -> Goals For tie-breakers.",
      },
      {
        plainLabel: "Log loss & Brier score",
        technicalTerm: "Proper probability scoring rules",
        shortHint: "Lower is better. Both reward honest probabilities and punish overconfident wrong calls.",
        detail:
          "Raw accuracy ignores draws and confidence. Log loss and 3-class Brier score (0.000 perfect, 0.667 equal-thirds guess) measure whether the model's odds can be trusted for season simulation and head-to-head comparison against bookmakers.",
      },
    ],
  },

  health: {
    docHref: "/health/documentation#key-terms",
    quickSummary:
      "Adjust a patient profile's vitals or lifestyle indicators to see how the fitted screening model's risk estimate shifts. Educational only, never medical advice.",
    terms: [
      {
        plainLabel: "Blood pressure (top / bottom)",
        technicalTerm: "Systolic & Diastolic BP (mm Hg)",
        shortHint: "Pumping pressure over resting pressure. Typical normal is around 120/80 mm Hg.",
        detail:
          "From raw systolic (ap_hi) and diastolic (ap_lo) readings, the pipeline derives pulse pressure, mean arterial pressure (MAP), and AHA hypertension stages, which are the strongest observational predictors in the clinical exam cohort.",
      },
      {
        plainLabel: "Cholesterol & Glucose tiers",
        technicalTerm: "Ordinal lab levels (1-3)",
        shortHint: "1 = Normal, 2 = Above normal, 3 = Well above normal.",
        detail:
          "Recorded as three clinical buckets in the 70k exam cohort and combined with BMI and blood pressure into composite cardiometabolic risk counts.",
      },
      {
        plainLabel: "Screening flag (~90% catch rate)",
        technicalTerm: "Validation-tuned high-sensitivity cutoff",
        shortHint: "Flags high-risk records early: 26.5% cutoff in the clinic cohort, 6.0% in the CDC survey.",
        detail:
          "Because missing a true positive is costly in screening, the decision threshold is tuned on validation folds to catch ~90% of positive cases rather than maximizing raw accuracy (which collapses on 10%-prevalence surveys).",
      },
      {
        plainLabel: "Why single changes do not add up",
        technicalTerm: "Non-additive interaction features",
        shortHint: "Changing two risk factors together can move predicted risk much more than changing one alone.",
        detail:
          "Tree ensembles learn interactions like BMI x systolic BP and age x systolic BP. At severe hypertension, lowering weight alone stays flat on a high-risk plateau, whereas lowering blood pressure and lipids together drops the estimate sharply. These reflect observational correlations, not causal treatment effects.",
      },
      {
        plainLabel: "ROC-AUC, Brier & Fairness gap",
        technicalTerm: "Discrimination, calibration & subgroup sensitivity",
        shortHint: "ROC-AUC ranks high vs low risk (higher wins); Brier grades probability accuracy (lower wins).",
        detail:
          "Fairness audits check whether a single global cutoff misses more positive cases in specific sex or age groups (for example, younger adults under 45 have lower sensitivity under one global threshold because their base rate is lower).",
      },
    ],
  },

  shop: {
    docHref: "/shop/documentation#key-terms",
    quickSummary:
      "Add or remove products in a shopping cart to see which brand-new items the two-stage ranker surfaces next, excluding items already in the cart.",
    terms: [
      {
        plainLabel: "New-item discovery",
        technicalTerm: "Repeat-masked next-purchase ranking",
        shortHint: "Recommends products the shopper has NOT bought before, rather than repeating past staples.",
        detail:
          "Primary evaluation masks every item already in the shopper's historical basket so models must genuinely discover new products (repeat-inclusive NDCG@10 is tracked alongside for transparency).",
      },
      {
        plainLabel: "Two-stage recommender",
        technicalTerm: "Stage-1 Retrieval (Top-100) + Stage-2 XGBRanker",
        shortHint: "Step 1 shortlists 100 candidate products; Step 2 uses XGBoost to sort the best 10 to the top.",
        detail:
          "Stage 1 blends collaborative filtering (ALS, BM25 item-KNN, SVD), basket co-purchase, trending velocity, and 12 reserved text-content slots. Stage 2 trains XGBRanker out-of-time on 24 features so it never memorizes Stage-1 scores.",
      },
      {
        plainLabel: "Cold-start products",
        technicalTerm: "Zero-history catalog items (TF-IDF + SVD)",
        shortHint: "Brand-new items with few or zero past sales, matched by title, brand, category, and price.",
        detail:
          "Pure collaborative filtering cannot recommend items nobody has bought yet. Reserving 12 of the 100 shortlist slots for text-content similarity lets cold items reach the Stage-2 ranker.",
      },
      {
        plainLabel: "NDCG@10",
        technicalTerm: "Normalized Discounted Cumulative Gain at 10",
        shortHint: "Higher is better. Rewards putting the item the shopper actually buys near Rank #1, not #10.",
        detail:
          "Always read absolute NDCG@10 next to the Global Popularity and Best Pure CF baselines. On 99.999%-sparse catalogues like Beauty, absolute scores are small (0.0342), so relative percent lifts alone can mislead.",
      },
      {
        plainLabel: "Catalogue coverage & Gini",
        technicalTerm: "Long-tail diversity & popularity-bias audit",
        shortHint: "Measures what % of the store gets recommended so the system does not repeat the same 10 bestsellers.",
        detail:
          "Coverage@10 tracks the share of unique catalog products surfaced across all test shoppers (20.8% to 29.2%), while Exposure Gini measures how concentrated recommendations are on head bestsellers.",
      },
    ],
  },

  prices: {
    docHref: "/prices/documentation#key-terms",
    quickSummary:
      "Choose a market and food staple, pick 1, 3, or 6 months ahead, and slide a local, regional, or currency shock to see how the forecast and 80% price range react.",
    terms: [
      {
        plainLabel: "Local price jump / drop",
        technicalTerm: "Local market 1-month momentum shock (log_ret_1m)",
        shortHint: "Simulates a sudden local shortage (+%) or bumper harvest (-%) in this specific market.",
        detail:
          "Perturbs the market's recent 1-month log-return and 3-month moving-average gap to show how the fitted model propagates a sudden local price swing into future months.",
      },
      {
        plainLabel: "Neighboring-country price spike",
        technicalTerm: "Regional cross-border USD spread shock",
        shortHint: "Simulates food prices rising or falling across neighboring East African markets.",
        detail:
          "Shifts the regional cross-border USD median return and national median return across Uganda, Kenya, Tanzania, Rwanda, and Ethiopia, testing how border trade co-movement feeds into local market quotes.",
      },
      {
        plainLabel: "Currency weakening (FX)",
        technicalTerm: "Implied FX depreciation pressure",
        shortHint: "Simulates local currency losing value against the US dollar (+%), raising import and transport costs.",
        detail:
          "Derived causally from the gap between local-currency and USD-converted WFP quotes (implied_fx_ret_1m). Perturbing it shows how sensitive the forecast is to exchange-rate pressure.",
      },
      {
        plainLabel: "80% & 90% price range",
        technicalTerm: "Split-Conformal prediction intervals",
        shortHint: "The realistic low-to-high range where actual prices landed ~80% or ~90% of the time in validation.",
        detail:
          "Calibrated from out-of-sample chronological validation residuals without assuming bell-curve noise. In East Africa test data (2025-2026), empirical coverage hits 82.3% (80% target) and 90.5% (90% target).",
      },
      {
        plainLabel: "Same month last year (baseline)",
        technicalTerm: "Seasonal Naive (t-12) benchmark",
        shortHint: "Simple rule that guesses next month's price will match the same harvest month one year ago.",
        detail:
          "Because African staple prices follow harvest calendars, Seasonal Naive is the honest floor every forecasting model must beat.",
      },
      {
        plainLabel: "Scaled error (MASE) & sMAPE",
        technicalTerm: "Mean Absolute Scaled Error & symmetric % error",
        shortHint: "Lower is better. MASE < 1.00 beats the seasonal baseline and compares UGX, KES, TZS, RWF & ETB fairly.",
        detail:
          "Divides each market's forecast error by its own historical 12-month seasonal-naive error so a 3,000 UGX market and a 110 KES market are graded on the exact same unitless scale. sMAPE reports average percentage error.",
      },
    ],
  },

  crop: {
    docHref: "/crop/documentation#key-terms",
    quickSummary:
      "Pick a real Ugandan cassava leaf or root photo (or upload your own locally), test harsh sunlight, blur, or WhatsApp compression, and toggle the Grad-CAM heatmap to see where the model looks.",
    terms: [
      {
        plainLabel: "Photo brightness (glare / shadow)",
        technicalTerm: "Photometric brightness factor (0.45x to 1.65x)",
        shortHint: "Simulates harsh midday sun glare (>1.0x) or dark under-canopy shade (<1.0x).",
        detail:
          "Tests whether the vision model relies on real disease texture/lesions rather than fragile lighting levels. Both leaf and root models stay resilient to moderate glare and shadow.",
      },
      {
        plainLabel: "Camera focus blur",
        technicalTerm: "Gaussian blur radius (r = 0.0 to 3.5)",
        shortHint: "Simulates a shaky or out-of-focus phone camera.",
        detail:
          "Exposes the leaf model's #1 real-world weak spot: heavy blur (r=2.0) drops leaf MobileNetV3-Large Macro-F1 from 0.6728 to 0.1433, proving a field app should reject blurry photos before diagnosing.",
      },
      {
        plainLabel: "WhatsApp / 2G compression",
        technicalTerm: "JPEG quality factor (q = 15 to 100)",
        shortHint: "Simulates heavy file compression when farmers send photos over slow rural 2G networks.",
        detail:
          "Compresses the image in memory before ONNX inference to verify that block artifacts do not flip healthy leaves into false disease alarms.",
      },
      {
        plainLabel: "4-angle accuracy boost (TTA)",
        technicalTerm: "4-View Test-Time Augmentation",
        shortHint: "Checks the photo from 4 flips/rotations and averages the probabilities (slower, steadier).",
        detail:
          "Runs the original photo plus horizontal flip, vertical flip, and 90-degree rotation through the ONNX model and averages the calibrated softmax probabilities.",
      },
      {
        plainLabel: "Grad-CAM heatmap",
        technicalTerm: "Gradient-weighted Class Activation Map",
        shortHint: "Highlights in red/yellow the exact leaf spots or root lesions that drove the AI's diagnosis.",
        detail:
          "Extracted from the final spatial feature map. On 80 held-out necrotic roots, Grad-CAM focused 4.13x more strongly on true expert-masked necrosis than background tissue without ever training on pixel masks.",
      },
      {
        plainLabel: "Macro-F1 & ONNX CPU speed",
        technicalTerm: "Balanced class F1 & FP32 ONNXRuntime latency",
        shortHint: "Macro-F1 weights rare diseases equally with common ones; ONNX runs fast on plain CPUs (no GPU).",
        detail:
          "Because Cassava Mosaic Disease (CMD) is 61.5% of leaf photos while Bacterial Blight (CBB) is only 5.1%, Macro-F1 prevents hiding minority misses. FP32 ONNX runs in 7.15 ms/img (leaves) and 29.68 ms/img (roots) on CPU.",
      },
    ],
  },
};
