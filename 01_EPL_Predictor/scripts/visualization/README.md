# Visualization Scripts (Primary Plotting Suite)

All charts are generated via reusable Python scripts here and exported to `visualizations/` at **300 DPI**.

## Visual Quality Standards (Follow in Every Script)

1. **Consistent theme & typography:** Set a clean global style (`sns.set_theme(style="whitegrid", context="talk")` or a custom `matplotlib.rcParams` dict) with readable font sizes (title 14–16pt bold, subtitle 10–11pt muted gray, axis labels 11pt, tick labels 9.5–10pt).
2. **Colorblind-safe palette:** Use a consistent semantic palette across ALL charts:
   - Home Win (`H`): Deep Blue (`#0072B2`)
   - Draw (`D`): Warm Amber/Gray (`#E69F00` or `#7F8C8D`)
   - Away Win (`A`): Vermilion/Coral (`#D55E00`)
   - Reference / Baseline lines: Charcoal dashed (`#333333`)
3. **Remove chartjunk:** Despine top and right axes (`sns.despine()`), use subtle light-gray gridlines (`alpha=0.3`), and avoid 3D effects or cluttered legends—prefer **direct labels** on lines/bars where clean.
4. **Tell a story on every chart:** Include a **takeaway title** (not just "Plot 1"), a **subtitle** stating the season window (`Phase 1: EPL 2021-22 to 2025-26, n=1,900`), and a **footer caption** citing the data source.
5. **Export cleanly:** Always save with `bbox_inches="tight"`, `dpi=300`, `facecolor="white"`, and call `plt.close(fig)` to prevent memory leaks.

## Script Execution Order

1. `01_plot_eda.py` — Outcome rates by season, home-advantage shift, goal & xG distributions, missing-data audit.
2. `02_plot_team_strength.py` — Multi-season ClubElo/Custom Elo trajectories, xG vs. actual goals quadrant scatter, promoted-club Elo paths.
3. `03_plot_features.py` — Clustered feature correlation heatmap, top feature class-separation plots, Train/Val/Test distribution drift checks.
4. `04_plot_model_comparison.py` — Model leaderboard vs. baselines & bookmaker benchmark, normalized confusion matrices, calibration reliability curves, permutation feature importance.
