#!/usr/bin/env node
/**
 * Deterministic 1200x630 OpenGraph Evidence File card generator for all 16 routes.
 *
 * Uses the exact palette tokens from src/styles/tokens.css, the patched
 * Big Shoulders Stencil Lab 800 font, Martian Mono 400/500/600/700, and live
 * verified metrics from public/data/<project>/summary.json.
 * Zero network calls, zero port binding.
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const PUBLIC_DIR = path.join(WEB_DIR, "public");
const OG_DIR = path.join(PUBLIC_DIR, "og");
fs.mkdirSync(OG_DIR, { recursive: true });

const require = createRequire(path.join(WEB_DIR, "package.json"));
const { chromium } = require("playwright");

function readDataJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(PUBLIC_DIR, "data", relPath), "utf-8"));
}

function fontBase64(absPath) {
  return fs.readFileSync(absPath).toString("base64");
}

const stencilB64 = fontBase64(
  path.join(PUBLIC_DIR, "fonts/big-shoulders-stencil-lab-800.woff2")
);
const martianDir = path.join(WEB_DIR, "node_modules/@fontsource/martian-mono/files");
const mono400 = fontBase64(path.join(martianDir, "martian-mono-latin-400-normal.woff2"));
const mono500 = fontBase64(path.join(martianDir, "martian-mono-latin-500-normal.woff2"));
const mono600 = fontBase64(path.join(martianDir, "martian-mono-latin-600-normal.woff2"));
const mono700 = fontBase64(path.join(martianDir, "martian-mono-latin-700-normal.woff2"));

const fb = readDataJson("football/summary.json");
const hl = readDataJson("health/summary.json");
const sh = readDataJson("shop/summary.json");
const pr = readDataJson("prices/summary.json");
const cr = readDataJson("crop/summary.json");

const BASE_CSS = `
  @font-face {
    font-family: "Big Shoulders Stencil Lab";
    font-weight: 800;
    font-style: normal;
    src: url("data:font/woff2;base64,${stencilB64}") format("woff2");
  }
  @font-face {
    font-family: "Martian Mono";
    font-weight: 400;
    font-style: normal;
    src: url("data:font/woff2;base64,${mono400}") format("woff2");
  }
  @font-face {
    font-family: "Martian Mono";
    font-weight: 500;
    font-style: normal;
    src: url("data:font/woff2;base64,${mono500}") format("woff2");
  }
  @font-face {
    font-family: "Martian Mono";
    font-weight: 600;
    font-style: normal;
    src: url("data:font/woff2;base64,${mono600}") format("woff2");
  }
  @font-face {
    font-family: "Martian Mono";
    font-weight: 700;
    font-style: normal;
    src: url("data:font/woff2;base64,${mono700}") format("woff2");
  }

  :root {
    --desk: #1a1815;
    --paper: #e9e2d0;
    --ink: #141210;
    --muted: #57524a;
    --home: #1f3fbf;
    --draw: #b7791f;
    --away: #4fa095;
    --itemd: #6b3a6e;
    --vermilion: #d9381e;
  }

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    border-radius: 0;
  }

  body {
    width: 1200px;
    height: 630px;
    background: var(--desk);
    color: var(--ink);
    font-family: "Martian Mono", monospace;
    padding: 18px 28px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
  }

  .desk-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--paper);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.8px;
  }

  .desk-nav {
    display: flex;
    gap: 18px;
    font-size: 12px;
    font-weight: 600;
  }

  .desk-nav span.active {
    text-decoration: underline;
    text-underline-offset: 4px;
  }

  .paper {
    background: var(--paper);
    border: 1px solid var(--ink);
    height: 534px;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  .stencil-xl {
    font-family: "Big Shoulders Stencil Lab", sans-serif;
    font-weight: 800;
    font-size: 68px;
    line-height: 0.92;
    letter-spacing: 2.2px;
    text-transform: uppercase;
  }

  .stencil-lg {
    font-family: "Big Shoulders Stencil Lab", sans-serif;
    font-weight: 800;
    font-size: 56px;
    line-height: 0.94;
    letter-spacing: 2px;
    text-transform: uppercase;
  }

  .muted { color: var(--muted); }
  .badge-ink {
    background: var(--ink);
    color: var(--paper);
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
    display: inline-block;
  }

  .tape {
    background: var(--vermilion);
    color: #ffffff;
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1px;
    text-align: center;
    text-transform: uppercase;
  }

  .tabs {
    display: flex;
    border-bottom: 1px solid var(--ink);
    margin: -20px -24px 14px;
    padding: 0 24px;
    align-items: center;
    justify-content: space-between;
    height: 40px;
  }

  .tab-list {
    display: flex;
    height: 100%;
  }

  .tab {
    display: flex;
    align-items: center;
    padding: 0 16px;
    font-size: 12px;
    font-weight: 600;
    border-right: 1px solid var(--ink);
  }

  .tab.active {
    background: var(--ink);
    color: var(--paper);
  }

  .dot-grid {
    display: grid;
    grid-template-columns: repeat(10, 11px);
    gap: 4px;
  }

  .dot {
    width: 11px;
    height: 11px;
    border-radius: 999px;
  }
`;

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function buildDotGridHtml(countsAndColors) {
  const dots = [];
  for (const [count, bg, border] of countsAndColors) {
    for (let i = 0; i < count; i++) {
      dots.push(
        `<span class="dot" style="background:${bg};border:1px solid ${border};"></span>`
      );
    }
  }
  return `<div class="dot-grid">${dots.slice(0, 100).join("")}</div>`;
}

function wrapShell(activeProj, innerPaperHtml, routeLabel = "gideon-ml-lab.vercel.app") {
  const navItems = [
    ["football", "01 FOOTBALL"],
    ["health", "02 HEALTH"],
    ["shop", "03 SHOP"],
    ["prices", "04 PRICES"],
    ["crop", "05 CROP"],
  ];
  return `<!doctype html><html><head><meta charset="utf-8"/><style>${BASE_CSS}</style></head><body>
    <div class="desk-bar">
      <span>GIDEON ML LAB</span>
      <div class="desk-nav">
        ${navItems
          .map(
            ([k, lbl]) => `<span class="${activeProj === k ? "active" : ""}">${lbl}</span>`
          )
          .join("")}
      </div>
    </div>
    <div class="paper">
      ${innerPaperHtml}
    </div>
    <div class="desk-bar" style="font-size:12px;font-weight:500;">
      <span>${esc(routeLabel)}</span>
      <span>github.com/Gito125/Gideon_ML_Lab</span>
    </div>
  </body></html>`;
}

function buildHomeHtml() {
  const cases = [
    {
      code: "CASE 01",
      title: "FOOTBALL",
      desc: "7,600 EPL matches. Pre-match H/D/A + 10k season sim.",
      stat: `LL ${fb.headline.test_log_loss.toFixed(4)}`,
      sub: `vs Odds ${fb.headline.bookmaker.test_log_loss.toFixed(4)}`,
    },
    {
      code: "CASE 02",
      title: "HEALTH",
      desc: "70k clinic + 253k CDC survey. ~90% sens & fairness.",
      stat: `AUC ${hl.datasets.clinic.test_roc_auc.toFixed(3)} / ${hl.datasets.survey.test_roc_auc.toFixed(3)}`,
      sub: `Brier ${hl.datasets.clinic.test_brier.toFixed(3)} | ${hl.datasets.survey.test_brier.toFixed(3)}`,
    },
    {
      code: "CASE 03",
      title: "SHOP LTR",
      desc: "Two-stage XGBoost ranker across 3.9M events.",
      stat: `NDCG ${sh.datasets.retail.test_ndcg_at_10.toFixed(4)}`,
      sub: `vs Pop ${sh.datasets.retail.popularity_ndcg_at_10.toFixed(4)}`,
    },
    {
      code: "CASE 04",
      title: "AGRI PRICES",
      desc: "574 East Africa WFP markets + conformal bands.",
      stat: `MASE ${pr.datasets.uganda.test_mase.toFixed(3)} | ${pr.datasets.east_africa.test_mase.toFixed(3)}`,
      sub: `+47.2% & +52.1% vs SNaive`,
    },
    {
      code: "CASE 05",
      title: "CROP VISION",
      desc: "21.4k cassava leaves + 1,036 roots. ONNX & Grad-CAM.",
      stat: `F1 ${cr.datasets.leaf.test_macro_f1.toFixed(3)} | ${cr.datasets.root.test_macro_f1.toFixed(3)}`,
      sub: `7.15ms ONNX | 4.13x CAM`,
    },
  ];

  const inner = `
    <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--ink);padding-bottom:8px;font-size:12px;font-weight:700;letter-spacing:0.8px;">
      <span class="muted">EVIDENCE DOSSIER / FIVE LOCKED-TEST ML BENCHMARKS</span>
      <span>YOU VS MODEL VS REALITY</span>
    </div>

    <div style="display:grid;grid-template-columns:1.35fr 0.65fr;gap:22px;align-items:center;padding:8px 0 12px;border-bottom:2px solid var(--ink);">
      <div>
        <div class="stencil-xl" style="font-size:76px;margin-bottom:10px;">GIDEON ML LAB</div>
        <p style="font-size:14px;line-height:1.48;max-width:640px;">
          Play against five trained machine learning models on real held-out test records,
          then inspect the chronological splits, baselines, calibration curves, and honest limits.
        </p>
      </div>
      <div style="border:1px solid var(--ink);padding:14px;display:flex;flex-direction:column;gap:8px;">
        <div class="muted" style="font-size:11px;font-weight:700;letter-spacing:0.8px;">60-SECOND TEST</div>
        <div style="font-size:13px;font-weight:600;line-height:1.55;">
          1. Seal your call<br/>
          2. Tear the tape<br/>
          3. Audit the math
        </div>
        <div class="tape" style="margin-top:4px;">MODEL'S CALL SEALED</div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(5, 1fr);gap:10px;padding-top:4px;">
      ${cases
        .map(
          (c) => `
        <div style="border:1px solid var(--ink);padding:11px;display:flex;flex-direction:column;justify-content:space-between;height:216px;">
          <div>
            <div style="display:flex;align-items:center;gap:6px;margin-bottom:8px;">
              <span class="badge-ink">${esc(c.code)}</span>
            </div>
            <div style="font-size:13px;font-weight:700;margin-bottom:6px;">${esc(c.title)}</div>
            <p class="muted" style="font-size:11px;line-height:1.42;">${esc(c.desc)}</p>
          </div>
          <div style="border-top:1px solid var(--ink);padding-top:8px;">
            <div class="muted" style="font-size:10px;font-weight:600;margin-bottom:2px;">LOCKED TEST</div>
            <div style="font-size:13px;font-weight:700;">${esc(c.stat)}</div>
            <div class="muted" style="font-size:10px;margin-top:2px;">${esc(c.sub)}</div>
          </div>
        </div>`
        )
        .join("")}
    </div>
  `;
  return wrapShell(null, inner, "gideon-ml-lab.vercel.app");
}

function buildProjectTabs(fileTitle, activeTab) {
  return `
    <div class="tabs">
      <div class="tab-list">
        <div class="tab ${activeTab === "overview" ? "active" : ""}">Overview</div>
        <div class="tab ${activeTab === "simulate" ? "active" : ""}">Simulate</div>
        <div class="tab ${activeTab === "documentation" ? "active" : ""}">Documentation</div>
      </div>
      <div style="font-size:12px;font-weight:700;letter-spacing:0.8px;">${esc(fileTitle)}</div>
    </div>
  `;
}

function buildOverviewCard(cfg) {
  const inner = `
    <div>
      ${buildProjectTabs(cfg.fileTitle, "overview")}
      <div class="muted" style="font-size:11px;font-weight:700;letter-spacing:0.8px;margin-bottom:4px;">${esc(cfg.kicker)}</div>
      <div class="stencil-lg" style="margin-bottom:8px;">${esc(cfg.title)}</div>
      <p style="font-size:13px;line-height:1.45;max-width:980px;">${esc(cfg.subtitle)}</p>
    </div>

    <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:12px;">
      ${cfg.boxes
        .map(
          (b) => `
        <div style="border:1px solid var(--ink);padding:12px;">
          <div class="muted" style="font-size:10px;font-weight:700;letter-spacing:0.7px;margin-bottom:4px;">${esc(b.label)}</div>
          <div style="font-size:17px;font-weight:700;margin-bottom:3px;">${esc(b.value)}</div>
          <div class="muted" style="font-size:11px;line-height:1.35;">${esc(b.note)}</div>
        </div>`
        )
        .join("")}
    </div>

    <div style="border:1px solid var(--ink);padding:12px 14px;">
      <div style="display:grid;grid-template-columns:155px 1fr;gap:10px;border-bottom:1px solid var(--ink);padding-bottom:8px;margin-bottom:8px;">
        <div class="muted" style="font-size:11px;font-weight:700;">RESEARCH QUESTION</div>
        <div style="font-size:11.5px;line-height:1.4;">${esc(cfg.question)}</div>
      </div>
      <div style="display:grid;grid-template-columns:155px 1fr;gap:10px;">
        <div class="muted" style="font-size:11px;font-weight:700;">TEST FINDING</div>
        <div style="font-size:11.5px;line-height:1.4;font-weight:600;">${esc(cfg.finding)}</div>
      </div>
    </div>
  `;
  return wrapShell(cfg.proj, inner, `gideon-ml-lab.vercel.app${cfg.path}`);
}

function buildSimulateCard(cfg) {
  const inner = `
    <div>
      ${buildProjectTabs(cfg.fileTitle, "simulate")}
      <div style="display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid var(--ink);padding-bottom:8px;">
        <div>
          <div class="muted" style="font-size:11px;font-weight:700;letter-spacing:0.8px;margin-bottom:4px;">${esc(cfg.kicker)}</div>
          <div class="stencil-lg" style="font-size:48px;">${esc(cfg.title)}</div>
        </div>
        <span class="badge-ink" style="font-size:12px;padding:6px 12px;">YOU VS MODEL VS REALITY</span>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:18px;align-items:stretch;height:336px;">
      <div style="border:1px solid var(--ink);padding:16px;display:flex;flex-direction:column;justify-content:space-between;">
        <div>
          <div class="muted" style="font-size:11px;font-weight:700;margin-bottom:6px;">${esc(cfg.caseTag)}</div>
          <div style="font-size:19px;font-weight:700;margin-bottom:8px;">${esc(cfg.caseTitle)}</div>
          <p style="font-size:12px;line-height:1.48;">${esc(cfg.caseBody)}</p>
        </div>
        <div style="border-top:1px solid var(--ink);padding-top:12px;display:flex;justify-content:space-between;align-items:center;">
          <div>
            <div class="muted" style="font-size:10px;font-weight:700;">SCORING RULE</div>
            <div style="font-size:13px;font-weight:700;">${esc(cfg.scoringRule)}</div>
          </div>
          <div style="background:var(--ink);color:var(--paper);padding:10px 18px;font-size:12px;font-weight:700;">
            SEAL MY CALL
          </div>
        </div>
      </div>

      <div style="border:1px solid var(--ink);padding:16px;display:flex;flex-direction:column;justify-content:space-between;">
        <div class="tape">MODEL'S CALL SEALED</div>
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:6px 0;">
          ${cfg.visualHtml}
        </div>
        <div class="muted" style="font-size:11px;text-align:center;border-top:1px solid var(--ink);padding-top:8px;">
          ${esc(cfg.visualCaption)}
        </div>
      </div>
    </div>
  `;
  return wrapShell(cfg.proj, inner, `gideon-ml-lab.vercel.app${cfg.path}`);
}

function buildDocsCard(cfg) {
  const inner = `
    <div>
      ${buildProjectTabs(cfg.fileTitle, "documentation")}
      <div class="muted" style="font-size:11px;font-weight:700;letter-spacing:0.8px;margin-bottom:4px;">${esc(cfg.kicker)}</div>
      <div class="stencil-lg" style="font-size:48px;margin-bottom:6px;">${esc(cfg.title)}</div>
      <p class="muted" style="font-size:12px;">${esc(cfg.subtitle)}</p>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;height:332px;">
      <div style="border:1px solid var(--ink);padding:14px;display:flex;flex-direction:column;justify-content:space-between;">
        <div style="font-size:12px;font-weight:700;letter-spacing:0.6px;">${esc(cfg.chartTitle)}</div>
        <div style="display:flex;flex-direction:column;gap:11px;">
          ${cfg.bars
            .map(
              (b) => `
            <div>
              <div style="display:flex;justify-content:space-between;font-size:11px;font-weight:${b.emp ? "700" : "500"};margin-bottom:3px;">
                <span>${esc(b.label)}</span>
                <span>${esc(b.val)}</span>
              </div>
              <div style="height:12px;border:1px solid var(--ink);background:var(--paper);">
                <div style="height:100%;width:${b.pct}%;background:${b.emp ? "var(--home)" : "var(--ink)"};"></div>
              </div>
            </div>`
            )
            .join("")}
        </div>
        <div class="muted" style="font-size:10.5px;">${esc(cfg.chartFooter)}</div>
      </div>

      <div style="border:1px solid var(--ink);padding:14px;display:flex;flex-direction:column;justify-content:space-between;">
        <div>
          <div style="font-size:12px;font-weight:700;letter-spacing:0.6px;margin-bottom:10px;">HONEST MODEL LIMITATIONS</div>
          <ul style="padding-left:16px;display:flex;flex-direction:column;gap:10px;font-size:11.5px;line-height:1.42;">
            ${cfg.limits.map((l) => `<li>${esc(l)}</li>`).join("")}
          </ul>
        </div>
        <div style="border-top:1px solid var(--ink);padding-top:8px;display:flex;justify-content:space-between;font-size:11px;font-weight:600;">
          <span>${esc(cfg.splitTag)}</span>
          <span>6+ CHARTS &amp; DATA TABLES</span>
        </div>
      </div>
    </div>
  `;
  return wrapShell(cfg.proj, inner, `gideon-ml-lab.vercel.app${cfg.path}`);
}

const PAGES = [
  { slug: "home", html: buildHomeHtml() },

  // 01 FOOTBALL
  {
    slug: "football-overview",
    html: buildOverviewCard({
      proj: "football",
      path: "/football",
      fileTitle: "FILE 01 / FOOTBALL",
      kicker: "PROJECT 01 / OVERVIEW",
      title: "PREMIER LEAGUE FORECASTER",
      subtitle:
        "Calibrated pre-match Home, Draw and Away probabilities across 20 seasons (7,600 matches) + 10,000-run Dixon-Coles Monte Carlo league table simulator.",
      boxes: [
        {
          label: "CHAMPION (LOCKED 2025-26 TEST)",
          value: `Log loss ${fb.headline.test_log_loss.toFixed(4)}`,
          note: `Brier ${fb.headline.test_brier.toFixed(4)} | ECE ${fb.headline.test_ece.toFixed(4)}`,
        },
        {
          label: "BENCHMARK: BOOKMAKER ODDS",
          value: `Log loss ${fb.headline.bookmaker.test_log_loss.toFixed(4)}`,
          note: `Brier ${fb.headline.bookmaker.test_brier.toFixed(4)} (market leads slightly)`,
        },
        {
          label: "10,000-RUN SEASON SIMULATOR",
          value: `Table MAE ${fb.headline.monte_carlo.points_mae.toFixed(2)} pts`,
          note: `Spearman ${fb.headline.monte_carlo.rank_spearman.toFixed(3)} vs prior LL ${fb.headline.prior_floor.test_log_loss.toFixed(4)}`,
        },
      ],
      question:
        "Can a strictly pre-match ensemble trained on 20 seasons (147 features, zero bookmaker odds as inputs) approach market calibration and project the 380-match table?",
      finding:
        "Partially confirmed: Time-OOF Stacking beats the prior floor (1.0256 vs 1.0820 LL) and lands within 0.0103 of closing bookmaker odds.",
    }),
  },
  {
    slug: "football-simulate",
    html: buildSimulateCard({
      proj: "football",
      path: "/football/simulate",
      fileTitle: "FILE 01 / FOOTBALL",
      kicker: "PROJECT 01 / SIMULATE & CHALLENGE",
      title: "PRE-MATCH & SEASON SIMULATOR",
      caseTag: "LOCKED 2025-26 TEST FIXTURE (380 MATCHES)",
      caseTitle: "If this match were played 100 times...",
      caseBody:
        "Inspect pre-match Elo ratings and 5-match rolling form known before kick-off. Pick Home, Draw or Away, set your confidence, or perturb club Elo across a 10,000-run season.",
      scoringRule: "3-Class Brier Score (lower wins)",
      visualHtml: buildDotGridHtml([
        [48, "var(--home)", "var(--ink)"],
        [27, "var(--draw)", "var(--ink)"],
        [25, "var(--away)", "var(--ink)"],
      ]),
      visualCaption: "H 48 | D 27 | A 25 (100-dot Hamilton split)",
    }),
  },
  {
    slug: "football-documentation",
    html: buildDocsCard({
      proj: "football",
      path: "/football/documentation",
      fileTitle: "FILE 01 / FOOTBALL",
      kicker: "PROJECT 01 / DOCUMENTATION",
      title: "MODEL CARD, CHARTS & LIMITS",
      subtitle: "7,600 matches (2006-07 to 2025-26) | 147 pre-match features | 14 models compared",
      chartTitle: "2025-26 TEST LOG LOSS (LOWER IS BETTER)",
      bars: [
        { label: "Bookmaker Closing Odds", val: "1.0153", pct: 84, emp: false },
        { label: "Champion: Time-OOF Stacking", val: "1.0256", pct: 86, emp: true },
        { label: "Single Best: XGBoost", val: "1.0375", pct: 89, emp: false },
        { label: "Development-Prior Floor", val: "1.0820", pct: 98, emp: false },
      ],
      chartFooter: "Bookmaker odds held out strictly as external market benchmark.",
      limits: [
        "Trails closing bookmaker odds (1.0256 vs 1.0153 LL) because odds price live injury and lineup news.",
        "Constant development-prior floor has lower ECE (0.0199 vs 0.0394) despite poor discrimination.",
        "No live starting XI, transfer-window, managerial-change, or weather feeds. Not for wagering.",
      ],
      splitTag: "CHRONOLOGICAL 18 / 1 / 1 SEASONS",
    }),
  },

  // 02 HEALTH
  {
    slug: "health-overview",
    html: buildOverviewCard({
      proj: "health",
      path: "/health",
      fileTitle: "FILE 02 / HEALTH",
      kicker: "PROJECT 02 / OVERVIEW",
      title: "CARDIOVASCULAR RISK SCREENING",
      subtitle:
        "Calibrated binary heart-disease probability, ~90% sensitivity screening cutoffs, and subgroup fairness audits across 70k clinical and 253k CDC survey cohorts.",
      boxes: [
        {
          label: "CLINIC EXAM (70K | 49.5% POSITIVE)",
          value: `ROC-AUC ${hl.datasets.clinic.test_roc_auc.toFixed(4)}`,
          note: `Brier ${hl.datasets.clinic.test_brier.toFixed(4)} | Sens ${(hl.datasets.clinic.sensitivity * 100).toFixed(1)}% @ 26.5%`,
        },
        {
          label: "CDC HEALTH SURVEY (253K | 10.3% POS)",
          value: `ROC-AUC ${hl.datasets.survey.test_roc_auc.toFixed(4)}`,
          note: `Brier ${hl.datasets.survey.test_brier.toFixed(4)} | Sens ${(hl.datasets.survey.sensitivity * 100).toFixed(1)}% @ 6.0%`,
        },
        {
          label: "CALIBRATION (TEST ECE)",
          value: `0.0108 | 0.0008`,
          note: "Clinic & Survey ECE vs prior Brier 0.2500 & 0.0927",
        },
      ],
      question:
        "Can calibrated ensembles maintain ~90% screening sensitivity and low Brier error across balanced clinical exams and 10%-prevalence surveys, and how do age error rates shift?",
      finding:
        "Confirmed on overall metrics, but a single global cutoff lowers sensitivity for under-45 adults (66.2% clinic, 41.1% survey). Educational only.",
    }),
  },
  {
    slug: "health-simulate",
    html: buildSimulateCard({
      proj: "health",
      path: "/health/simulate",
      fileTitle: "FILE 02 / HEALTH",
      kicker: "PROJECT 02 / SIMULATE & CHALLENGE",
      title: "PATIENT RISK & WHAT-IF LAB",
      caseTag: "ANONYMISED HELD-OUT COHORT RECORD",
      caseTitle: "Of 100 patients like this, how many have heart disease?",
      caseBody:
        "Inspect measured blood pressure, BMI, cholesterol and glucose (or CDC survey indicators), slide your 1-99 risk estimate, or test non-additive cardiometabolic perturbations.",
      scoringRule: "Binary Brier Score (p - y)^2 (lower wins)",
      visualHtml: buildDotGridHtml([
        [38, "var(--home)", "var(--ink)"],
        [62, "transparent", "var(--muted)"],
      ]),
      visualCaption: "38 Disease (solid) | 62 No disease (hollow) - Not medical advice",
    }),
  },
  {
    slug: "health-documentation",
    html: buildDocsCard({
      proj: "health",
      path: "/health/documentation",
      fileTitle: "FILE 02 / HEALTH",
      kicker: "PROJECT 02 / DOCUMENTATION",
      title: "MODEL CARD, THRESHOLDS & FAIRNESS",
      subtitle: "68,527 clean clinic exams + 229,474 clean CDC BRFSS records | 13 models per cohort",
      chartTitle: "LOCKED TEST ROC-AUC (HIGHER IS BETTER)",
      bars: [
        { label: "Survey: Optimal Weighted OOF", val: "0.8383", pct: 84, emp: true },
        { label: "Survey: Clinical Tier Rule", val: "0.7692", pct: 77, emp: false },
        { label: "Clinic: Stacking Logit-OOF", val: "0.8001", pct: 80, emp: true },
        { label: "Clinic: Clinical Tier Rule", val: "0.7413", pct: 74, emp: false },
      ],
      chartFooter: "Different base rates (~50% vs ~10%): cohorts are never ranked against each other.",
      limits: [
        "Ensembles tie single XGBoost on held-out test ROC-AUC (0.8001 vs 0.8003; 0.8383 vs 0.8388).",
        "Global ~90% sensitivity cutoff yields lower sensitivity on adults <45 (66.2% clinic, 41.1% survey).",
        "Observational feature interactions only; never causal treatment effects or medical advice.",
      ],
      splitTag: "STRATIFIED 70 / 10 / 20 SPLIT",
    }),
  },

  // 03 SHOP
  {
    slug: "shop-overview",
    html: buildOverviewCard({
      proj: "shop",
      path: "/shop",
      fileTitle: "FILE 03 / SHOP",
      kicker: "PROJECT 03 / OVERVIEW",
      title: "E-COMMERCE PRODUCT RANKING",
      subtitle:
        "Two-stage collaborative, content, and out-of-time XGBoost learning-to-rank hybrid across Online Retail (1.07M), Amazon Beauty (701k), and Appliances (2.13M).",
      boxes: [
        {
          label: "ONLINE RETAIL (5,113 ITEMS)",
          value: `NDCG@10 ${sh.datasets.retail.test_ndcg_at_10.toFixed(4)}`,
          note: `vs Pop ${sh.datasets.retail.popularity_ndcg_at_10.toFixed(4)} | Cov ${(sh.datasets.retail.test_coverage_at_10 * 100).toFixed(1)}%`,
        },
        {
          label: "AMAZON BEAUTY (99.999% SPARSE)",
          value: `NDCG@10 ${sh.datasets.beauty.test_ndcg_at_10.toFixed(4)}`,
          note: `vs Pop ${sh.datasets.beauty.popularity_ndcg_at_10.toFixed(4)} | Cov ${(sh.datasets.beauty.test_coverage_at_10 * 100).toFixed(1)}%`,
        },
        {
          label: "APPLIANCES (8,394 ITEMS)",
          value: `NDCG@10 ${sh.datasets.appliances.test_ndcg_at_10.toFixed(4)}`,
          note: `vs ALS ${sh.datasets.appliances.best_pure_ndcg_at_10.toFixed(4)} | Cov ${(sh.datasets.appliances.test_coverage_at_10 * 100).toFixed(1)}%`,
        },
      ],
      question:
        "Does a two-stage hybrid recommender with 12 reserved content slots and an 82/18 out-of-time XGBRanker beat popularity and pure CF on new-item discovery?",
      finding:
        "Confirmed across all 3 locked temporal test splits on both Discovery NDCG@10 and catalogue coverage (20.8% to 29.2%).",
    }),
  },
  {
    slug: "shop-simulate",
    html: buildSimulateCard({
      proj: "shop",
      path: "/shop/simulate",
      fileTitle: "FILE 03 / SHOP",
      kicker: "PROJECT 03 / SIMULATE & CHALLENGE",
      title: "LIVE CART & 4-ITEM CHALLENGE",
      caseTag: "HELD-OUT SHOPPER HISTORY + 4 CANDIDATE PRODUCTS",
      caseTitle: "Which new product will this shopper buy next?",
      caseBody:
        "Review a shopper's pre-cutoff purchase basket, pick from 4 candidate items (1 true future discovery + 3 popularity-weighted decoys), or build a live cart.",
      scoringRule: "4-Class Brier (Retail/Appliances) | Top-1 (Beauty)",
      visualHtml: `
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;width:100%;">
          <div style="border:1px solid var(--ink);padding:12px;font-weight:700;"><span style="display:inline-block;width:10px;height:10px;background:var(--home);border:1px solid var(--ink);margin-right:8px;"></span>ITEM A (46%)</div>
          <div style="border:1px solid var(--ink);padding:12px;font-weight:700;"><span style="display:inline-block;width:10px;height:10px;background:var(--draw);border:1px solid var(--ink);margin-right:8px;"></span>ITEM B (24%)</div>
          <div style="border:1px solid var(--ink);padding:12px;font-weight:700;"><span style="display:inline-block;width:10px;height:10px;background:var(--away);border:1px solid var(--ink);margin-right:8px;"></span>ITEM C (18%)</div>
          <div style="border:1px solid var(--ink);padding:12px;font-weight:700;"><span style="display:inline-block;width:10px;height:10px;background:var(--itemd);border:1px solid var(--ink);margin-right:8px;"></span>ITEM D (12%)</div>
        </div>`,
      visualCaption: "Stage-1 Top-100 retrieval + Stage-2 XGBRanker (24 features)",
    }),
  },
  {
    slug: "shop-documentation",
    html: buildDocsCard({
      proj: "shop",
      path: "/shop/documentation",
      fileTitle: "FILE 03 / SHOP",
      kicker: "PROJECT 03 / DOCUMENTATION",
      title: "MODEL CARD, CALIBRATION & BIAS",
      subtitle: "3.9M interactions across 3 retail regimes | 13 retrieval & ranking models",
      chartTitle: "ONLINE RETAIL DISCOVERY NDCG@10 (HIGHER IS BETTER)",
      bars: [
        { label: "Champion: Two-Stage XGBoost Hybrid", val: "0.1202", pct: 95, emp: true },
        { label: "Best Pure: Cosine User-User CF", val: "0.0761", pct: 60, emp: false },
        { label: "Global Popularity Baseline", val: "0.0385", pct: 31, emp: false },
      ],
      chartFooter: "Always report absolute NDCG@10 alongside named baselines, never percent lift alone.",
      limits: [
        "Absolute discovery NDCG@10 is modest under 99.999% sparsity (Beauty 0.0342, Appliances 0.0439).",
        "Beauty 4-item softmax did not beat uniform log loss (1.3911 vs 1.3863) -> scored by Top-1 pick.",
        "Offline historical purchase alignment only; does not replace live online A/B conversion tests.",
      ],
      splitTag: "STRICT TEMPORAL 70 / 15 / 15 + 82/18 LTR",
    }),
  },

  // 04 PRICES
  {
    slug: "prices-overview",
    html: buildOverviewCard({
      proj: "prices",
      path: "/prices",
      fileTitle: "FILE 04 / PRICES",
      kicker: "PROJECT 04 / OVERVIEW",
      title: "AGRICULTURAL PRICE FORECASTER",
      subtitle:
        "Multi-series staple food price forecasting at 1-, 3-, and 6-month horizons with Split-Conformal 80% & 90% intervals across 43 Ugandan and 574 East African markets.",
      boxes: [
        {
          label: "UGANDA (43 MARKETS | 5,106 TEST)",
          value: `MASE ${pr.datasets.uganda.test_mase.toFixed(4)}`,
          note: `+${pr.datasets.uganda.gain_vs_snaive_pct.toFixed(1)}% vs SNaive (1.1635) | sMAPE ${pr.datasets.uganda.test_smape.toFixed(2)}%`,
        },
        {
          label: "EAST AFRICA (5 COUNTRIES | 574 MKTS)",
          value: `MASE ${pr.datasets.east_africa.test_mase.toFixed(4)}`,
          note: `+${pr.datasets.east_africa.gain_vs_snaive_pct.toFixed(1)}% vs SNaive (3.4535) | sMAPE ${pr.datasets.east_africa.test_smape.toFixed(2)}%`,
        },
        {
          label: "CONFORMAL INTERVAL COVERAGE",
          value: `82.3% / 90.5%`,
          note: "East Africa empirical 80% & 90% test band coverage",
        },
      ],
      question:
        "Does a global log-return ensemble beat per-market statistical & linear models across East Africa, and does cross-border pooling improve accuracy over Uganda-only data?",
      finding:
        "Confirmed: +47.2% & +52.1% over Seasonal Naive at h=1m, ties Uganda solo (0.6178 vs 0.6145) while unlocking +30.8% gain at h=6m.",
    }),
  },
  {
    slug: "prices-simulate",
    html: buildSimulateCard({
      proj: "prices",
      path: "/prices/simulate",
      fileTitle: "FILE 04 / PRICES",
      kicker: "PROJECT 04 / SIMULATE & CHALLENGE",
      title: "MARKET SHOCK & HORIZON SIMULATOR",
      caseTag: "2025-2026 HELD-OUT WFP MARKET WINDOW",
      caseTitle: "Call next month's staple food price from 24m history",
      caseBody:
        "Inspect 24 months of pre-cutoff market prices in UGX, KES, TZS, RWF or ETB, call the t+1 price, or simulate 1m/3m/6m supply spikes and FX shocks.",
      scoringRule: "Scaled Error (MASE) + 80% Conformal Band",
      visualHtml: `
        <svg viewBox="0 0 320 120" style="width:100%;height:auto;border:1px solid var(--ink);background:var(--paper);">
          <polyline fill="none" stroke="#141210" stroke-width="2.5" points="16,92 52,84 88,70 124,78 160,54 196,61 232,42 256,48"/>
          <line x1="256" y1="12" x2="256" y2="108" stroke="#57524a" stroke-width="1" stroke-dasharray="4 3"/>
          <line x1="292" y1="22" x2="292" y2="76" stroke="#b7791f" stroke-width="7"/>
          <circle cx="292" cy="46" r="6" fill="#1f3fbf" stroke="#141210" stroke-width="1.5"/>
        </svg>`,
      visualCaption: "24-month history + point forecast + Split-Conformal 80% band",
    }),
  },
  {
    slug: "prices-documentation",
    html: buildDocsCard({
      proj: "prices",
      path: "/prices/documentation",
      fileTitle: "FILE 04 / PRICES",
      kicker: "PROJECT 04 / DOCUMENTATION",
      title: "MODEL CARD, HORIZON DECAY & LIMITS",
      subtitle: "359.5k WFP HDX observations (UGA, KEN, TZA, RWA, ETH) | 11 families (20+ models)",
      chartTitle: "UGANDA H=1M TEST MASE (LOWER IS BETTER)",
      bars: [
        { label: "Champion: Optimal Weighted Ensemble", val: "0.6145", pct: 53, emp: true },
        { label: "Linear: Robust HuberRegressor", val: "0.6339", pct: 55, emp: false },
        { label: "Statistical: Per-Series Theta", val: "0.6480", pct: 56, emp: false },
        { label: "Baseline: Seasonal Naive (t-12)", val: "1.1635", pct: 98, emp: false },
      ],
      chartFooter: "Log-return target enables tree extrapolation above historical nominal price ceilings.",
      limits: [
        "Price-history & spatial spreads only: no exogenous rainfall, NDVI, fuel, or FX feeds.",
        "Best single GBDT ties the ensemble on Test MASE (0.6134 vs 0.6145; 1.6418 vs 1.6537).",
        "Uganda-only h=6m plateaus vs Seasonal Naive (-2.6%), whereas 5-country pooling gains +30.8%.",
      ],
      splitTag: "WALK-FORWARD CV + 2025-26 LOCKED TEST",
    }),
  },

  // 05 CROP
  {
    slug: "crop-overview",
    html: buildOverviewCard({
      proj: "crop",
      path: "/crop",
      fileTitle: "FILE 05 / CROP",
      kicker: "PROJECT 05 / OVERVIEW",
      title: "CASSAVA DISEASE DIAGNOSTICS",
      subtitle:
        "CPU-deployable ONNX vision diagnostics, weakly-supervised Grad-CAM necrosis localization, and Leaf-to-Root transfer across 21,397 Ugandan leaves & 1,036 masked roots.",
      boxes: [
        {
          label: "UGANDAN LEAVES (21,397 | 5 CLASSES)",
          value: `Macro-F1 ${cr.datasets.leaf.test_macro_f1.toFixed(4)}`,
          note: `Acc ${(cr.datasets.leaf.test_accuracy * 100).toFixed(1)}% | ONNX ${cr.datasets.leaf.onnx.fp32_ms} ms (${cr.datasets.leaf.onnx.speedup}x)`,
        },
        {
          label: "MASKED ROOTS (1,036 | 4 GRADES)",
          value: `Macro-F1 ${cr.datasets.root.test_macro_f1.toFixed(4)}`,
          note: `MobileViT-S (${cr.datasets.root.onnx.fp32_ms} ms ONNX) | ${cr.gradcam_mask_audit.median_cam_ratio.toFixed(2)}x CAM focus`,
        },
        {
          label: "LEAF -> ROOT WEIGHT TRANSFER",
          value: `0.5878 vs 0.5546`,
          note: "Beats ImageNet (+0.0332 Test, +0.0656 Val) & Scratch (0.3408)",
        },
      ],
      question:
        "Can a calibrated CPU-deployable vision pipeline beat classical CV on Ugandan leaf & root photos, and does transferring leaf weights improve root necrosis diagnosis?",
      finding:
        "Confirmed: beats Classical CV (0.6785 vs 0.4213; 0.6977 vs 0.4544), localizes necrosis at 4.13x without pixel masks, and Leaf->Root transfer beats ImageNet.",
    }),
  },
  {
    slug: "crop-simulate",
    html: buildSimulateCard({
      proj: "crop",
      path: "/crop/simulate",
      fileTitle: "FILE 05 / CROP",
      kicker: "PROJECT 05 / SIMULATE & CHALLENGE",
      title: "ONNX FIELD-STRESS & GRAD-CAM LAB",
      caseTag: "HELD-OUT UGANDAN SMARTPHONE PHOTO (PHASH DEDUPED)",
      caseTitle: "Diagnose leaf diseases & root necrosis vs ONNX CPU",
      caseBody:
        "Inspect real Makerere / NaCRRI / TARI field photos, call the disease class and confidence, toggle neural Grad-CAM heatmaps, or stress-test glare, blur & 2G JPEG.",
      scoringRule: "5-Class / 4-Grade Brier Score (lower wins)",
      visualHtml: buildDotGridHtml([
        [62, "var(--itemd)", "var(--ink)"],
        [14, "var(--draw)", "var(--ink)"],
        [10, "var(--away)", "var(--ink)"],
        [6, "var(--home)", "var(--ink)"],
        [8, "transparent", "var(--muted)"],
      ]),
      visualCaption: "CMD 62 | CBSD 14 | CGM 10 | CBB 6 | Healthy 8 (7.15ms ONNX)",
    }),
  },
  {
    slug: "crop-documentation",
    html: buildDocsCard({
      proj: "crop",
      path: "/crop/documentation",
      fileTitle: "FILE 05 / CROP",
      kicker: "PROJECT 05 / DOCUMENTATION",
      title: "MODEL CARD, ONNX & TRANSFER PROOF",
      subtitle: "21,397 leaves + 1,036 pixel-masked roots (CC BY 4.0) | 6 CNN/ViT families + Classical CV",
      chartTitle: "LEAF -> ROOT TRANSFER & ROOT MACRO-F1 (HIGHER WINS)",
      bars: [
        { label: "Root Best: MobileViT-S (FP32 ONNX)", val: "0.6977", pct: 93, emp: true },
        { label: "Transfer: Ugandan Leaf Init (MobileNetV3)", val: "0.5878", pct: 78, emp: true },
        { label: "Transfer: Generic ImageNet-1K Init", val: "0.5546", pct: 74, emp: false },
        { label: "Transfer: Random Scratch Init", val: "0.3408", pct: 45, emp: false },
      ],
      chartFooter: "Weakly-supervised Grad-CAM hits 55.0% Pointing-Game & 4.13x necrosis saliency.",
      limits: [
        "Leaf focus blur (r=2.0) drops MobileNetV3 F1 from 0.6728 to 0.1433 -> reject blurry captures.",
        "On 156 test roots, stacking ensemble (0.6697) slightly trails single MobileViT-S (0.6977).",
        "INT8 quantization degrades depthwise CNN & ViT layers -> ship FP32 ONNX. Not agronomic advice.",
      ],
      splitTag: "PHASH GROUPED 70 / 15 / 15 SPLIT",
    }),
  },
];

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1200, height: 630 },
  deviceScaleFactor: 1,
});

for (const item of PAGES) {
  await page.setContent(item.html, { waitUntil: "load" });
  await page.evaluate(() => document.fonts.ready);
  const outPath = path.join(OG_DIR, `${item.slug}.png`);
  await page.screenshot({ path: outPath, type: "png" });
  if (item.slug === "home") {
    fs.copyFileSync(outPath, path.join(PUBLIC_DIR, "og-image.png"));
  }
  const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
  console.log(`[OK] public/og/${item.slug}.png (${kb} KB)`);
}

await browser.close();
console.log(`[DONE] Generated ${PAGES.length} route-specific 1200x630 OG cards.`);
