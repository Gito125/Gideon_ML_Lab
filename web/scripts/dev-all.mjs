#!/usr/bin/env node
/**
 * Unified Local + LAN Dev Launcher for Gideon ML Lab (`pnpm dev:all`).
 *
 * Defaults: WEB_PORT=3000, API_PORT=8000.
 * Example:  WEB_PORT=3000 API_PORT=8000 pnpm dev:all
 *
 * 1. Detects active LAN IPv4 route so phones/laptops on the same Wi-Fi can connect.
 * 2. Boots FastAPI (`0.0.0.0:API_PORT`) first and verifies local + LAN `/health` and CORS.
 * 3. Boots Next.js (`0.0.0.0:WEB_PORT`) wired dynamically to `API_PORT`.
 * 4. Tears down entire process groups cleanly on Ctrl+C, Ctrl+Z, SIGTERM, or crash,
 *    verifying both ports are released before exiting.
 */

import os from "node:os";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webDir, "..");
const apiDir = path.join(repoRoot, "api");

const rawArgs = process.argv.slice(2);
if (rawArgs.includes("--help") || rawArgs.includes("-h")) {
  process.stdout.write(
    [
      "Gideon ML Lab - Unified Local & LAN Dev Launcher",
      "",
      "Usage:",
      "  WEB_PORT=3000 API_PORT=8000 pnpm dev:all",
      "  pnpm dev:all",
      "",
      "Environment variables:",
      "  WEB_PORT      Next.js dev server port (default: 3000)",
      "  API_PORT      FastAPI model server port (default: 8000)",
      "  LAB_LAN_HOST  Override detected LAN IPv4/hostname",
      "  NO_COLOR      Disable ANSI terminal colors",
      "",
    ].join("\n")
  );
  process.exit(0);
}

function parsePort(rawValue, fallback, envName) {
  const port = Number(rawValue || fallback);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    process.stderr.write(
      `[ERR] Invalid ${envName}="${rawValue}". Expected an integer between 1 and 65535.\n`
    );
    process.exit(1);
  }
  return port;
}

const API_BIND_HOST = "0.0.0.0";
const API_LOCAL_HOST = "127.0.0.1";
const API_PORT = parsePort(process.env.API_PORT, 8000, "API_PORT");
const WEB_PORT = parsePort(process.env.WEB_PORT, 3000, "WEB_PORT");

if (API_PORT === WEB_PORT) {
  process.stderr.write(`[ERR] API_PORT and WEB_PORT cannot both be ${API_PORT}.\n`);
  process.exit(1);
}

const HEALTH_TIMEOUT_MS = 35_000;
const HEALTH_POLL_MS = 250;
const IGNORED_INTERFACE = /^(?:lo|docker|br-|veth|virbr|tun|tap|tailscale|wg)/i;

function isUsableIpv4(address) {
  return (
    /^\d{1,3}(?:\.\d{1,3}){3}$/.test(address) &&
    !address.startsWith("127.") &&
    !address.startsWith("169.254.")
  );
}

function detectLanAddress() {
  try {
    const route = execFileSync("ip", ["-4", "route", "get", "1.1.1.1"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });
    const routeAddress = route.match(/\bsrc\s+(\d{1,3}(?:\.\d{1,3}){3})/i)?.[1];
    const routeInterface = route.match(/\bdev\s+(\S+)/i)?.[1];
    if (
      routeAddress &&
      isUsableIpv4(routeAddress) &&
      !IGNORED_INTERFACE.test(routeInterface || "")
    ) {
      return routeAddress;
    }
  } catch {
    // Fall back to active network interfaces when offline or without `ip`.
  }

  let interfaces;
  try {
    interfaces = os.networkInterfaces();
  } catch {
    return "127.0.0.1";
  }
  const candidates = Object.entries(interfaces)
    .filter(([name]) => !IGNORED_INTERFACE.test(name))
    .flatMap(([, addresses]) => addresses || [])
    .filter((entry) => entry.family === "IPv4" && !entry.internal && isUsableIpv4(entry.address));
  return (
    candidates.find((entry) => entry.address.startsWith("192.168."))?.address ||
    candidates.find((entry) => entry.address.startsWith("10."))?.address ||
    candidates.find((entry) => /^172\.(?:1[6-9]|2\d|3[01])\./.test(entry.address))?.address ||
    candidates[0]?.address ||
    "127.0.0.1"
  );
}

const LAN_HOST = process.env.LAB_LAN_HOST?.trim() || detectLanAddress();
const API_LOCAL_URL = `http://${API_LOCAL_HOST}:${API_PORT}`;
const API_PUBLIC_URL = `http://${LAN_HOST}:${API_PORT}`;
const HEALTH_URL = `${API_LOCAL_URL}/health`;
const NETWORK_HEALTH_URL = `${API_PUBLIC_URL}/health`;
const WEB_LOCAL_URL = `http://localhost:${WEB_PORT}`;
const WEB_URL = `http://${LAN_HOST}:${WEB_PORT}`;

const isWin = process.platform === "win32";
const uvicornBin = isWin
  ? path.join(apiDir, ".venv", "Scripts", "uvicorn.exe")
  : path.join(apiDir, ".venv", "bin", "uvicorn");

const useColor = Boolean(
  process.stdout.isTTY && !process.env.NO_COLOR && process.env.TERM !== "dumb"
);
const ansi = {
  reset: "\u001b[0m",
  bold: "\u001b[1m",
  dim: "\u001b[2m",
  cyan: "\u001b[36m",
  blue: "\u001b[34m",
  magenta: "\u001b[35m",
  green: "\u001b[32m",
  yellow: "\u001b[33m",
  red: "\u001b[31m",
};

function style(value, ...codes) {
  if (!useColor) return value;
  return `${codes.map((code) => ansi[code]).join("")}${value}${ansi.reset}`;
}

function timestamp() {
  return new Date().toTimeString().slice(0, 8);
}

function log(tag, message) {
  const colors = { lab: "cyan", api: "blue", web: "magenta", ready: "green", warn: "yellow" };
  const labels = { lab: "SYS", api: "API", web: "WEB", ready: " OK", warn: "WRN" };
  const ts = style(timestamp(), "dim");
  const badge = style(`[${labels[tag] || tag.toUpperCase()}]`, "bold", colors[tag] || "cyan");
  process.stdout.write(`${ts} ${badge} ${message}\n`);
}

function logErr(tag, message) {
  const ts = style(timestamp(), "dim");
  const badge = style(`[${tag.toUpperCase()}]`, "bold", "red");
  process.stderr.write(`${ts} ${badge} ${message}\n`);
}

function pipePrefixed(stream, tag, isError = false) {
  if (!stream) return;
  const rl = readline.createInterface({ input: stream });
  rl.on("line", (line) => {
    if (!line.trim()) return;
    const prefix = style(`         ${tag.toUpperCase()} |`, "dim", tag === "api" ? "blue" : "magenta");
    const output = `${prefix} ${line}\n`;
    if (isError) process.stderr.write(output);
    else process.stdout.write(output);
  });
}

function fetchStatusAndJson(url) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: 1500 }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (chunk) => {
        if (body.length < 16_384) body += chunk;
      });
      res.on("end", () => {
        let json = null;
        try {
          json = JSON.parse(body);
        } catch {
          // non-JSON response (e.g. HTML from Next.js)
        }
        resolve({ ok: res.statusCode === 200, status: res.statusCode ?? 0, json });
      });
    });
    req.on("error", () => resolve({ ok: false, status: 0, json: null }));
    req.on("timeout", () => {
      req.destroy();
      resolve({ ok: false, status: 0, json: null });
    });
  });
}

async function checkEndpoint(url) {
  const res = await fetchStatusAndJson(url);
  return res.ok;
}

function isPortOpen(host, port) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    socket.once("connect", () => {
      socket.destroy();
      resolve(true);
    });
    socket.once("error", () => resolve(false));
    socket.setTimeout(400, () => {
      socket.destroy();
      resolve(false);
    });
  });
}

async function isAnyHostPortOpen(port) {
  if (await isPortOpen("127.0.0.1", port)) return true;
  if (LAN_HOST !== "127.0.0.1" && (await isPortOpen(LAN_HOST, port))) return true;
  return false;
}

function describePortOwner(port) {
  if (isWin) return null;
  try {
    const out = execFileSync("ss", ["-lptn", `sport = :${port}`], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });
    const procMatch = out.match(/users:\(\("([^"]+)",pid=(\d+)/);
    if (procMatch) {
      return `${procMatch[1]} (PID ${procMatch[2]})`;
    }
  } catch {
    // `ss` unavailable or restricted; skip owner hint.
  }
  return null;
}

function allowsBrowserOrigin(originUrl) {
  return new Promise((resolve) => {
    const req = http.request(
      NETWORK_HEALTH_URL,
      {
        method: "OPTIONS",
        timeout: 1500,
        headers: {
          Origin: originUrl,
          "Access-Control-Request-Method": "GET",
        },
      },
      (res) => {
        res.resume();
        const allowed = res.headers["access-control-allow-origin"];
        resolve(res.statusCode === 200 && (allowed === originUrl || allowed === "*"));
      }
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
    req.end();
  });
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function printPanel(title, rows, borderColor = "cyan") {
  const maxVisible = Math.max(
    title.length,
    ...rows.map(([label, value]) => `${label.padEnd(7)} ${value}`.length)
  );
  const width = Math.max(58, maxVisible + 4);
  const line = "─".repeat(width);
  const content = (value, visible = value) =>
    `${style("│", borderColor)} ${value}${" ".repeat(Math.max(0, width - 2 - visible.length))} ${style("│", borderColor)}`;
  const row = (label, value) => {
    const prefix = `${label.padEnd(7)} `;
    const visible = `${prefix}${value}`;
    return content(`${style(prefix, "bold")}${value}`, visible);
  };
  process.stdout.write(`\n${style(`╭${line}╮`, borderColor)}\n`);
  process.stdout.write(`${content(style(title, "bold", borderColor), title)}\n`);
  process.stdout.write(`${style(`├${line}┤`, borderColor)}\n`);
  for (const [label, value] of rows) process.stdout.write(`${row(label, value)}\n`);
  process.stdout.write(`${style(`╰${line}╯`, borderColor)}\n\n`);
}

function killTree(child, signal = "SIGTERM") {
  if (!child || child.exitCode !== null || child.killed) return;
  try {
    if (!isWin && child.pid) {
      process.kill(-child.pid, signal);
    } else {
      child.kill(signal);
    }
  } catch {
    // Process already exited.
  }
}

async function main() {
  printPanel("GIDEON ML LAB - UNIFIED DEV LAUNCHER", [
    ["LOCAL", WEB_LOCAL_URL],
    ["LAN", WEB_URL],
    ["API", API_PUBLIC_URL],
  ]);

  if (LAN_HOST === "127.0.0.1") {
    log("warn", "No active LAN IPv4 route found; serving on localhost only");
  }

  let apiProc = null;
  let webProc = null;
  let spawnedApi = false;
  let spawnedWeb = false;
  let shuttingDown = false;

  const shutdown = async (reason, exitCode = 0) => {
    if (shuttingDown) return;
    shuttingDown = true;
    process.stdout.write("\n");
    log("lab", `Stopping services (${reason})...`);
    killTree(webProc, "SIGTERM");
    killTree(apiProc, "SIGTERM");

    const releaseDeadline = Date.now() + 2500;
    while (Date.now() < releaseDeadline) {
      const webBusy = spawnedWeb && (await isAnyHostPortOpen(WEB_PORT));
      const apiBusy = spawnedApi && (await isAnyHostPortOpen(API_PORT));
      if (!webBusy && !apiBusy) break;
      await sleep(150);
    }

    killTree(webProc, "SIGKILL");
    killTree(apiProc, "SIGKILL");
    log("ready", "Clean shutdown complete");
    process.exit(exitCode);
  };

  process.on("SIGINT", () => void shutdown("SIGINT", 0));
  process.on("SIGTERM", () => void shutdown("SIGTERM", 0));
  process.on("SIGHUP", () => void shutdown("SIGHUP", 0));
  process.on("SIGTSTP", () => {
    // Resume parent pnpm process group so Ctrl+Z cleanly tears down children instead of orphaning them.
    try {
      process.kill(process.ppid, "SIGCONT");
    } catch {
      // Parent may already have exited.
    }
    void shutdown("SIGTSTP", 0);
  });
  process.on("uncaughtException", (err) => {
    logErr("sys", `Uncaught error: ${err?.message || err}`);
    void shutdown("uncaughtException", 1);
  });
  process.on("unhandledRejection", (reason) => {
    logErr("sys", `Unhandled rejection: ${reason}`);
    void shutdown("unhandledRejection", 1);
  });

  // Check WEB_PORT availability first & clear stale Next.js dev lock if no server is running
  if (await isAnyHostPortOpen(WEB_PORT)) {
    const owner = describePortOwner(WEB_PORT);
    logErr(
      "web",
      `Port ${WEB_PORT} is already in use${owner ? ` by ${owner}` : ""}.`
    );
    logErr(
      "web",
      `Stop that process or pick free ports, e.g.: WEB_PORT=${WEB_PORT + 1} API_PORT=${API_PORT + 1} pnpm dev:all`
    );
    process.exit(1);
  }

  const nextDevLock = path.join(webDir, ".next", "dev", "lock");
  if (fs.existsSync(nextDevLock)) {
    try {
      fs.unlinkSync(nextDevLock);
      log("warn", "Cleared stale .next/dev/lock from a previous interrupted run");
    } catch {
      // Leave lock untouched if actively held.
    }
  }

  const sharedEnv = {
    ...process.env,
    LAB_LAN_HOST: LAN_HOST,
  };

  // 1. Start FastAPI first (or reuse an already-healthy LAN-capable instance)
  let modelNames = [];
  const initialHealth = await fetchStatusAndJson(HEALTH_URL);
  if (initialHealth.ok && initialHealth.json?.status === "ok") {
    const lanOk =
      (await checkEndpoint(NETWORK_HEALTH_URL)) && (await allowsBrowserOrigin(WEB_URL));
    if (!lanOk) {
      const owner = describePortOwner(API_PORT);
      logErr(
        "api",
        `Port ${API_PORT} is running an API${owner ? ` (${owner})` : ""} without LAN CORS for ${WEB_URL}.`
      );
      logErr("api", `Stop that server and re-run: WEB_PORT=${WEB_PORT} API_PORT=${API_PORT} pnpm dev:all`);
      process.exit(1);
    }
    modelNames = Object.keys(initialHealth.json.models || {});
    log("api", `Reusing healthy FastAPI server at ${API_PUBLIC_URL}`);
  } else {
    if (await isAnyHostPortOpen(API_PORT)) {
      const owner = describePortOwner(API_PORT);
      logErr(
        "api",
        `Port ${API_PORT} is occupied by another service${owner ? ` (${owner})` : ""}.`
      );
      logErr(
        "api",
        `Stop it or choose another port: WEB_PORT=${WEB_PORT} API_PORT=${API_PORT + 1} pnpm dev:all`
      );
      process.exit(1);
    }
    if (!fs.existsSync(uvicornBin)) {
      logErr("api", `Missing uvicorn at ${uvicornBin}`);
      logErr("api", "Install the API environment first: cd ../api && uv sync");
      process.exit(1);
    }

    log("api", `Starting FastAPI on ${API_BIND_HOST}:${API_PORT}...`);
    apiProc = spawn(
      uvicornBin,
      ["serve.main:app", "--app-dir", apiDir, "--host", API_BIND_HOST, "--port", String(API_PORT)],
      {
        cwd: repoRoot,
        detached: !isWin,
        stdio: ["ignore", "pipe", "pipe"],
        env: sharedEnv,
      }
    );
    spawnedApi = true;
    pipePrefixed(apiProc.stdout, "api", false);
    pipePrefixed(apiProc.stderr, "api", true);

    let apiExitedEarly = false;
    apiProc.on("exit", (code) => {
      apiExitedEarly = true;
      if (!shuttingDown) {
        logErr("api", `FastAPI exited unexpectedly with code ${code ?? "null"}`);
        void shutdown("api-exit", code || 1);
      }
    });

    const deadline = Date.now() + HEALTH_TIMEOUT_MS;
    let healthy = false;
    while (Date.now() < deadline && !apiExitedEarly) {
      const h = await fetchStatusAndJson(HEALTH_URL);
      if (
        h.ok &&
        h.json?.status === "ok" &&
        (await checkEndpoint(NETWORK_HEALTH_URL)) &&
        (await allowsBrowserOrigin(WEB_URL))
      ) {
        modelNames = Object.keys(h.json.models || {});
        healthy = true;
        break;
      }
      await sleep(HEALTH_POLL_MS);
    }

    if (!healthy) {
      logErr(
        "api",
        `Timed out waiting for ${NETWORK_HEALTH_URL} after ${HEALTH_TIMEOUT_MS / 1000}s`
      );
      await shutdown("api-timeout", 1);
      return;
    }
  }
  log(
    "ready",
    `API healthy (${modelNames.length > 0 ? `${modelNames.length} workers registered: ${modelNames.join(", ")}` : API_PUBLIC_URL})`
  );

  // 2. Start Next.js dev server wired dynamically to API_PORT
  log("web", `Starting Next.js dev server on 0.0.0.0:${WEB_PORT}...`);
  const pnpmCmd = isWin ? "pnpm.cmd" : "pnpm";
  webProc = spawn(
    pnpmCmd,
    ["exec", "next", "dev", "--hostname", "0.0.0.0", "--port", String(WEB_PORT), ...rawArgs],
    {
      cwd: webDir,
      detached: !isWin,
      stdio: ["inherit", "pipe", "pipe"],
      env: {
        ...sharedEnv,
        NEXT_PUBLIC_API_URL: "",
        NEXT_PUBLIC_API_PORT: String(API_PORT),
      },
    }
  );
  spawnedWeb = true;
  pipePrefixed(webProc.stdout, "web", false);
  pipePrefixed(webProc.stderr, "web", true);

  let webExitedEarly = false;
  webProc.on("exit", (code) => {
    webExitedEarly = true;
    if (!shuttingDown) {
      log("web", `Next.js exited with code ${code ?? 0}`);
      void shutdown("web-exit", code ?? 0);
    }
  });

  const webDeadline = Date.now() + HEALTH_TIMEOUT_MS;
  let webReady = false;
  while (Date.now() < webDeadline && !webExitedEarly) {
    if ((await checkEndpoint(`http://127.0.0.1:${WEB_PORT}`)) && (await checkEndpoint(WEB_URL))) {
      webReady = true;
      break;
    }
    await sleep(HEALTH_POLL_MS);
  }

  if (!webReady) {
    logErr("web", `Timed out waiting for ${WEB_URL} after ${HEALTH_TIMEOUT_MS / 1000}s`);
    await shutdown("web-timeout", 1);
    return;
  }

  printPanel(
    "SERVICES READY",
    [
      ["LOCAL", WEB_LOCAL_URL],
      ["LAN", WEB_URL],
      ["API", `${API_PUBLIC_URL}/health`],
      ["MODELS", modelNames.length ? `${modelNames.length}/5 ready (${modelNames.join(", ")})` : "ready"],
      ["STOP", "Press Ctrl+C (Ctrl+Z also cleans up)"],
    ],
    "green"
  );
}

void main();
