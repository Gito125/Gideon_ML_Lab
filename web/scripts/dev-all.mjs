import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webDir, "..");
const apiDir = path.join(repoRoot, "api");

const API_HOST = "127.0.0.1";
const API_PORT = Number(process.env.API_PORT || "8000");
const API_URL = `http://${API_HOST}:${API_PORT}`;
const HEALTH_URL = `${API_URL}/health`;
const HEALTH_TIMEOUT_MS = 30_000;
const HEALTH_POLL_MS = 300;

const isWin = process.platform === "win32";
const uvicornBin = isWin
  ? path.join(apiDir, ".venv", "Scripts", "uvicorn.exe")
  : path.join(apiDir, ".venv", "bin", "uvicorn");

function log(tag, message) {
  process.stdout.write(`[${tag}] ${message}\n`);
}

function logErr(tag, message) {
  process.stderr.write(`[${tag}] ${message}\n`);
}

function pipePrefixed(stream, tag, isError = false) {
  if (!stream) return;
  const rl = readline.createInterface({ input: stream });
  rl.on("line", (line) => {
    if (isError) logErr(tag, line);
    else log(tag, line);
  });
}

function checkHealth() {
  return new Promise((resolve) => {
    const req = http.get(HEALTH_URL, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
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
  log("lab", "Gideon ML Lab - Local Full-Stack Dev Launcher");
  log("lab", `API target: ${API_URL} | Web target: http://localhost:3000`);

  let apiProc = null;
  let webProc = null;
  let shuttingDown = false;

  const shutdown = async (reason, exitCode = 0) => {
    if (shuttingDown) return;
    shuttingDown = true;
    log("lab", `Shutting down (${reason})...`);
    killTree(webProc, "SIGTERM");
    killTree(apiProc, "SIGTERM");
    await sleep(1200);
    killTree(webProc, "SIGKILL");
    killTree(apiProc, "SIGKILL");
    process.exit(exitCode);
  };

  process.on("SIGINT", () => void shutdown("SIGINT", 0));
  process.on("SIGTERM", () => void shutdown("SIGTERM", 0));
  process.on("SIGHUP", () => void shutdown("SIGHUP", 0));

  // 1. Start FastAPI first (or reuse an already-healthy local instance)
  const alreadyHealthy = await checkHealth();
  if (alreadyHealthy) {
    log("api", `Reusing healthy FastAPI server already running at ${API_URL}`);
  } else {
    if (!fs.existsSync(uvicornBin)) {
      logErr("api", `Missing uvicorn at ${uvicornBin}`);
      logErr("api", "Run: cd ../api && uv sync");
      process.exit(1);
    }

    log("api", `Starting FastAPI server on ${API_URL}...`);
    apiProc = spawn(
      uvicornBin,
      ["serve.main:app", "--app-dir", apiDir, "--host", API_HOST, "--port", String(API_PORT)],
      {
        cwd: repoRoot,
        detached: !isWin,
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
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
      if (await checkHealth()) {
        healthy = true;
        break;
      }
      await sleep(HEALTH_POLL_MS);
    }

    if (!healthy) {
      logErr("api", `Timed out waiting for ${HEALTH_URL} after ${HEALTH_TIMEOUT_MS / 1000}s`);
      await shutdown("api-timeout", 1);
      return;
    }
    log("api", `Health check passed (${HEALTH_URL} -> 200 OK)`);
  }

  // 2. Start Next.js dev server wired to the live local API
  log("web", "Starting Next.js dev server...");
  const pnpmCmd = isWin ? "pnpm.cmd" : "pnpm";
  const extraNextArgs = process.argv.slice(2);
  webProc = spawn(pnpmCmd, ["exec", "next", "dev", ...extraNextArgs], {
    cwd: webDir,
    detached: !isWin,
    stdio: ["inherit", "pipe", "pipe"],
    env: {
      ...process.env,
      NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL || API_URL,
    },
  });
  pipePrefixed(webProc.stdout, "web", false);
  pipePrefixed(webProc.stderr, "web", true);

  webProc.on("exit", (code) => {
    if (!shuttingDown) {
      log("web", `Next.js exited with code ${code ?? 0}`);
      void shutdown("web-exit", code ?? 0);
    }
  });
}

void main();
