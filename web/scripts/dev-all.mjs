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

const API_BIND_HOST = "0.0.0.0";
const API_LOCAL_HOST = "127.0.0.1";
const API_PORT = Number(process.env.API_PORT || "8000");
const WEB_PORT = Number(process.env.WEB_PORT || "3000");
const HEALTH_TIMEOUT_MS = 30_000;
const HEALTH_POLL_MS = 300;
const IGNORED_INTERFACE = /^(?:lo|docker|br-|veth|virbr|tun|tap|tailscale|wg)/i;

function isUsableIpv4(address) {
  return /^\d{1,3}(?:\.\d{1,3}){3}$/.test(address) && !address.startsWith("127.") && !address.startsWith("169.254.");
}

function detectLanAddress() {
  try {
    const route = execFileSync("ip", ["-4", "route", "get", "1.1.1.1"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });
    const routeAddress = route.match(/\bsrc\s+(\d{1,3}(?:\.\d{1,3}){3})/i)?.[1];
    const routeInterface = route.match(/\bdev\s+(\S+)/i)?.[1];
    if (routeAddress && isUsableIpv4(routeAddress) && !IGNORED_INTERFACE.test(routeInterface || "")) {
      return routeAddress;
    }
  } catch {
    // Use an active interface if the platform has no `ip` command or no default route.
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
  return candidates.find((entry) => entry.address.startsWith("192.168."))?.address
    || candidates.find((entry) => entry.address.startsWith("10."))?.address
    || candidates.find((entry) => /^172\.(?:1[6-9]|2\d|3[01])\./.test(entry.address))?.address
    || candidates[0]?.address
    || "127.0.0.1";
}

const LAN_HOST = process.env.LAB_LAN_HOST || detectLanAddress();
const API_LOCAL_URL = `http://${API_LOCAL_HOST}:${API_PORT}`;
const API_PUBLIC_URL = `http://${LAN_HOST}:${API_PORT}`;
const HEALTH_URL = `${API_LOCAL_URL}/health`;
const NETWORK_HEALTH_URL = `${API_PUBLIC_URL}/health`;
const WEB_URL = `http://${LAN_HOST}:${WEB_PORT}`;

const isWin = process.platform === "win32";
const uvicornBin = isWin
  ? path.join(apiDir, ".venv", "Scripts", "uvicorn.exe")
  : path.join(apiDir, ".venv", "bin", "uvicorn");

const useColor = Boolean(process.stdout.isTTY && !process.env.NO_COLOR && process.env.TERM !== "dumb");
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

function log(tag, message) {
  const colors = { lab: "cyan", api: "blue", web: "magenta", ready: "green", warn: "yellow" };
  const labels = { lab: "SYS", api: "API", web: "WEB", ready: " OK", warn: "WARN" };
  const label = `[${labels[tag] || tag.toUpperCase()}]`;
  process.stdout.write(`${style(label, "bold", colors[tag] || "cyan")} ${message}\n`);
}

function logErr(tag, message) {
  const label = `[${tag.toUpperCase()}]`;
  process.stderr.write(`${style(label, "bold", "red")} ${message}\n`);
}

function pipePrefixed(stream, tag, isError = false) {
  if (!stream) return;
  const rl = readline.createInterface({ input: stream });
  rl.on("line", (line) => {
    const label = style(`  ${tag.toUpperCase()} │`, "dim", tag === "api" ? "blue" : "magenta");
    const output = `${label} ${line}\n`;
    if (isError) process.stderr.write(output);
    else process.stdout.write(output);
  });
}

function checkEndpoint(url) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: 1500 }, (res) => {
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

function isPortOpen(host, port) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    socket.once("connect", () => {
      socket.destroy();
      resolve(true);
    });
    socket.once("error", () => resolve(false));
    socket.setTimeout(500, () => {
      socket.destroy();
      resolve(false);
    });
  });
}

function allowsBrowserOrigin() {
  return new Promise((resolve) => {
    const req = http.request(NETWORK_HEALTH_URL, {
      method: "OPTIONS",
      timeout: 1500,
      headers: {
        Origin: WEB_URL,
        "Access-Control-Request-Method": "GET",
      },
    }, (res) => {
      res.resume();
      resolve(res.statusCode === 200 && res.headers["access-control-allow-origin"] === WEB_URL);
    });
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

function printWelcome() {
  printPanel("GIDEON ML LAB · NETWORK DEV", [
    ["API", API_PUBLIC_URL],
    ["WEB", WEB_URL],
  ]);
}

function printPanel(title, rows) {
  const width = 54;
  const line = `─`.repeat(width);
  const content = (value, visible = value) => `│ ${value}${" ".repeat(Math.max(0, width - 4 - visible.length))} │`;
  const row = (label, value) => {
    const prefix = `${label.padEnd(5)} `;
    const visible = `${prefix}${value}`;
    return content(`${style(prefix, "bold")}${value}`, visible);
  };
  process.stdout.write(`\n${style(`╭${line}╮`, "cyan")}\n`);
  process.stdout.write(`${content(style(title, "bold", "cyan"), title)}\n`);
  process.stdout.write(`${style(`├${line}┤`, "cyan")}\n`);
  for (const [label, value] of rows) process.stdout.write(`${row(label, value)}\n`);
  process.stdout.write(`${style(`╰${line}╯`, "cyan")}\n`);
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
  printWelcome();
  log("lab", "Preparing local services");
  if (LAN_HOST === "127.0.0.1") {
    log("warn", "No LAN IPv4 address found; this run will only be reachable from this computer");
  }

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
  process.on("SIGTSTP", () => {
    // Ctrl+Z normally suspends pnpm and leaves detached server children alive.
    // Resume pnpm so it can exit after this launcher shuts its children down.
    try {
      process.kill(process.ppid, "SIGCONT");
    } catch {
      // The package manager may already have exited.
    }
    void shutdown("SIGTSTP", 0);
  });

  const webPortInUse = await isPortOpen("127.0.0.1", WEB_PORT);
  if (webPortInUse) {
    logErr("web", `Port ${WEB_PORT} is already serving a response. Stop that process or choose another port:`);
    logErr("web", `WEB_PORT=3001 pnpm dev:all`);
    process.exit(1);
  }

  // 1. Start FastAPI first (or reuse an already-healthy local instance)
  const alreadyHealthy = await checkEndpoint(HEALTH_URL);
  if (alreadyHealthy) {
    if (!(await checkEndpoint(NETWORK_HEALTH_URL)) || !(await allowsBrowserOrigin())) {
      logErr("api", `The server already using port ${API_PORT} is not configured for this LAN route`);
      logErr("api", `Stop that server or choose another port: API_PORT=8001 pnpm dev:all`);
      process.exit(1);
    }
    log("api", `Reusing healthy API at ${API_PUBLIC_URL}`);
  } else {
    if (!fs.existsSync(uvicornBin)) {
      logErr("api", `Missing uvicorn at ${uvicornBin}`);
      logErr("api", "Run: cd ../api && uv sync");
      process.exit(1);
    }

    log("api", `Starting FastAPI on all interfaces; network URL ${API_PUBLIC_URL}`);
    apiProc = spawn(
      uvicornBin,
      ["serve.main:app", "--app-dir", apiDir, "--host", API_BIND_HOST, "--port", String(API_PORT)],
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
      if (
        await checkEndpoint(HEALTH_URL)
        && await checkEndpoint(NETWORK_HEALTH_URL)
        && await allowsBrowserOrigin()
      ) {
        healthy = true;
        break;
      }
      await sleep(HEALTH_POLL_MS);
    }

    if (!healthy) {
      logErr("api", `Timed out waiting for ${NETWORK_HEALTH_URL} after ${HEALTH_TIMEOUT_MS / 1000}s`);
      await shutdown("api-timeout", 1);
      return;
    }
  }
  log("ready", `API ready at ${API_PUBLIC_URL}`);

  // 2. Start Next.js dev server wired to the live local API
  log("web", "Starting Next.js dev server");
  const pnpmCmd = isWin ? "pnpm.cmd" : "pnpm";
  const extraNextArgs = process.argv.slice(2);
  webProc = spawn(pnpmCmd, [
    "exec", "next", "dev",
    "--hostname", "0.0.0.0",
    "--port", String(WEB_PORT),
    ...extraNextArgs,
  ], {
    cwd: webDir,
    detached: !isWin,
    stdio: ["inherit", "pipe", "pipe"],
    env: {
      ...process.env,
      NEXT_PUBLIC_API_URL: "",
      NEXT_PUBLIC_API_PORT: String(API_PORT),
    },
  });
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
    if (await checkEndpoint(WEB_URL)) {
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

  printPanel("SERVICES READY", [
    ["WEB", WEB_URL],
    ["API", API_PUBLIC_URL],
    ["STOP", "Press Ctrl+C"],
  ]);
}

void main();
