import os from "node:os";
import type { NextConfig } from "next";

function collectAllowedDevOrigins(): string[] {
  const hosts = new Set<string>(["127.0.0.1", "*.local"]);
  if (process.env.LAB_LAN_HOST?.trim()) {
    hosts.add(process.env.LAB_LAN_HOST.trim());
  }
  try {
    const hn = os.hostname()?.trim();
    if (hn) hosts.add(hn);
  } catch {
    // ignore hostname lookup errors in restricted sandboxes
  }
  try {
    const nets = os.networkInterfaces();
    for (const entries of Object.values(nets)) {
      for (const entry of entries ?? []) {
        if (entry.family === "IPv4" && entry.address) {
          hosts.add(entry.address);
        }
      }
    }
  } catch {
    // ignore interface enumeration errors
  }
  return Array.from(hosts);
}

const nextConfig: NextConfig = {
  output: "export",
  allowedDevOrigins: collectAllowedDevOrigins(),
  images: {
    unoptimized: true,
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
