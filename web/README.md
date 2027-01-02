# Web interface (`web/`)

Interactive **Evidence File** frontend built with Next.js 16, React 19, TypeScript (strict), and Tailwind CSS (`pnpm`).

## Local & LAN live stack (`pnpm dev:all`)

Make sure the FastAPI environment is synced once (`cd ../api && uv sync`), then install web dependencies and launch both servers together:

```bash
cd web
pnpm install
WEB_PORT=3000 API_PORT=8000 pnpm dev:all
```

(`pnpm dev:all` defaults to `WEB_PORT=3000` and `API_PORT=8000`, so `pnpm dev:all` and `WEB_PORT=3000 API_PORT=8000 pnpm dev:all` behave identically.)

What `pnpm dev:all` does:
1. Detects your active LAN IPv4 address (`LAB_LAN_HOST` overrides it if needed).
2. Starts FastAPI on `0.0.0.0:8000` first, verifies local and LAN `/health` plus CORS preflight, and lists all 5 registered project workers (`football`, `health`, `shop`, `prices`, `crop`).
3. Starts Next.js on `0.0.0.0:3000` with `allowedDevOrigins` and dynamic `NEXT_PUBLIC_API_PORT` wiring so the browser reaches the live API whether you open `http://localhost:3000` on this PC or `http://<LAN_IP>:3000` from a phone or another laptop on the same network.
4. Cleans up both process trees and releases both ports on `Ctrl+C` (and `Ctrl+Z`).

If port `3000` or `8000` is busy, stop the existing process or pass another pair (for example `WEB_PORT=3001 API_PORT=8001 pnpm dev:all`). Your OS firewall must allow incoming TCP traffic on the chosen ports for other devices on Wi-Fi/LAN to connect.

## Useful scripts

```bash
pnpm dev:all        # Start FastAPI + Next.js together (local + LAN)
pnpm og:generate    # Regenerate all 16 route-specific 1200x630 OpenGraph cards in public/og/
pnpm typecheck      # Strict TypeScript check
pnpm lint           # ESLint check
pnpm test           # Vitest unit tests (scoring, Brier, MASE, dot allocation)
pnpm build          # Static production export (writes out/ + sitemap.xml)
```
