# Web development

From the repository root, install dependencies once and start the network-enabled local stack:

```bash
cd web
pnpm install
WEB_PORT=3001 API_PORT=8001 pnpm dev:all
```

Open the **WEB** address printed by the launcher on this computer or another device on the same network. The launcher detects the current network address at startup, and the browser uses the opened page's hostname to reach the API.

If your shell is already in `web/`, run:

```bash
WEB_PORT=3001 API_PORT=8001 pnpm dev:all
```

Stop the launcher with `Ctrl+C`. `Ctrl+Z` also shuts down its child servers. If either port is busy, stop the existing lab server or choose another pair, for example `WEB_PORT=3002 API_PORT=8002 pnpm dev:all`. The host firewall must allow incoming connections to the selected ports for other devices to connect.
