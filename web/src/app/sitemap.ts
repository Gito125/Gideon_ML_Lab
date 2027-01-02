import type { MetadataRoute } from "next";

export const dynamic = "force-static";

const BASE = "https://gideon-ml-lab.vercel.app";

export default function sitemap(): MetadataRoute.Sitemap {
  const routes = [
    "",
    "/football",
    "/football/simulate",
    "/football/documentation",
    "/health",
    "/health/simulate",
    "/health/documentation",
    "/shop",
    "/shop/simulate",
    "/shop/documentation",
    "/prices",
    "/prices/simulate",
    "/prices/documentation",
    "/crop",
    "/crop/simulate",
    "/crop/documentation",
  ];
  const now = new Date().toISOString();
  return routes.map((route) => ({
    url: `${BASE}${route || "/"}`,
    lastModified: now,
    changeFrequency: "monthly",
    priority: route === "" ? 1.0 : route.split("/").length === 2 ? 0.9 : 0.8,
  }));
}
