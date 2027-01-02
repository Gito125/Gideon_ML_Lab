import type { Metadata } from "next";

const SITE_URL = "https://gideon-ml-lab.vercel.app";

export interface PageSeoInput {
  title: string;
  description: string;
  path: string;
  ogSlug: string;
}

export function buildPageMetadata({
  title,
  description,
  path,
  ogSlug,
}: PageSeoInput): Metadata {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const canonicalUrl = `${SITE_URL}${cleanPath}`;
  const ogImageUrl = `${SITE_URL}/og/${ogSlug}.png`;
  const fullTitle =
    cleanPath === "/" ? "Gideon ML Lab - You vs Model vs Reality" : `${title} | Gideon ML Lab`;

  return {
    title: cleanPath === "/" ? { absolute: fullTitle } : title,
    description,
    alternates: {
      canonical: canonicalUrl,
    },
    openGraph: {
      title: fullTitle,
      description,
      url: canonicalUrl,
      type: "website",
      siteName: "Gideon ML Lab",
      images: [
        {
          url: ogImageUrl,
          secureUrl: ogImageUrl,
          type: "image/png",
          width: 1200,
          height: 630,
          alt: fullTitle,
        },
      ],
    },
    twitter: {
      card: "summary_large_image",
      title: fullTitle,
      description,
      images: [ogImageUrl],
    },
  };
}
