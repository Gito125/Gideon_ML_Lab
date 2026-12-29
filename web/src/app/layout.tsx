import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://gideon-ml-lab.vercel.app"),
  alternates: {
    canonical: "https://gideon-ml-lab.vercel.app/",
  },
  title: {
    default: "Gideon ML Lab - You vs Model vs Reality",
    template: "%s | Gideon ML Lab",
  },
  description:
    "Play against Gideon's three trained machine learning models (Premier League forecasting, cardiovascular risk screening, and e-commerce product ranking), then inspect the splits, baselines, calibration, and limits.",
  authors: [{ name: "Gideon", url: "https://iamgideon.dev" }],
  openGraph: {
    title: "Gideon ML Lab - You vs Model vs Reality",
    description:
      "Three finished ML projects as an interactive Evidence File: play against the models on held-out test cases, then audit the work.",
    url: "https://gideon-ml-lab.vercel.app/",
    type: "website",
    siteName: "Gideon ML Lab",
    images: [
      {
        url: "https://gideon-ml-lab.vercel.app/og-image.png",
        secureUrl: "https://gideon-ml-lab.vercel.app/og-image.png",
        type: "image/png",
        width: 1200,
        height: 630,
        alt: "Gideon ML Lab - You vs Model vs Reality",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Gideon ML Lab - You vs Model vs Reality",
    description:
      "Play against Gideon's ML models on real held-out test cases, then inspect splits, baselines, calibration, and limits.",
    images: ["https://gideon-ml-lab.vercel.app/og-image.png"],
  },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
