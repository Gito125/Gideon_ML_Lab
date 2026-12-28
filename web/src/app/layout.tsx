import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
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
    type: "website",
    siteName: "Gideon ML Lab",
  },
  twitter: {
    card: "summary",
    title: "Gideon ML Lab - You vs Model vs Reality",
    description:
      "Play against Gideon's ML models on real held-out test cases, then inspect splits, baselines, calibration, and limits.",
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
