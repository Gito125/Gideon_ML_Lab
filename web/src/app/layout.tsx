import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://gideon-ml-lab.vercel.app"),
  title: {
    default: "Gideon ML Lab - You vs Model vs Reality",
    template: "%s | Gideon ML Lab",
  },
  description:
    "Play against Gideon's five trained machine learning models (Premier League forecasting, cardiovascular risk screening, e-commerce product ranking, East African food price forecasting, and cassava disease vision diagnostics), then inspect splits, baselines, calibration, and limits.",
  authors: [{ name: "Gideon", url: "https://iamgideon.dev" }],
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
