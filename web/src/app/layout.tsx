import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Gideon ML Lab",
  description:
    "Play against Gideon's machine learning models, then check the splits, baselines, calibration and weak spots.",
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
