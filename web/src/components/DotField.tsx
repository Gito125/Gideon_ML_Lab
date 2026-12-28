"use client";

import { allocateDots } from "../lib/scoring";

export interface DotSegment {
  key: string;
  label: string;
  prob: number;
  token: "home" | "draw" | "away" | "item-d" | "hollow-muted";
}

interface DotFieldProps {
  segments: readonly DotSegment[];
  hollow?: boolean;
  caption?: string;
  compact?: boolean;
}

const DOT_STYLES: Record<DotSegment["token"], string> = {
  home: "bg-home border border-home",
  // Contrast rule (DESIGN.md §1): draw (2.8:1) and away (2.4:1) always carry a 1px ink outline
  draw: "bg-draw border border-ink",
  away: "bg-away border border-ink",
  "item-d": "bg-item-d border border-ink",
  "hollow-muted": "bg-transparent border border-ink-muted",
};

const SWATCH_STYLES: Record<DotSegment["token"], string> = {
  home: "bg-home border border-ink",
  draw: "bg-draw border border-ink",
  away: "bg-away border border-ink",
  "item-d": "bg-item-d border border-ink",
  "hollow-muted": "bg-transparent border border-ink-muted",
};

export function DotField({ segments, hollow = false, caption, compact = false }: DotFieldProps) {
  const counts = hollow
    ? [100]
    : allocateDots(
        segments.map((s) => s.prob),
        100
      );

  const dots: Array<{ idx: number; className: string }> = [];
  if (hollow) {
    for (let i = 0; i < 100; i++) {
      dots.push({ idx: i, className: "bg-transparent border border-ink-muted" });
    }
  } else {
    let cursor = 0;
    segments.forEach((seg, sIdx) => {
      const n = counts[sIdx] ?? 0;
      for (let k = 0; k < n; k++) {
        dots.push({ idx: cursor++, className: DOT_STYLES[seg.token] });
      }
    });
  }

  return (
    <div className="space-y-2">
      {caption && <p className="type-label-sm text-ink-muted">{caption}</p>}
      <div
        className={`grid grid-cols-10 ${
          compact ? "gap-1 w-[116px] md:w-[136px]" : "gap-1.5 max-w-[236px]"
        }`}
        role="img"
        aria-label={
          hollow
            ? "100 sealed dots"
            : segments
                .map((s, i) => `${s.label} ${counts[i]} of 100`)
                .join(", ")
        }
      >
        {dots.map((d) => (
          <span
            key={d.idx}
            className={`dot-round block ${
              compact ? "w-2 h-2 md:w-2.5 md:h-2.5" : "w-4 h-4"
            } ${d.className}`}
          />
        ))}
      </div>

      {!hollow && (
        <div className="flex flex-wrap gap-x-4 gap-y-1 pt-1">
          {segments.map((seg, idx) => (
            <div key={seg.key} className="inline-flex items-center gap-1.5 text-ink">
              <span
                aria-hidden="true"
                className={`inline-block w-2.5 h-2.5 shrink-0 ${SWATCH_STYLES[seg.token]}`}
              />
              <span className="type-label-md">
                {seg.label} {counts[idx]}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
