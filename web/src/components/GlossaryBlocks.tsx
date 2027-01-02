import Link from "next/link";
import { PROJECT_GLOSSARIES, type GlossaryProjectKey } from "../lib/glossary";

export function SimulateQuickGuide({ project }: { project: GlossaryProjectKey }) {
  const data = PROJECT_GLOSSARIES[project];

  return (
    <details className="border border-ink bg-paper p-3">
      <summary className="type-label-md text-ink cursor-pointer min-h-[44px] flex items-center justify-between gap-2">
        <span>What do these controls and terms mean? (Plain-English guide)</span>
        <span className="type-label-sm text-ink-muted shrink-0">Tap to open</span>
      </summary>
      <div className="pt-3 mt-2 border-t border-ink/40 space-y-3">
        <p className="text-ink">{data.quickSummary}</p>
        <dl className="border border-ink divide-y divide-ink/40">
          {data.terms.map((item) => (
            <div
              key={item.plainLabel}
              className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-1.5 p-2.5"
            >
              <dt className="type-label-sm text-ink">
                <strong>{item.plainLabel}</strong>
              </dt>
              <dd className="text-ink-muted">{item.shortHint}</dd>
            </div>
          ))}
        </dl>
        <div>
          <Link
            href={data.docHref}
            className="min-h-[44px] px-4 bg-paper text-ink border border-ink type-label-sm inline-flex items-center hover:bg-ink/10"
          >
            Read full explanations &amp; how scores work in Documentation -&gt;
          </Link>
        </div>
      </div>
    </details>
  );
}

export function DocumentationGlossary({ project }: { project: GlossaryProjectKey }) {
  const data = PROJECT_GLOSSARIES[project];

  return (
    <section
      id="key-terms"
      className="space-y-3 border-t border-ink pt-4 scroll-mt-4"
      aria-label="Key terms explained"
    >
      <div>
        <h2 className="type-label-lg text-ink">Key terms &amp; how to read this file</h2>
        <p className="text-ink-muted">
          Plain-English definitions of the controls in Simulate and the metrics shown in the charts
          below.
        </p>
      </div>
      <dl className="border border-ink divide-y divide-ink bg-paper">
        {data.terms.map((item) => (
          <div
            key={item.plainLabel}
            className="grid grid-cols-1 md:grid-cols-[240px_1fr] gap-2 p-3"
          >
            <dt className="space-y-0.5">
              <span className="type-label-md text-ink block">{item.plainLabel}</span>
              <span className="type-label-sm text-ink-muted block">{item.technicalTerm}</span>
            </dt>
            <dd className="text-ink">{item.detail}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
