import type { ResearchBrief } from "../lib/types";

export function ResearchBriefCard({ research }: { research: ResearchBrief }) {
  return (
    <section className="border-t border-ink pt-4 space-y-3" aria-label="Research brief">
      <h2 className="type-label-lg text-ink">Research brief</h2>
      <dl className="border border-ink divide-y divide-ink bg-paper">
        <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-2 p-3">
          <dt className="type-label-sm text-ink-muted">PROBLEM</dt>
          <dd className="text-ink">{research.problem}</dd>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-2 p-3">
          <dt className="type-label-sm text-ink-muted">RESEARCH QUESTION</dt>
          <dd className="text-ink">{research.research_question}</dd>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-2 p-3">
          <dt className="type-label-sm text-ink-muted">TEST FINDING</dt>
          <dd className="text-ink">{research.test_finding}</dd>
        </div>
      </dl>
    </section>
  );
}

export function ModelLimitationsBlock({ limitations }: { limitations: string[] }) {
  return (
    <section className="space-y-2 border border-ink p-3 bg-paper" aria-label="Model limitations">
      <h2 className="type-label-lg text-ink">Model limitations</h2>
      <ul className="list-disc pl-5 space-y-1.5 text-ink">
        {limitations.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </section>
  );
}
