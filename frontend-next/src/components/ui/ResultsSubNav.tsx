import { Link, useLocation } from 'react-router-dom';

export function ResultsSubNav({ analysisId }: { analysisId: string }) {
  const { pathname } = useLocation();
  const base = `/results/${analysisId}`;

  const tabs = [
    { label: 'Explainability Workspace', to: base, match: pathname === base },
    { label: 'Lung Segmentation', to: `${base}/segmentation`, match: pathname.endsWith('/segmentation') },
    { label: 'Model Comparison', to: `${base}/comparison`, match: pathname.endsWith('/comparison') },
    { label: 'Experimental Severity', to: `${base}/severity`, match: pathname.endsWith('/severity') },
  ];

  return (
    <nav aria-label="Result sections" className="flex flex-wrap items-center gap-xs border-b border-outline pb-xs">
      {tabs.map((tab) => (
        <Link
          key={tab.to}
          to={tab.to}
          aria-current={tab.match ? 'page' : undefined}
          className={`px-md py-xs rounded-sm font-label text-label-md shrink-0 transition-colors duration-state-change ${
            tab.match
              ? 'bg-primary text-on-primary'
              : 'text-on-surface-variant hover:bg-surface-muted'
          }`}
        >
          {tab.label}
        </Link>
      ))}
    </nav>
  );
}
