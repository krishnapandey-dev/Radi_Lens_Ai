import { FlaskConical } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { LogoMark } from './LogoMark';

export function AuthShell({
  children,
  footerText = 'RadiLens · Research and educational use only',
  maxWidthClass = 'max-w-md',
}: {
  children: ReactNode;
  footerText?: string;
  maxWidthClass?: string;
}) {
  return (
    <div className="min-h-screen bg-surface text-on-surface flex flex-col justify-between p-md sm:p-lg">
      <header className={`${maxWidthClass} w-full mx-auto flex items-center justify-between pt-xs`}>
        <Link
          to="/"
          className="flex items-center gap-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-sm"
        >
          <LogoMark size={28} />
          <span className="font-title text-title-lg text-on-surface">RadiLens</span>
        </Link>
        <span className="inline-flex items-center gap-micro px-xs py-micro rounded-full bg-primary-container text-on-primary-container font-label text-label-md">
          <FlaskConical className="w-3.5 h-3.5" aria-hidden="true" />
          Research Use Only
        </span>
      </header>

      <main className={`${maxWidthClass} w-full mx-auto my-lg flex flex-col gap-md`}>{children}</main>

      <footer className={`${maxWidthClass} w-full mx-auto text-center pb-xs`}>
        <p className="font-body text-body-sm text-text-muted">{footerText}</p>
      </footer>
    </div>
  );
}
