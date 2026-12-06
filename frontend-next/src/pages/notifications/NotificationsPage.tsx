import { AlertCircle, AlertTriangle, CheckCheck, CheckCircle2, FileText } from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

export function NotificationsPage() {
  const { notifications, unreadCount, markNotificationRead, markAllNotificationsRead } =
    useStudio();

  const renderIcon = (kind: (typeof notifications)[number]['kind']) => {
    if (kind === 'completed') return <CheckCircle2 className="w-5 h-5 text-success shrink-0" aria-hidden="true" />;
    if (kind === 'report') return <FileText className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />;
    if (kind === 'partial') return <AlertTriangle className="w-5 h-5 text-warning shrink-0" aria-hidden="true" />;
    return <AlertCircle className="w-5 h-5 text-error shrink-0" aria-hidden="true" />;
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Notifications' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Notifications</h1>
          <p className="font-body text-body-md text-on-surface-variant tabular-nums">
            {unreadCount} unread demonstration event(s) in the current workspace session.
          </p>
        </div>

        <button
          type="button"
          onClick={markAllNotificationsRead}
          disabled={unreadCount === 0}
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted disabled:opacity-50 disabled:cursor-not-allowed font-label text-label-lg self-start sm:self-center"
        >
          <CheckCheck className="w-4 h-4" aria-hidden="true" />
          Mark All as Read
        </button>
      </div>

      <section className="flex flex-col gap-sm">
        {notifications.map((item) => (
          <article
            key={item.id}
            className={`rounded-md border p-md shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-md transition-colors ${
              item.read
                ? 'bg-surface-card border-outline'
                : 'bg-primary-container/25 border-primary/40'
            }`}
          >
            <div className="flex items-start gap-sm">
              <div className="mt-0.5">{renderIcon(item.kind)}</div>
              <div className="flex flex-col gap-micro">
                <div className="flex flex-wrap items-center gap-xs">
                  <h2 className="font-title text-title-md text-on-surface">{item.title}</h2>
                  {!item.read && <StatusBadge tone="primary" label="Unread" />}
                </div>
                <p className="font-body text-body-sm text-on-surface-variant">{item.message}</p>
                <span className="font-mono text-mono-sm text-text-muted tabular-nums">
                  {item.timestamp}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-xs shrink-0">
              {!item.read && (
                <button
                  type="button"
                  onClick={() => markNotificationRead(item.id)}
                  className="min-h-9 px-sm py-micro rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                >
                  Mark Read
                </button>
              )}
              {item.linkTo && (
                <Link
                  to={item.linkTo}
                  onClick={() => markNotificationRead(item.id)}
                  className="min-h-9 px-sm py-micro rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-md inline-flex items-center"
                >
                  {item.linkLabel ?? 'Open'}
                </Link>
              )}
            </div>
          </article>
        ))}
      </section>
    </AppShell>
  );
}
