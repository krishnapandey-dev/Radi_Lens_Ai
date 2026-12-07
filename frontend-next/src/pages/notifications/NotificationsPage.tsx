import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  AlertTriangle,
  CheckCheck,
  CheckCircle2,
  FileText,
  FolderKanban,
  Loader2,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import {
  listBackendNotifications,
  markAllBackendNotificationsRead,
  markBackendNotificationRead,
} from '../../services/apiClient';
import type { BackendNotificationRecord } from '../../types/radiology';

export function NotificationsPage() {
  const { user } = useAuth();
  const queryClient = useQueryClient();

  const notificationsQuery = useQuery({
    queryKey: ['notifications', user?.id],
    queryFn: ({ signal }) => listBackendNotifications({ limit: 50, offset: 0, signal }),
    enabled: Boolean(user?.id),
  });

  const markOneMutation = useMutation({
    mutationFn: (id: string) => markBackendNotificationRead(id, true),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['notifications'] });
    },
  });

  const markAllMutation = useMutation({
    mutationFn: () => markAllBackendNotificationsRead(),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['notifications'] });
    },
  });

  const renderIcon = (kind: BackendNotificationRecord['kind']) => {
    if (kind === 'completed') return <CheckCircle2 className="w-5 h-5 text-success shrink-0" aria-hidden="true" />;
    if (kind === 'report') return <FileText className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />;
    if (kind === 'patient') return <FolderKanban className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />;
    if (kind === 'partial') return <AlertTriangle className="w-5 h-5 text-warning shrink-0" aria-hidden="true" />;
    return <AlertCircle className="w-5 h-5 text-error shrink-0" aria-hidden="true" />;
  };

  const items = notificationsQuery.data?.items ?? [];
  const unreadCount = notificationsQuery.data?.unread_count ?? 0;

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Notifications' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Notifications</h1>
          <p className="font-body text-body-md text-on-surface-variant tabular-nums">
            {unreadCount} unread operational event(s) in your workspace.
          </p>
        </div>

        <button
          type="button"
          onClick={() => markAllMutation.mutate()}
          disabled={unreadCount === 0 || markAllMutation.isPending}
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted disabled:opacity-50 disabled:cursor-not-allowed font-label text-label-lg self-start sm:self-center"
        >
          <CheckCheck className="w-4 h-4" aria-hidden="true" />
          Mark All as Read
        </button>
      </div>

      {notificationsQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading notifications...</span>
        </div>
      ) : items.length === 0 ? (
        <div className="bg-surface-card border border-outline rounded-md p-2xl text-center text-body-sm text-text-muted">
          No notifications yet. Events appear when analyses complete, patients are created, or PDF reports are generated.
        </div>
      ) : (
        <section className="flex flex-col gap-sm">
          {items.map((item) => (
            <article
              key={item.notification_id}
              className={`rounded-md border p-md shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-md transition-colors ${
                item.read
                  ? 'bg-surface-card border-outline'
                  : 'bg-primary-container/25 border-primary/40'
              }`}
            >
              <div className="flex items-start gap-sm">
                <div className="mt-0.5">{renderIcon(item.kind)}</div>
                <div className="space-y-micro">
                  <div className="flex flex-wrap items-center gap-xs">
                    <h2 className="font-title text-title-md text-on-surface">{item.title}</h2>
                    {!item.read && <StatusBadge tone="primary" label="Unread" showIcon={false} />}
                  </div>
                  <p className="font-body text-body-sm text-on-surface-variant">{item.message}</p>
                  <p className="font-body text-body-sm text-text-muted tabular-nums">
                    {item.timestamp.slice(0, 16).replace('T', ' ')} UTC
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-sm shrink-0">
                {item.link_to && (
                  <Link
                    to={item.link_to}
                    onClick={() => {
                      if (!item.read) markOneMutation.mutate(item.notification_id);
                    }}
                    className="min-h-9 px-sm py-micro rounded-sm bg-surface-card border border-outline text-primary hover:bg-surface-muted font-label text-label-md inline-flex items-center"
                  >
                    Open Record
                  </Link>
                )}
                {!item.read && (
                  <button
                    type="button"
                    disabled={markOneMutation.isPending}
                    onClick={() => markOneMutation.mutate(item.notification_id)}
                    className="min-h-9 px-sm py-micro rounded-sm text-on-surface-variant hover:text-on-surface font-label text-label-md"
                  >
                    Mark Read
                  </button>
                )}
              </div>
            </article>
          ))}
        </section>
      )}
    </AppShell>
  );
}
