import { AlertTriangle, CheckCircle2, Clock, FlaskConical, XCircle, type LucideIcon } from 'lucide-react';

export type BadgeTone = 'primary' | 'success' | 'warning' | 'error' | 'neutral';

const TONE_CLASSES: Record<BadgeTone, string> = {
  primary: 'bg-primary-container text-on-primary-container',
  success: 'bg-success-container text-on-success-container',
  warning: 'bg-warning-container text-on-warning-container',
  error: 'bg-error-container text-on-error-container',
  neutral: 'bg-surface-muted text-on-surface-variant',
};

const TONE_ICONS: Record<BadgeTone, LucideIcon> = {
  primary: FlaskConical,
  success: CheckCircle2,
  warning: Clock,
  error: XCircle,
  neutral: AlertTriangle,
};

export function StatusBadge({
  tone,
  label,
  icon: CustomIcon,
  showIcon = true,
}: {
  tone: BadgeTone;
  label: string;
  icon?: LucideIcon;
  showIcon?: boolean;
}) {
  const Icon = CustomIcon ?? TONE_ICONS[tone];
  return (
    <span
      className={`inline-flex items-center gap-micro px-xs py-micro rounded-full font-label text-label-md whitespace-nowrap ${TONE_CLASSES[tone]}`}
    >
      {showIcon && <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />}
      <span>{label}</span>
    </span>
  );
}
