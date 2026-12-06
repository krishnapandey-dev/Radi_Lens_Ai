import { CheckCircle2 } from 'lucide-react';

const STEPS = [
  { step: 1, label: 'Image Upload' },
  { step: 2, label: 'Configuration' },
  { step: 3, label: 'Review & Analyze' },
  { step: 4, label: 'Results & XAI' },
];

export function StudioStepper({ currentStep }: { currentStep: 1 | 2 | 3 | 4 }) {
  return (
    <ol className="grid grid-cols-2 lg:grid-cols-4 gap-xs" aria-label="Analysis workflow steps">
      {STEPS.map((item) => {
        const isDone = item.step < currentStep;
        const isCurrent = item.step === currentStep;
        return (
          <li
            key={item.step}
            className={`p-sm rounded-sm flex items-center gap-xs border ${
              isDone
                ? 'bg-success-container/50 border-success/30'
                : isCurrent
                  ? 'bg-primary-container/60 border-primary/40'
                  : 'bg-surface-card border-outline'
            }`}
          >
            {isDone ? (
              <CheckCircle2 className="w-[18px] h-[18px] text-on-success-container shrink-0" aria-hidden="true" />
            ) : (
              <span
                className={`w-6 h-6 rounded-full font-label text-label-md flex items-center justify-center shrink-0 ${
                  isCurrent
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface-muted text-on-surface-variant'
                }`}
              >
                {item.step}
              </span>
            )}
            <span
              className={`font-label text-label-md ${
                isDone
                  ? 'text-on-success-container'
                  : isCurrent
                    ? 'text-on-primary-container'
                    : 'text-on-surface-variant'
              }`}
            >
              {isDone ? `${item.step}. ${item.label}` : item.label}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
