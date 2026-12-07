import { Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import { useRef, useState } from 'react';
import type { ModelId, XAITechnique } from '../../types/radiology';

/**
 * Deterministic synthetic chest radiograph SVG so the demo viewer works offline without external assets.
 */
export function ChestRadiographGraphic({
  className = 'w-full h-full',
  lungFocused = false,
}: {
  className?: string;
  lungFocused?: boolean;
}) {
  return (
    <svg viewBox="0 0 256 256" className={className} role="img" aria-label="Illustrative frontal chest radiograph">
      <rect width="256" height="256" fill="#090D16" />
      <defs>
        <radialGradient id="thorax-glow" cx="50%" cy="48%" r="46%">
          <stop offset="0%" stopColor="#94A3B8" stopOpacity="0.45" />
          <stop offset="68%" stopColor="#334155" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#090D16" stopOpacity="0.95" />
        </radialGradient>
        <linearGradient id="spine-grad" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="#CBD5E1" stopOpacity="0.7" />
          <stop offset="100%" stopColor="#94A3B8" stopOpacity="0.45" />
        </linearGradient>
      </defs>
      {!lungFocused && <ellipse cx="128" cy="134" rx="92" ry="104" fill="url(#thorax-glow)" />}
      {/* Left & right lung fields */}
      <path
        d="M118 54 C96 56, 62 84, 56 134 C52 168, 58 192, 82 198 C98 202, 114 188, 118 168 Z"
        fill="#1E293B"
        stroke="#64748B"
        strokeWidth="1.5"
      />
      <path
        d="M138 54 C160 56, 194 84, 200 134 C204 168, 198 192, 174 198 C158 202, 142 188, 138 168 Z"
        fill="#1E293B"
        stroke="#64748B"
        strokeWidth="1.5"
      />
      {/* Mediastinum & spine */}
      {!lungFocused && (
        <>
          <rect x="120" y="34" width="16" height="178" rx="6" fill="url(#spine-grad)" opacity="0.45" />
          <path
            d="M118 118 C110 136, 108 166, 126 176 C146 184, 152 152, 138 124 Z"
            fill="#94A3B8"
            opacity="0.32"
          />
          {/* Subtle rib arcs */}
          {[76, 98, 120, 142, 164].map((y) => (
            <g key={y} stroke="#CBD5E1" strokeOpacity="0.2" strokeWidth="2.5" fill="none">
              <path d={`M120 ${y} Q82 ${y - 6} 62 ${y + 16}`} />
              <path d={`M136 ${y} Q174 ${y - 6} 194 ${y + 16}`} />
            </g>
          ))}
        </>
      )}
    </svg>
  );
}

/**
 * Aligned attribution overlay SVG matching Grad-CAM, Grad-CAM++, LIME, or SHAP visual signatures.
 */
export function AttributionOverlayGraphic({
  technique,
  opacity,
}: {
  technique: XAITechnique;
  opacity: number;
}) {
  const isSigned = technique === 'lime' || technique === 'shap';
  return (
    <svg
      viewBox="0 0 256 256"
      className="w-full h-full pointer-events-none"
      style={{ opacity: opacity / 100 }}
      aria-hidden="true"
    >
      <defs>
        <radialGradient id="gradcam-hot" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#DC2626" stopOpacity="0.92" />
          <stop offset="45%" stopColor="#D97706" stopOpacity="0.65" />
          <stop offset="80%" stopColor="#0369A1" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#0369A1" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="gradcam-sec" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#D97706" stopOpacity="0.72" />
          <stop offset="65%" stopColor="#0369A1" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#0369A1" stopOpacity="0" />
        </radialGradient>
      </defs>

      {!isSigned ? (
        <>
          <ellipse
            cx={technique === 'gradcam' ? 166 : 162}
            cy={technique === 'gradcam' ? 148 : 142}
            rx={technique === 'gradcam' ? 44 : 36}
            ry={technique === 'gradcam' ? 48 : 40}
            fill="url(#gradcam-hot)"
          />
          <ellipse cx="92" cy="126" rx="30" ry="34" fill="url(#gradcam-sec)" />
        </>
      ) : (
        <>
          {/* Positive evidence patches (red) */}
          <path d="M148 124 L182 120 L188 156 L152 162 Z" fill="#DC2626" fillOpacity="0.58" />
          <path d="M156 164 L184 162 L176 188 L148 184 Z" fill="#DC2626" fillOpacity="0.45" />
          {technique === 'shap' && (
            <circle cx="94" cy="136" r="14" fill="#DC2626" fillOpacity="0.38" />
          )}
          {/* Negative evidence patches (teal) */}
          <path d="M74 84 L106 80 L108 112 L72 116 Z" fill="#0D9488" fillOpacity="0.52" />
          <path d="M148 76 L178 82 L176 108 L146 104 Z" fill="#0D9488" fillOpacity="0.45" />
        </>
      )}
    </svg>
  );
}

const MODEL_DISPLAY_NAMES: Record<ModelId, string> = {
  davit_tiny: 'DaViT-Tiny',
  densenet121: 'DenseNet121',
  resnet18: 'ResNet18',
  vgg16: 'VGG16',
};

export function XaiViewport({
  imagePreviewUrl,
  xaiOverlayUrl,
  realMode = false,
  availableModels,
  selectedModel,
  onSelectModel,
  availableTechniques,
  selectedTechnique,
  onSelectTechnique,
  targetClass,
  selectedModelPneumoniaScore = null,
}: {
  imagePreviewUrl?: string | null;
  xaiOverlayUrl?: string | null;
  realMode?: boolean;
  availableModels: ModelId[];
  selectedModel: ModelId;
  onSelectModel: (m: ModelId) => void;
  availableTechniques: XAITechnique[];
  selectedTechnique: XAITechnique | null;
  onSelectTechnique: (t: XAITechnique) => void;
  targetClass: string;
  selectedModelPneumoniaScore?: number | null;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragOrigin, setDragOrigin] = useState({ x: 0, y: 0 });
  const [opacity, setOpacity] = useState(55);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const activeTech: XAITechnique = selectedTechnique ?? 'gradcam';
  const isSigned = activeTech === 'lime' || activeTech === 'shap';

  const handleReset = () => {
    setScale(1);
    setPan({ x: 0, y: 0 });
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (scale <= 1) return;
    setDragging(true);
    setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragging) return;
    setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
  };

  const handlePointerUp = () => {
    setDragging(false);
  };

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement && containerRef.current?.requestFullscreen) {
        await containerRef.current.requestFullscreen();
        setIsFullscreen(true);
      } else if (document.fullscreenElement && document.exitFullscreen) {
        await document.exitFullscreen();
        setIsFullscreen(false);
      } else {
        setIsFullscreen((f) => !f);
      }
    } catch {
      setIsFullscreen((f) => !f);
    }
  };

  const transformStyle = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${scale})`,
    cursor: scale > 1 ? (dragging ? 'grabbing' : 'grab') : 'default',
  };

  return (
    <div
      ref={containerRef}
      className={`bg-viewer-canvas text-on-viewer-canvas rounded-md p-md border border-outline-strong flex flex-col gap-md ${
        isFullscreen ? 'fixed inset-0 z-50 rounded-none overflow-y-auto' : ''
      }`}
    >
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-sm pb-sm border-b border-on-surface-variant/30">
        <div className="flex flex-wrap items-center gap-xs">
          <select
            aria-label="Select model"
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value as ModelId)}
            className="min-h-9 px-sm py-micro rounded-xs bg-on-surface text-on-viewer-canvas border border-on-surface-variant/50 font-mono text-mono-sm"
          >
            {availableModels.map((m) => (
              <option key={m} value={m}>
                {MODEL_DISPLAY_NAMES[m] ?? m}
              </option>
            ))}
          </select>

          <div className="inline-flex flex-wrap rounded-xs bg-on-surface p-micro" role="tablist" aria-label="XAI technique">
            {(['gradcam', 'gradcam_plus', 'lime', 'shap'] as XAITechnique[]).map((tech) => {
              const available = availableTechniques.includes(tech);
              const active = activeTech === tech;
              const labelMap: Record<XAITechnique, string> = {
                gradcam: 'Grad-CAM',
                gradcam_plus: 'Grad-CAM++',
                lime: 'LIME',
                shap: 'SHAP',
              };
              return (
                <button
                  key={tech}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  disabled={!available}
                  onClick={() => onSelectTechnique(tech)}
                  title={!available ? 'Not included in this analysis configuration' : labelMap[tech]}
                  className={`px-sm py-micro rounded-xs font-label text-label-md transition-colors duration-state-change ${
                    active
                      ? 'bg-primary text-on-primary'
                      : available
                        ? 'text-outline-strong hover:text-on-viewer-canvas'
                        : 'text-text-muted/50 cursor-not-allowed'
                  }`}
                >
                  {labelMap[tech]}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-xs">
          <span className="font-mono text-mono-sm text-outline-strong tabular-nums mr-micro">
            {Math.round(scale * 100)}%
          </span>
          <button
            type="button"
            aria-label="Zoom in"
            onClick={() => setScale((s) => Math.min(2.5, Number((s + 0.25).toFixed(2))))}
            className="w-9 h-9 rounded-xs bg-on-surface text-on-viewer-canvas hover:bg-primary/40 flex items-center justify-center"
          >
            <ZoomIn className="w-[18px] h-[18px]" aria-hidden="true" />
          </button>
          <button
            type="button"
            aria-label="Zoom out"
            onClick={() => setScale((s) => Math.max(1, Number((s - 0.25).toFixed(2))))}
            className="w-9 h-9 rounded-xs bg-on-surface text-on-viewer-canvas hover:bg-primary/40 flex items-center justify-center"
          >
            <ZoomOut className="w-[18px] h-[18px]" aria-hidden="true" />
          </button>
          <button
            type="button"
            aria-label="Reset view"
            onClick={handleReset}
            className="w-9 h-9 rounded-xs bg-on-surface text-on-viewer-canvas hover:bg-primary/40 flex items-center justify-center"
          >
            <RotateCcw className="w-[18px] h-[18px]" aria-hidden="true" />
          </button>
          <button
            type="button"
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen viewer'}
            onClick={toggleFullscreen}
            className="w-9 h-9 rounded-xs bg-on-surface text-on-viewer-canvas hover:bg-primary/40 flex items-center justify-center"
          >
            {isFullscreen ? (
              <Minimize2 className="w-[18px] h-[18px]" aria-hidden="true" />
            ) : (
              <Maximize2 className="w-[18px] h-[18px]" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Synchronized Side-by-Side Viewport */}
      {selectedTechnique === null ? (
        <div className="p-xl rounded-sm border border-on-surface-variant/30 text-center text-outline-strong">
          <p className="font-title text-title-md text-on-viewer-canvas mb-micro">
            No Explainability Artifacts Generated
          </p>
          <p className="font-body text-body-sm">
            This run did not request an XAI technique. Run Detailed or Quick + Grad-CAM mode to inspect attribution maps.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
          <div className="flex flex-col gap-micro">
            <div
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={handlePointerUp}
              className="aspect-square rounded-sm overflow-hidden border border-on-surface-variant/30 bg-viewer-canvas flex items-center justify-center select-none"
            >
              <div className="w-full h-full transition-transform duration-state-change" style={transformStyle}>
                {imagePreviewUrl ? (
                  <img
                    src={imagePreviewUrl}
                    alt="Original frontal chest radiograph"
                    className="w-full h-full object-contain"
                    draggable={false}
                  />
                ) : realMode ? (
                  <div className="w-full h-full flex items-center justify-center text-body-sm text-outline-strong p-md text-center">
                    Base radiograph unavailable
                  </div>
                ) : (
                  <ChestRadiographGraphic />
                )}
              </div>
            </div>
            <span className="font-label text-label-md text-outline-strong text-center">
              Original Chest Radiograph
            </span>
          </div>

          <div className="flex flex-col gap-micro">
            <div
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={handlePointerUp}
              className="relative aspect-square rounded-sm overflow-hidden border border-on-surface-variant/30 bg-viewer-canvas flex items-center justify-center select-none"
            >
              <div className="relative w-full h-full transition-transform duration-state-change" style={transformStyle}>
                {realMode ? (
                  xaiOverlayUrl ? (
                    <>
                      {imagePreviewUrl && (
                        <img
                          src={imagePreviewUrl}
                          alt="Base radiograph"
                          className="w-full h-full object-contain"
                          draggable={false}
                        />
                      )}
                      <img
                        src={xaiOverlayUrl}
                        alt={`${activeTech} explanation artifact`}
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                        style={{ opacity: opacity / 100 }}
                        draggable={false}
                      />
                    </>
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-body-sm text-outline-strong p-md text-center">
                      No {activeTech} artifact saved for this model/technique.
                    </div>
                  )
                ) : (
                  <>
                    {imagePreviewUrl ? (
                      <img
                        src={imagePreviewUrl}
                        alt="Radiograph with attribution overlay"
                        className="w-full h-full object-contain"
                        draggable={false}
                      />
                    ) : (
                      <ChestRadiographGraphic />
                    )}
                    <div className="absolute inset-0">
                      <AttributionOverlayGraphic technique={activeTech} opacity={opacity} />
                    </div>
                  </>
                )}
              </div>
            </div>
            <span className="font-label text-label-md text-primary-container text-center">
              {activeTech === 'gradcam'
                ? 'Grad-CAM'
                : activeTech === 'gradcam_plus'
                  ? 'Grad-CAM++'
                  : activeTech.toUpperCase()}{' '}
              Overlay · Target: {targetClass}{realMode ? '' : ' (Demo)'}
            </span>
          </div>
        </div>
      )}

      {/* Opacity & Dynamic Legend */}
      <div className="flex flex-wrap items-center justify-between gap-md pt-sm border-t border-on-surface-variant/30">
        <label className="flex items-center gap-sm">
          <span className="font-label text-label-md text-outline-strong">Overlay Opacity</span>
          <input
            type="range"
            min={0}
            max={100}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="w-32 accent-primary"
          />
          <span className="font-mono text-mono-sm text-on-viewer-canvas tabular-nums">{opacity}%</span>
        </label>

        {selectedModelPneumoniaScore !== null && selectedModelPneumoniaScore !== undefined && (
          <div className="inline-flex items-center gap-xs px-sm py-micro rounded-xs bg-on-surface border border-on-surface-variant/40">
            <span className="font-label text-label-md text-outline-strong">
              {MODEL_DISPLAY_NAMES[selectedModel] ?? selectedModel} Pneumonia Score:
            </span>
            <span className="font-mono text-mono-sm font-semibold text-on-viewer-canvas tabular-nums">
              {(selectedModelPneumoniaScore * 100).toFixed(1)}%
            </span>
          </div>
        )}

        {!isSigned ? (
          <div className="flex items-center gap-xs">
            <span className="font-label text-label-md text-outline-strong">Activation:</span>
            <span className="font-label text-label-md text-outline-strong">Low</span>
            <div className="w-24 h-2.5 rounded-full bg-gradient-to-r from-primary via-warning to-error" />
            <span className="font-label text-label-md text-outline-strong">High</span>
          </div>
        ) : (
          <div className="flex items-center gap-sm">
            <span className="inline-flex items-center gap-micro font-label text-label-md text-outline-strong">
              <span className="w-2.5 h-2.5 rounded-full bg-error" />
              Positive evidence
            </span>
            <span className="inline-flex items-center gap-micro font-label text-label-md text-outline-strong">
              <span className="w-2.5 h-2.5 rounded-full bg-success" />
              Negative evidence
            </span>
          </div>
        )}
      </div>

      <p className="font-body text-body-sm text-outline-strong">
        Attribution maps explain model behavior. They are not confirmed lesion boundaries or clinical diagnoses.
      </p>
    </div>
  );
}
