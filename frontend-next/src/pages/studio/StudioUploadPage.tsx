import {
  ArrowRight,
  Ban,
  CheckCircle2,
  FolderOpen,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ChestRadiographGraphic } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useStudio } from '../../context/StudioContext';
import { validateImageMetadata } from '../../services/analysisService';

export function StudioUploadPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const {
    upload,
    setUpload,
    linkageMode,
    setLinkageMode,
    selectedPatientId,
    setSelectedPatientId,
    newPatientAlias,
    setNewPatientAlias,
    newPatientAgeBand,
    setNewPatientAgeBand,
    patients,
  } = useStudio();

  const [patientSearch, setPatientSearch] = useState('');
  const [dragActive, setDragActive] = useState(false);

  const activePatients = patients.filter((p) => p.status !== 'Archived');
  const filteredPatients = activePatients.filter((p) =>
    p.id.toLowerCase().includes(patientSearch.trim().toLowerCase())
  );
  const activePatient =
    patients.find((p) => p.id === selectedPatientId) ?? activePatients[0] ?? patients[0];

  const handleFile = (file: File) => {
    const isJpegOrPng =
      file.type === 'image/jpeg' ||
      file.type === 'image/png' ||
      /\.(jpe?g|png)$/i.test(file.name);

    if (!isJpegOrPng) {
      if (upload.previewUrl) URL.revokeObjectURL(upload.previewUrl);
      setUpload({
        sourceType: 'rejected_demo',
        fileName: file.name,
        format: 'UNSUPPORTED',
        sizeBytes: file.size,
        width: 0,
        height: 0,
        previewUrl: null,
        validationError: `Unsupported file (${file.name}). Only JPEG and PNG frontal chest radiographs (≤ 25 MiB, ≤ 40 MP) are permitted.`,
        sha256Preview: 'blocked',
        reviewerAcknowledged: false,
      });
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const check = validateImageMetadata(file, img.naturalWidth, img.naturalHeight);
      if (upload.previewUrl) URL.revokeObjectURL(upload.previewUrl);
      setUpload({
        sourceType: check.valid ? 'file' : 'rejected_demo',
        fileName: file.name,
        format: check.format ?? 'UNSUPPORTED',
        sizeBytes: file.size,
        width: img.naturalWidth,
        height: img.naturalHeight,
        previewUrl: check.valid ? objectUrl : null,
        validationError: check.error,
        sha256Preview: `sha256:${file.size.toString(16).padStart(4, '0')}...demo`,
        reviewerAcknowledged: false,
      });
      if (!check.valid) URL.revokeObjectURL(objectUrl);
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setUpload({
        sourceType: 'rejected_demo',
        fileName: file.name,
        format: 'UNSUPPORTED',
        sizeBytes: file.size,
        width: 0,
        height: 0,
        previewUrl: null,
        validationError: 'Unable to decode image bytes as a valid JPEG or PNG radiograph.',
        sha256Preview: 'blocked',
        reviewerAcknowledged: false,
      });
    };
    img.src = objectUrl;
  };

  const resetToDemoValid = () => {
    if (upload.previewUrl) URL.revokeObjectURL(upload.previewUrl);
    setUpload({
      sourceType: 'demo',
      fileName: 'cxr_frontal_pa_demo.png',
      format: 'PNG',
      sizeBytes: 5_054_464,
      width: 2048,
      height: 2048,
      previewUrl: null,
      validationError: null,
      sha256Preview: 'sha256:9f4a...c21e',
      reviewerAcknowledged: false,
    });
  };

  const simulateRejected = () => {
    if (upload.previewUrl) URL.revokeObjectURL(upload.previewUrl);
    setUpload({
      sourceType: 'rejected_demo',
      fileName: 'lateral_chest_09.dcm',
      format: 'UNSUPPORTED',
      sizeBytes: 4_120_000,
      width: 0,
      height: 0,
      previewUrl: null,
      validationError:
        'The uploaded file (lateral_chest_09.dcm) failed format and view-screening checks. Only frontal chest radiographs in JPEG or PNG format (≤ 25 MiB, ≤ 40 MP) are permitted.',
      sha256Preview: 'blocked',
      reviewerAcknowledged: false,
    });
  };

  const handleRemove = () => {
    if (upload.previewUrl) URL.revokeObjectURL(upload.previewUrl);
    setUpload({
      sourceType: 'rejected_demo',
      fileName: '',
      format: 'UNSUPPORTED',
      sizeBytes: 0,
      width: 0,
      height: 0,
      previewUrl: null,
      validationError: 'No image selected. Upload a JPEG or PNG frontal chest radiograph to continue.',
      sha256Preview: 'none',
      reviewerAcknowledged: false,
    });
  };

  const canProceed = upload.validationError === null && upload.fileName.length > 0 && upload.reviewerAcknowledged;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'AI Diagnostic Studio', to: '/studio/upload' },
        { label: 'New Analysis' },
      ]}
    >
      {/* Header & Stepper */}
      <div className="flex flex-col gap-md">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
          <div>
            <h1 className="font-headline text-headline-lg text-on-surface">AI Diagnostic Studio</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Step 1 of 4: Upload a frontal chest radiograph, assign patient scope, and confirm view suitability.
            </p>
          </div>
          <div className="inline-flex rounded-sm border border-outline bg-surface-card p-micro self-start" role="group" aria-label="Upload validation state">
            <button
              type="button"
              onClick={resetToDemoValid}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                upload.validationError === null
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Valid Demo Upload
            </button>
            <button
              type="button"
              onClick={simulateRejected}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                upload.validationError !== null
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Rejected Input
            </button>
          </div>
        </div>

        <StudioStepper currentStep={1} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg">
        {/* Left 7 cols: Image Upload & Preview */}
        <section className="lg:col-span-7 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between gap-sm">
              <h2 className="font-title text-title-lg text-on-surface">Frontal Chest Radiograph</h2>
              <span className="font-label text-label-md text-text-muted">JPEG or PNG only</span>
            </div>

            {/* Dropzone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) handleFile(dropped);
              }}
              className={`border-2 border-dashed rounded-md p-lg text-center flex flex-col items-center gap-xs transition-colors ${
                dragActive ? 'border-primary bg-primary-container/20' : 'border-outline-strong bg-surface'
              }`}
            >
              <div className="w-10 h-10 rounded-full bg-primary-container text-primary flex items-center justify-center">
                <Upload className="w-5 h-5" aria-hidden="true" />
              </div>
              <p className="font-title text-title-md text-on-surface">Drag and drop a frontal chest X-ray here</p>
              <p className="font-body text-body-sm text-on-surface-variant">
                Max file size: <span className="tabular-nums font-medium">25 MiB</span> · Max dimensions:{' '}
                <span className="tabular-nums font-medium">8192×8192 px</span> · Max{' '}
                <span className="tabular-nums font-medium">40 MP</span>
              </p>
              <p className="font-body text-body-sm text-text-muted">
                DICOM, CT, MRI, and lateral chest X-rays are not supported.
              </p>
              <label className="mt-xs inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-surface-card border border-outline text-on-surface font-label text-label-lg hover:bg-surface-muted cursor-pointer">
                <FolderOpen className="w-[18px] h-[18px]" aria-hidden="true" />
                <span>Browse Files</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png"
                  className="sr-only"
                  onChange={(e) => {
                    const selected = e.target.files?.[0];
                    if (selected) handleFile(selected);
                  }}
                />
              </label>
            </div>

            {upload.validationError === null ? (
              <div className="border border-outline rounded-md p-md bg-surface flex flex-col gap-md">
                <div className="flex flex-col sm:flex-row gap-md items-start">
                  <div className="w-28 h-28 rounded-sm bg-viewer-canvas overflow-hidden shrink-0 border border-outline">
                    {upload.previewUrl ? (
                      <img
                        src={upload.previewUrl}
                        alt={upload.fileName}
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <ChestRadiographGraphic />
                    )}
                  </div>
                  <div className="flex-1 min-w-0 flex flex-col gap-xs w-full">
                    <div className="flex flex-wrap items-center justify-between gap-xs">
                      <span className="font-mono text-mono-sm text-on-surface truncate">
                        {upload.fileName}
                      </span>
                      <StatusBadge tone="success" label="Validated" icon={CheckCircle2} />
                    </div>
                    <div className="grid grid-cols-3 gap-xs font-body text-body-sm text-on-surface-variant tabular-nums">
                      <div>
                        <span className="text-text-muted block">Size</span>
                        {(upload.sizeBytes / (1024 * 1024)).toFixed(2)} MiB
                      </div>
                      <div>
                        <span className="text-text-muted block">Dimensions</span>
                        {upload.width} × {upload.height} px
                      </div>
                      <div>
                        <span className="text-text-muted block">Format</span>
                        {upload.format}
                      </div>
                    </div>
                    <div className="w-full h-1.5 bg-surface-muted rounded-full overflow-hidden">
                      <div className="h-full bg-success rounded-full w-full" />
                    </div>
                    <div className="flex items-center gap-md pt-micro">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-micro font-label text-label-md text-primary hover:underline"
                      >
                        <RefreshCw className="w-4 h-4" aria-hidden="true" />
                        Replace image
                      </button>
                      <button
                        type="button"
                        onClick={handleRemove}
                        className="inline-flex items-center gap-micro font-label text-label-md text-error hover:underline"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                        Remove
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div
                className="border border-error/40 rounded-md p-md bg-error-container/40 flex flex-col gap-xs"
                role="alert"
              >
                <div className="flex items-center justify-between gap-xs">
                  <div className="flex items-center gap-xs text-on-error-container font-title text-title-md">
                    <Ban className="w-5 h-5" aria-hidden="true" />
                    <span>Input Rejected — Analysis Blocked</span>
                  </div>
                  <span className="font-label text-label-md text-on-error-container bg-error-container px-xs py-micro rounded-full">
                    Failed Screening
                  </span>
                </div>
                <p className="font-body text-body-sm text-on-error-container">{upload.validationError}</p>
              </div>
            )}
          </article>
        </section>

        {/* Right 5 cols: Patient Linkage & Screening */}
        <section className="lg:col-span-5 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div>
              <h2 className="font-title text-title-lg text-on-surface">Patient Record Linkage</h2>
              <p className="font-body text-body-sm text-on-surface-variant">
                Run a standalone study or link to a pseudonymous patient ID (demo records).
              </p>
            </div>

            <div className="grid grid-cols-1 gap-xs" role="radiogroup" aria-label="Patient linkage mode">
              {[
                {
                  value: 'standalone' as const,
                  title: 'Standalone Research Analysis',
                  desc: 'No patient record created or linked',
                },
                {
                  value: 'existing' as const,
                  title: 'Link to Existing Patient',
                  desc: 'Associate with a pseudonymous registry ID',
                },
                {
                  value: 'new' as const,
                  title: 'Create New Patient',
                  desc: 'Register a new pseudonymous research ID',
                },
              ].map((opt) => {
                const selected = linkageMode === opt.value;
                return (
                  <label
                    key={opt.value}
                    className={`flex items-center gap-sm p-sm rounded-sm border cursor-pointer ${
                      selected
                        ? 'border-primary bg-primary-container/30'
                        : 'border-outline bg-surface hover:border-primary'
                    }`}
                  >
                    <input
                      type="radio"
                      name="linkage"
                      value={opt.value}
                      checked={selected}
                      onChange={() => setLinkageMode(opt.value)}
                      className="text-primary focus:ring-primary"
                    />
                    <div>
                      <span className="font-label text-label-lg text-on-surface block">{opt.title}</span>
                      <span className="font-body text-body-sm text-text-muted">{opt.desc}</span>
                    </div>
                  </label>
                );
              })}
            </div>

            {linkageMode === 'existing' && (
              <div className="flex flex-col gap-xs pt-xs border-t border-outline">
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Search pseudonymous patient ID</span>
                  <div className="relative flex items-center">
                    <Search className="w-4 h-4 text-text-muted absolute left-sm pointer-events-none" aria-hidden="true" />
                    <input
                      type="search"
                      value={patientSearch}
                      onChange={(e) => setPatientSearch(e.target.value)}
                      placeholder="Search PT-XXXX…"
                      className="w-full min-h-10 pl-xl pr-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm font-mono focus:border-primary focus:ring-2 focus:ring-primary/20"
                    />
                  </div>
                </label>
                <div className="space-y-micro max-h-36 overflow-y-auto">
                  {filteredPatients.map((pt) => (
                    <button
                      key={pt.id}
                      type="button"
                      onClick={() => setSelectedPatientId(pt.id)}
                      className={`w-full text-left p-sm rounded-sm border flex items-center justify-between ${
                        activePatient.id === pt.id
                          ? 'bg-primary-container/25 border-primary'
                          : 'bg-surface border-outline hover:bg-surface-muted'
                      }`}
                    >
                      <div>
                        <span className="font-mono text-mono-sm text-on-surface block">{pt.id}</span>
                        <span className="font-body text-body-sm text-text-muted">
                          Age {pt.ageBand} · {pt.priorAnalyses} prior analyses
                        </span>
                      </div>
                      {activePatient.id === pt.id && (
                        <span className="font-label text-label-md text-on-success-container bg-success-container px-xs py-micro rounded-full">
                          Selected
                        </span>
                      )}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {linkageMode === 'new' && (
              <div className="flex flex-col gap-xs pt-xs border-t border-outline">
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Pseudonymous Patient ID</span>
                  <input
                    type="text"
                    value={newPatientAlias}
                    onChange={(e) => setNewPatientAlias(e.target.value)}
                    placeholder="PT-0501"
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline font-mono text-body-sm"
                  />
                </label>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Age Band</span>
                  <select
                    value={newPatientAgeBand}
                    onChange={(e) => setNewPatientAgeBand(e.target.value)}
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                  >
                    <option value="18–29">18–29</option>
                    <option value="30–39">30–39</option>
                    <option value="40–49">40–49</option>
                    <option value="50–59">50–59</option>
                    <option value="60+">60+</option>
                  </select>
                </label>
              </div>
            )}
          </article>

          {/* View Screening */}
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between gap-xs">
              <h2 className="font-title text-title-lg text-on-surface">View Screening &amp; Suitability</h2>
              <StatusBadge
                tone={upload.validationError ? 'error' : 'success'}
                label={upload.validationError ? 'Blocked' : 'Frontal CXR'}
                icon={upload.validationError ? Ban : ShieldCheck}
              />
            </div>

            <div className="p-sm rounded-sm bg-surface border border-outline space-y-micro font-body text-body-sm">
              <div className="flex justify-between">
                <span className="text-text-muted">View Screening</span>
                <span className="text-on-surface font-medium">
                  {upload.validationError ? 'Failed / Unsupported' : 'Frontal (PA/AP) Demo Pass'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-text-muted">Exposure &amp; Framing</span>
                <span className="text-on-surface font-medium">
                  {upload.width > 0 ? `Pass (${upload.width}×${upload.height})` : 'N/A'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-text-muted">Image Hash Binding</span>
                <span className="font-mono text-mono-sm text-on-surface">{upload.sha256Preview}</span>
              </div>
            </div>

            <label className="flex items-start gap-xs cursor-pointer p-sm rounded-sm bg-primary-container/30 border border-primary/20">
              <input
                type="checkbox"
                checked={upload.reviewerAcknowledged}
                onChange={(e) => setUpload((u) => ({ ...u, reviewerAcknowledged: e.target.checked }))}
                className="mt-micro rounded-xs border-outline-strong text-primary focus:ring-primary"
              />
              <span className="font-body text-body-sm text-on-surface">
                Demo workflow acknowledgment: confirm this upload is a frontal chest radiograph before proceeding. This does not grant server authorization; trusted reviewer authorization is strictly server-controlled in backend integration.
              </span>
            </label>

            <div className="flex items-center justify-between gap-sm pt-xs">
              <Link
                to="/dashboard"
                className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
              >
                Cancel
              </Link>
              <button
                type="button"
                disabled={!canProceed}
                onClick={() => navigate('/studio/configure')}
                className={`inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm font-label text-label-lg transition-colors ${
                  canProceed
                    ? 'bg-primary text-on-primary hover:bg-primary-hover'
                    : 'bg-surface-muted text-text-muted cursor-not-allowed'
                }`}
              >
                <span>Continue to Configuration</span>
                <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
              </button>
            </div>
          </article>
        </section>
      </div>
    </AppShell>
  );
}
