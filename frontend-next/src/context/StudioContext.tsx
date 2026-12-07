import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import {
  DEFAULT_ACCOUNT_SETTINGS,
  DEMO_ANALYSES,
  MOCK_NOTIFICATIONS,
  MOCK_PATIENTS,
  MOCK_REPORTS,
} from '../mocks/mockData';
import type {
  AccountSettingsState,
  AnalysisRequest,
  AnalysisResponse,
  MockPatientRecord,
  ModelId,
  NotificationItem,
  ReportRecord,
  ReviewStatus,
  XAITechnique,
} from '../types/radiology';
import { useAuth } from './AuthContext';

export type PatientLinkageMode = 'standalone' | 'existing' | 'new';

export interface UploadedImageState {
  sourceType: 'demo' | 'file' | 'rejected_demo' | 'empty';
  uploadId: string | null;
  fileName: string;
  format: 'JPEG' | 'PNG' | 'UNSUPPORTED';
  sizeBytes: number;
  width: number;
  height: number;
  previewUrl: string | null;
  imageUrl: string | null;
  validationError: string | null;
  sha256: string | null;
  sha256Preview: string;
  reviewStatus: ReviewStatus | null;
  reviewedSha256: string | null;
  reviewerNote: string | null;
  isUploading: boolean;
  uploadError: string | null;
  reviewerAcknowledged: boolean;
}

interface StudioContextValue {
  upload: UploadedImageState;
  setUpload: React.Dispatch<React.SetStateAction<UploadedImageState>>;
  resetUpload: () => void;
  activeJobId: string | null;
  setActiveJobId: React.Dispatch<React.SetStateAction<string | null>>;
  linkageMode: PatientLinkageMode;
  setLinkageMode: React.Dispatch<React.SetStateAction<PatientLinkageMode>>;
  selectedPatientId: string;
  setSelectedPatientId: React.Dispatch<React.SetStateAction<string>>;
  newPatientAlias: string;
  setNewPatientAlias: React.Dispatch<React.SetStateAction<string>>;
  newPatientAgeBand: string;
  setNewPatientAgeBand: React.Dispatch<React.SetStateAction<string>>;
  config: AnalysisRequest;
  setConfig: React.Dispatch<React.SetStateAction<AnalysisRequest>>;
  analyses: Record<string, AnalysisResponse>;
  saveAnalysisRun: (res: AnalysisResponse) => void;
  patients: MockPatientRecord[];
  addPatient: (patient: Omit<MockPatientRecord, 'priorAnalyses' | 'lastUpdated' | 'createdAt' | 'status'> & { status?: MockPatientRecord['status'] }) => void;
  updatePatient: (id: string, patch: Partial<Omit<MockPatientRecord, 'id'>>) => void;
  toggleArchivePatient: (id: string) => void;
  deletePatient: (id: string) => void;
  reports: ReportRecord[];
  generateReportForAnalysis: (analysisId: string) => ReportRecord;
  retryReport: (reportId: string) => void;
  deleteReport: (reportId: string) => void;
  notifications: NotificationItem[];
  unreadCount: number;
  markNotificationRead: (id: string) => void;
  markAllNotificationsRead: () => void;
  accountSettings: AccountSettingsState;
  updateAccountSettings: (patch: Partial<AccountSettingsState>) => void;
  setModePreset: (mode: AnalysisRequest['mode']) => void;
  toggleModel: (modelId: ModelId) => void;
  toggleExplanation: (tech: XAITechnique) => void;
}

export const EMPTY_UPLOAD: UploadedImageState = {
  sourceType: 'empty',
  uploadId: null,
  fileName: '',
  format: 'PNG',
  sizeBytes: 0,
  width: 0,
  height: 0,
  previewUrl: null,
  imageUrl: null,
  validationError: null,
  sha256: null,
  sha256Preview: '',
  reviewStatus: null,
  reviewedSha256: null,
  reviewerNote: null,
  isUploading: false,
  uploadError: null,
  reviewerAcknowledged: false,
};

const DEFAULT_CONFIG: AnalysisRequest = {
  mode: 'comparative',
  model_ids: ['resnet18', 'densenet121', 'vgg16', 'davit_tiny'],
  primary_model_id: 'densenet121',
  explanations: ['gradcam'],
  run_segmentation: true,
  use_lung_focused_input: false,
  target_class_index: null,
  save_artifacts: true,
  compute_attribution_proxy: true,
  attribution_proxy_threshold: 0.5,
};

const StudioContext = createContext<StudioContextValue | null>(null);

export function StudioProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const [upload, setUpload] = useState<UploadedImageState>(EMPTY_UPLOAD);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [linkageMode, setLinkageMode] = useState<PatientLinkageMode>('standalone');
  const [selectedPatientId, setSelectedPatientId] = useState('');
  const [newPatientAlias, setNewPatientAlias] = useState('PT-0501');
  const [newPatientAgeBand, setNewPatientAgeBand] = useState('40–49');
  const [config, setConfig] = useState<AnalysisRequest>(DEFAULT_CONFIG);
  const [analyses, setAnalyses] = useState<Record<string, AnalysisResponse>>(DEMO_ANALYSES);
  const [patients, setPatients] = useState<MockPatientRecord[]>(MOCK_PATIENTS);
  const [reports, setReports] = useState<ReportRecord[]>(MOCK_REPORTS);
  const [notifications, setNotifications] = useState<NotificationItem[]>(MOCK_NOTIFICATIONS);
  const [accountSettings, setAccountSettings] = useState<AccountSettingsState>(DEFAULT_ACCOUNT_SETTINGS);
  const reportSeqRef = useRef(905);
  const prevUserIdRef = useRef<string | null>(null);

  const resetUpload = () => {
    setUpload((prev) => {
      if (prev.previewUrl) URL.revokeObjectURL(prev.previewUrl);
      return EMPTY_UPLOAD;
    });
  };

  useEffect(() => {
    const nextUid = user?.id ?? null;
    if (prevUserIdRef.current !== null && prevUserIdRef.current !== nextUid) {
      resetUpload();
      setActiveJobId(null);
      setSelectedPatientId('');
      setLinkageMode('standalone');
    }
    prevUserIdRef.current = nextUid;
  }, [user?.id]);

  const unreadCount = notifications.filter((n) => !n.read).length;

  const saveAnalysisRun = (res: AnalysisResponse) => {
    setAnalyses((prev) => ({ [res.request_id]: res, ...prev }));
    const today = new Date().toISOString().slice(0, 10);
    if (res.patient_id) {
      setPatients((prev) => {
        const exists = prev.some((p) => p.id === res.patient_id);
        if (exists) {
          return prev.map((p) =>
            p.id === res.patient_id
              ? { ...p, priorAnalyses: p.priorAnalyses + 1, lastUpdated: today }
              : p,
          );
        }
        return [
          {
            id: res.patient_id as string,
            ageBand: newPatientAgeBand || 'Unspecified',
            sex: 'Unspecified',
            cohort: 'Studio-Linked',
            status: 'Active',
            createdAt: today,
            priorAnalyses: 1,
            lastUpdated: today,
            notes: 'Created from AI Diagnostic Studio workflow (demo session).',
          },
          ...prev,
        ];
      });
    }
    const kind: NotificationItem['kind'] =
      res.status === 'failed'
        ? 'rejected'
        : res.status === 'partial_success'
          ? 'partial'
          : 'completed';
    setNotifications((prev) => [
      {
        id: `notif-${Date.now()}`,
        kind,
        title:
          res.status === 'failed'
            ? `Analysis Blocked — ${res.request_id}`
            : res.status === 'partial_success'
              ? `Analysis Partially Completed — ${res.request_id}`
              : `Analysis Completed — ${res.request_id}`,
        message: `${res.mode.toUpperCase()} demo workflow finished (${Object.keys(res.predictions).length} model output(s)).`,
        timestamp: `${new Date().toISOString().replace('T', ' ').slice(0, 16)} UTC`,
        read: false,
        linkTo: `/results/${res.request_id}`,
        linkLabel: 'View Results',
      },
      ...prev,
    ]);
  };

  const addPatient: StudioContextValue['addPatient'] = (patient) => {
    const today = new Date().toISOString().slice(0, 10);
    setPatients((prev) => [
      {
        id: patient.id,
        ageBand: patient.ageBand,
        sex: patient.sex,
        cohort: patient.cohort,
        status: patient.status ?? 'Active',
        createdAt: today,
        priorAnalyses: 0,
        lastUpdated: today,
        notes: patient.notes,
      },
      ...prev,
    ]);
  };

  const updatePatient: StudioContextValue['updatePatient'] = (id, patch) => {
    const today = new Date().toISOString().slice(0, 10);
    setPatients((prev) =>
      prev.map((p) => (p.id === id ? { ...p, ...patch, lastUpdated: today } : p)),
    );
  };

  const toggleArchivePatient = (id: string) => {
    setPatients((prev) =>
      prev.map((p) =>
        p.id === id ? { ...p, status: p.status === 'Active' ? 'Archived' : 'Active' } : p,
      ),
    );
  };

  const deletePatient = (id: string) => {
    setPatients((prev) => prev.filter((p) => p.id !== id));
    if (selectedPatientId === id) {
      setSelectedPatientId('');
    }
  };

  const generateReportForAnalysis = (analysisId: string): ReportRecord => {
    const target = analyses[analysisId];
    let candidate = `RPT-${reportSeqRef.current}`;
    while (reports.some((r) => r.id === candidate)) {
      reportSeqRef.current += 1;
      candidate = `RPT-${reportSeqRef.current}`;
    }
    reportSeqRef.current += 1;
    const newReport: ReportRecord = {
      id: candidate,
      analysisId,
      patientId: target?.patient_id ?? null,
      generatedAt: `${new Date().toISOString().replace('T', ' ').slice(0, 16)} UTC`,
      status: 'Ready',
    };
    setReports((prev) => [newReport, ...prev]);
    setNotifications((prev) => [
      {
        id: `notif-rpt-${Date.now()}`,
        kind: 'report',
        title: `Report Ready — ${newReport.id}`,
        message: `Structured demonstration PDF preview ready for ${analysisId}.`,
        timestamp: newReport.generatedAt,
        read: false,
        linkTo: `/reports/${newReport.id}/preview`,
        linkLabel: 'Preview PDF',
      },
      ...prev,
    ]);
    return newReport;
  };

  const retryReport = (reportId: string) => {
    const ts = `${new Date().toISOString().replace('T', ' ').slice(0, 16)} UTC`;
    setReports((prev) =>
      prev.map((r) => (r.id === reportId ? { ...r, status: 'Ready', generatedAt: ts } : r)),
    );
  };

  const deleteReport = (reportId: string) => {
    setReports((prev) => prev.filter((r) => r.id !== reportId));
  };

  const markNotificationRead = (id: string) => {
    setNotifications((prev) => prev.map((n) => (n.id === id ? { ...n, read: true } : n)));
  };

  const markAllNotificationsRead = () => {
    setNotifications((prev) => prev.map((n) => ({ ...n, read: true })));
  };

  const updateAccountSettings = (patch: Partial<AccountSettingsState>) => {
    setAccountSettings((prev) => {
      const next = { ...prev, ...patch };
      if (patch.defaultMode || patch.preferredModel || patch.defaultXai) {
        setConfig((cfg) => ({
          ...cfg,
          mode: next.defaultMode,
          primary_model_id: next.preferredModel,
          model_ids:
            next.defaultMode === 'comparative'
              ? cfg.model_ids && cfg.model_ids.length >= 2
                ? cfg.model_ids
                : ['resnet18', 'densenet121', 'vgg16', 'davit_tiny']
              : [next.preferredModel],
          explanations: [next.defaultXai],
        }));
      }
      return next;
    });
  };

  const setModePreset = (mode: AnalysisRequest['mode']) => {
    setConfig((prev) => {
      if (mode === 'quick') {
        return {
          ...prev,
          mode,
          model_ids: [prev.primary_model_id],
          explanations: prev.explanations.includes('gradcam') ? ['gradcam'] : [],
          compute_attribution_proxy: false,
        };
      }
      if (mode === 'detailed') {
        const single = prev.model_ids && prev.model_ids.length > 0 ? prev.model_ids[0] : prev.primary_model_id;
        return {
          ...prev,
          mode,
          primary_model_id: single,
          model_ids: [single],
          explanations: prev.explanations.length > 0 ? prev.explanations.slice(0, 4) : ['gradcam', 'gradcam_plus'],
        };
      }
      return {
        ...prev,
        mode,
        model_ids:
          prev.model_ids && prev.model_ids.length >= 2
            ? prev.model_ids
            : ['resnet18', 'densenet121', 'vgg16', 'davit_tiny'],
        explanations: prev.explanations.length > 0 ? [prev.explanations[0]] : ['gradcam'],
      };
    });
  };

  const toggleModel = (modelId: ModelId) => {
    setConfig((prev) => {
      if (prev.mode === 'quick' || prev.mode === 'detailed') {
        return { ...prev, primary_model_id: modelId, model_ids: [modelId] };
      }
      const current = prev.model_ids ?? [];
      const exists = current.includes(modelId);
      const next = exists ? current.filter((m) => m !== modelId) : [...current, modelId];
      return {
        ...prev,
        primary_model_id: next[0] ?? prev.primary_model_id,
        model_ids: next,
      };
    });
  };

  const toggleExplanation = (tech: XAITechnique) => {
    setConfig((prev) => {
      if (prev.mode === 'quick' && tech !== 'gradcam') {
        return prev;
      }
      const exists = prev.explanations.includes(tech);
      const next = exists ? prev.explanations.filter((t) => t !== tech) : [...prev.explanations, tech];
      return {
        ...prev,
        explanations: next,
        compute_attribution_proxy: next.length === 0 ? false : prev.compute_attribution_proxy,
      };
    });
  };

  return (
    <StudioContext.Provider
      value={{
        upload,
        setUpload,
        resetUpload,
        activeJobId,
        setActiveJobId,
        linkageMode,
        setLinkageMode,
        selectedPatientId,
        setSelectedPatientId,
        newPatientAlias,
        setNewPatientAlias,
        newPatientAgeBand,
        setNewPatientAgeBand,
        config,
        setConfig,
        analyses,
        saveAnalysisRun,
        patients,
        addPatient,
        updatePatient,
        toggleArchivePatient,
        deletePatient,
        reports,
        generateReportForAnalysis,
        retryReport,
        deleteReport,
        notifications,
        unreadCount,
        markNotificationRead,
        markAllNotificationsRead,
        accountSettings,
        updateAccountSettings,
        setModePreset,
        toggleModel,
        toggleExplanation,
      }}
    >
      {children}
    </StudioContext.Provider>
  );
}

export function useStudio() {
  const ctx = useContext(StudioContext);
  if (!ctx) {
    throw new Error('useStudio must be used inside StudioProvider');
  }
  return ctx;
}
