import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import type {
  AnalysisRequest,
  ModelId,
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
  validationSource?: 'auto_policy' | 'human_reviewer' | 'pending';
  validationMethod?: string | null;
  validationPolicyVersion?: string | null;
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
  newPatientName: string;
  setNewPatientName: React.Dispatch<React.SetStateAction<string>>;
  newPatientAge: string;
  setNewPatientAge: React.Dispatch<React.SetStateAction<string>>;
  newPatientGender: 'Female' | 'Male' | 'Other' | 'Unspecified';
  setNewPatientGender: React.Dispatch<React.SetStateAction<'Female' | 'Male' | 'Other' | 'Unspecified'>>;
  newPatientAlias: string;
  setNewPatientAlias: React.Dispatch<React.SetStateAction<string>>;
  newPatientAgeBand: string;
  setNewPatientAgeBand: React.Dispatch<React.SetStateAction<string>>;
  config: AnalysisRequest;
  setConfig: React.Dispatch<React.SetStateAction<AnalysisRequest>>;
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
  validationSource: 'pending',
  validationMethod: null,
  validationPolicyVersion: null,
  isUploading: false,
  uploadError: null,
  reviewerAcknowledged: false,
};

const DEFAULT_CONFIG: AnalysisRequest = {
  mode: 'quick',
  model_ids: ['davit_tiny'],
  primary_model_id: 'davit_tiny',
  explanations: ['gradcam'],
  run_segmentation: false,
  use_lung_focused_input: false,
  target_class_index: null,
  save_artifacts: true,
  compute_attribution_proxy: false,
  attribution_proxy_threshold: 0.5,
};

const StudioContext = createContext<StudioContextValue | null>(null);

export function StudioProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const [upload, setUpload] = useState<UploadedImageState>(EMPTY_UPLOAD);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [linkageMode, setLinkageMode] = useState<PatientLinkageMode>('standalone');
  const [selectedPatientId, setSelectedPatientId] = useState('');
  const [newPatientName, setNewPatientName] = useState('');
  const [newPatientAge, setNewPatientAge] = useState('');
  const [newPatientGender, setNewPatientGender] = useState<'Female' | 'Male' | 'Other' | 'Unspecified'>('Unspecified');
  const [newPatientAlias, setNewPatientAlias] = useState('PT-0501');
  const [newPatientAgeBand, setNewPatientAgeBand] = useState('40–49');
  const [config, setConfig] = useState<AnalysisRequest>(DEFAULT_CONFIG);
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

  const setModePreset = (mode: AnalysisRequest['mode']) => {
    setConfig((prev) => {
      if (mode === 'quick') {
        return {
          ...prev,
          mode: 'quick',
          model_ids: [prev.primary_model_id],
          explanations: prev.explanations.includes('gradcam') ? ['gradcam'] : [],
          compute_attribution_proxy: false,
        };
      }
      if (mode === 'detailed') {
        return {
          ...prev,
          mode: 'detailed',
          model_ids: [prev.primary_model_id],
          explanations: prev.explanations.length > 0 ? prev.explanations : ['gradcam'],
        };
      }
      const nextModels: ModelId[] =
        prev.model_ids && prev.model_ids.length >= 2
          ? prev.model_ids
          : ['resnet18', 'densenet121', 'vgg16', 'davit_tiny'];
      return {
        ...prev,
        mode: 'comparative',
        model_ids: nextModels,
        primary_model_id: nextModels.includes(prev.primary_model_id)
          ? prev.primary_model_id
          : nextModels[0],
      };
    });
  };

  const toggleModel = (modelId: ModelId) => {
    setConfig((prev) => {
      if (prev.mode !== 'comparative') {
        return {
          ...prev,
          primary_model_id: modelId,
          model_ids: [modelId],
        };
      }
      const cur = prev.model_ids ?? [];
      const exists = cur.includes(modelId);
      const next = exists ? cur.filter((m) => m !== modelId) : [...cur, modelId];
      if (next.length === 0) return prev;
      return {
        ...prev,
        model_ids: next,
        primary_model_id: next.includes(prev.primary_model_id) ? prev.primary_model_id : next[0],
      };
    });
  };

  const toggleExplanation = (tech: XAITechnique) => {
    setConfig((prev) => {
      if (prev.mode === 'quick' && tech !== 'gradcam') return prev;
      const exists = prev.explanations.includes(tech);
      const next = exists
        ? prev.explanations.filter((t) => t !== tech)
        : [...prev.explanations, tech];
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
        newPatientName,
        setNewPatientName,
        newPatientAge,
        setNewPatientAge,
        newPatientGender,
        setNewPatientGender,
        newPatientAlias,
        setNewPatientAlias,
        newPatientAgeBand,
        setNewPatientAgeBand,
        config,
        setConfig,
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
