import { createContext, useContext, useState, type ReactNode } from 'react';
import { DEMO_ANALYSES } from '../data/mockData';
import type { AnalysisRequest, AnalysisResponse, ModelId, XAITechnique } from '../types/radiology';

export type PatientLinkageMode = 'standalone' | 'existing' | 'new';

export interface UploadedImageState {
  sourceType: 'demo' | 'file' | 'rejected_demo';
  fileName: string;
  format: 'JPEG' | 'PNG' | 'UNSUPPORTED';
  sizeBytes: number;
  width: number;
  height: number;
  previewUrl: string | null;
  validationError: string | null;
  sha256Preview: string;
  reviewerAcknowledged: boolean;
}

interface StudioContextValue {
  upload: UploadedImageState;
  setUpload: React.Dispatch<React.SetStateAction<UploadedImageState>>;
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
  setModePreset: (mode: AnalysisRequest['mode']) => void;
  toggleModel: (modelId: ModelId) => void;
  toggleExplanation: (tech: XAITechnique) => void;
}

const DEFAULT_UPLOAD: UploadedImageState = {
  sourceType: 'demo',
  fileName: 'cxr_frontal_pa_demo.png',
  format: 'PNG',
  sizeBytes: 5_054_464,
  width: 2048,
  height: 2048,
  previewUrl: null,
  validationError: null,
  sha256Preview: 'sha256:9f4a...c21e',
  reviewerAcknowledged: true,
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
  const [upload, setUpload] = useState<UploadedImageState>(DEFAULT_UPLOAD);
  const [linkageMode, setLinkageMode] = useState<PatientLinkageMode>('existing');
  const [selectedPatientId, setSelectedPatientId] = useState('PT-0492');
  const [newPatientAlias, setNewPatientAlias] = useState('PT-0501');
  const [newPatientAgeBand, setNewPatientAgeBand] = useState('40–49');
  const [config, setConfig] = useState<AnalysisRequest>(DEFAULT_CONFIG);
  const [analyses, setAnalyses] = useState<Record<string, AnalysisResponse>>(DEMO_ANALYSES);

  const saveAnalysisRun = (res: AnalysisResponse) => {
    setAnalyses((prev) => ({ [res.request_id]: res, ...prev }));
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
