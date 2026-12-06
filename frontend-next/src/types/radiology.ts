export type ModelId = 'resnet18' | 'densenet121' | 'vgg16' | 'davit_tiny';

export type AnalysisMode = 'quick' | 'detailed' | 'comparative';

export type XAITechnique = 'gradcam' | 'gradcam_plus' | 'lime' | 'shap';

export type SuitabilityOutcome = 'ACCEPTED' | 'REJECTED' | 'UNCERTAIN';

export interface EngineLimits {
  maxImageBytes: number;
  maxImageWidth: number;
  maxImageHeight: number;
  maxImagePixels: number;
  maxSelectedModels: number;
  maxExplanationCombinations: number;
  minLimeSamples: number;
  maxLimeSamples: number;
  defaultLimeSamples: number;
  minShapEvals: number;
  maxShapEvals: number;
  defaultShapEvals: number;
}

export interface PreprocessingSpec {
  input_size: [number, number];
  color_mode: 'RGB';
  resize_strategy: 'direct_bilinear' | 'resize_256_center_crop_224';
  normalize_mean: [number, number, number];
  normalize_std: [number, number, number];
  provenance: 'provisional' | 'verified_from_training' | 'research_override';
  notes: string;
}

export interface ValidationResult {
  valid: boolean;
  detected_format: string | null;
  encoded_width: number | null;
  encoded_height: number | null;
  original_width: number | null;
  original_height: number | null;
  color_mode: string | null;
  file_size_bytes: number | null;
  exif_transposed: boolean;
  error: string | null;
}

export interface SuitabilityResult {
  outcome: SuitabilityOutcome;
  permitted_to_proceed: boolean;
  assessment_method: string;
  verifier_model_version: string | null;
  verifier_weight_source: string | null;
  verifier_license: string | null;
  verifier_scores: Record<string, number> | null;
  verifier_thresholds: Record<string, number> | null;
  original_dimensions: [number, number] | null;
  assessment_dimensions: [number, number] | null;
  downsampled_for_assessment: boolean;
  reasons: string[];
  technical_metrics: Record<string, number>;
  radiographic_verification_status: string;
  limitations: string[];
}

export interface ModelPrediction {
  model_id: ModelId;
  architecture: string;
  status: 'success' | 'failed';
  normal_probability: number | null;
  pneumonia_probability: number | null;
  predicted_class: 'NORMAL' | 'PNEUMONIA' | null;
  confidence: number | null;
  applied_threshold: number | null;
  threshold_source: string | null;
  threshold_semantics: string;
  latency_ms: number | null;
  model_version: string | null;
  device: string | null;
  used_lung_focused_input: boolean;
  actual_input_used: string;
  preprocessing_config: PreprocessingSpec | null;
  error: string | null;
}

export interface MaskQualityIndicators {
  dimensions_valid: boolean;
  values_finite: boolean;
  binary_valid: boolean;
  non_empty: boolean;
  left_lung_present: boolean;
  right_lung_present: boolean;
  left_lung_coverage: number;
  right_lung_coverage: number;
  combined_lung_coverage: number;
  lung_overlap_ratio: number;
  plausible_coverage: boolean;
  plausible_geometry: boolean;
  threshold_provenance: string;
  warnings: string[];
}

export interface SegmentationResult {
  status: 'success' | 'degraded' | 'failed' | 'skipped';
  architecture: string;
  model_input_size: [number, number];
  original_size: [number, number] | null;
  left_lung_supported: boolean;
  right_lung_supported: boolean;
  threshold: number;
  latency_ms: number | null;
  quality: MaskQualityIndicators | null;
  error: string | null;
}

export interface ExplanationResult {
  model_id: ModelId;
  technique: XAITechnique;
  status: 'success' | 'failed';
  explained_target_class: 'NORMAL' | 'PNEUMONIA';
  target_class_index: 0 | 1;
  model_version: string | null;
  preprocessing_provenance: string | null;
  attribution_type: 'non_negative_activation' | 'signed_contribution';
  heatmap_shape: [number, number] | null;
  min_score: number | null;
  max_score: number | null;
  mean_abs_score: number | null;
  execution_time_ms: number | null;
  observed_region_coverage: number | null;
  surrogate_fidelity: Record<string, number> | null;
  quality_metrics: Record<string, number | string> | null;
  scientific_limitations: string[];
  attribution_disclaimer: string;
  error: string | null;
}

export interface AttributionCoverageProxyResult {
  experimental: boolean;
  methodology_verified: boolean;
  model_id: ModelId;
  technique: XAITechnique;
  target_class: string;
  normalization: string;
  threshold: number;
  attribution_lung_coverage_fraction: number;
  disclaimer: string;
}

export interface SeverityResult {
  status: 'success' | 'unavailable' | 'failed';
  experimental: boolean;
  methodology: string;
  methodology_verified: boolean;
  affected_lung_percentage: number | null;
  rale_inspired_score_out_of_16: number | null;
  severity_category: string;
  candidate_mask_source: string | null;
  attribution_proxy: AttributionCoverageProxyResult | null;
  limitations: string[];
  error: string | null;
}

export interface ModelComparison {
  models_requested: ModelId[];
  successful_models: ModelId[];
  failed_models: Record<string, string>;
  unanimous_agreement: boolean | null;
  consensus_prediction: string | null;
  vote_counts: Record<string, number>;
  pneumonia_probability_min: number | null;
  pneumonia_probability_max: number | null;
  disagreement_summary: string | null;
  note: string;
}

/** Strictly aligned with backend/schemas.py AnalysisRequest without client-side security overrides. */
export interface AnalysisRequest {
  mode: AnalysisMode;
  model_ids: ModelId[] | null;
  primary_model_id: ModelId;
  explanations: XAITechnique[];
  run_segmentation: boolean;
  use_lung_focused_input: boolean;
  target_class_index: 0 | 1 | null;
  save_artifacts: boolean;
  compute_attribution_proxy: boolean;
  attribution_proxy_threshold: number;
}

export interface AnalysisResponse {
  request_id: string;
  mode: AnalysisMode;
  status: 'success' | 'partial_success' | 'failed';
  timestamp_utc: string;
  device_used: string;
  unvalidated_research_output: boolean;
  validation: ValidationResult;
  suitability: SuitabilityResult | null;
  segmentation: SegmentationResult | null;
  segmentation_fallback_applied: boolean;
  predictions: Partial<Record<ModelId, ModelPrediction>>;
  comparison: ModelComparison | null;
  explanations: ExplanationResult[];
  severity: SeverityResult | null;
  operations_summary: Record<string, string[]>;
  total_latency_ms: number;
  errors: string[];
  warnings: string[];
  /** Frontend metadata for demo labeling and patient linkage. */
  demo_label: 'Illustrative Demo Output';
  patient_id: string | null;
  image_preview_url?: string;
}

export type PatientStatus = 'Active' | 'Archived';

export interface MockPatientRecord {
  id: string;
  ageBand: string;
  sex: 'F' | 'M' | 'Unspecified';
  cohort?: string;
  status: PatientStatus;
  createdAt: string;
  priorAnalyses: number;
  lastUpdated: string;
  notes: string;
}

export interface ReportRecord {
  id: string;
  analysisId: string;
  patientId: string | null;
  generatedAt: string;
  status: 'Ready' | 'Failed';
}

export interface NotificationItem {
  id: string;
  kind: 'completed' | 'report' | 'rejected' | 'partial';
  title: string;
  message: string;
  timestamp: string;
  read: boolean;
  linkTo?: string;
  linkLabel?: string;
}

export interface AccountSettingsState {
  displayName: string;
  email: string;
  institution: string;
  researchRole: string;
  defaultMode: AnalysisMode;
  preferredModel: ModelId;
  defaultXai: XAITechnique;
  notifyAnalysisComplete: boolean;
  notifyDisagreement: boolean;
  notifyReportReady: boolean;
}

export interface ActivityLogEntry {
  id: string;
  timestampUtc: string;
  event: string;
  context: string;
  status: 'Verified' | 'Completed' | 'Saved';
}

export interface ClassifierInfo {
  id: ModelId;
  name: string;
  architecture: string;
  summary: string;
  defaultThreshold: number;
  inputSize: string;
}

export interface XAIMethodInfo {
  id: XAITechnique;
  name: string;
  attributionType: 'non_negative_activation' | 'signed_contribution';
  summary: string;
  supportedInQuick: boolean;
}
