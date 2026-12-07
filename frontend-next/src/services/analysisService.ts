import { CLASSIFIERS, DEMO_ANALYSES, ENGINE_LIMITS, MOCK_PATIENTS } from '../mocks/mockData';
import type {
  AnalysisRequest,
  AnalysisResponse,
  ExplanationResult,
  MockPatientRecord,
  ModelId,
  ModelPrediction,
  XAITechnique,
} from '../types/radiology';

export interface ImageFileValidation {
  valid: boolean;
  error: string | null;
  format: 'JPEG' | 'PNG' | null;
  width: number | null;
  height: number | null;
  sizeBytes: number;
}

export interface ConfigValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  selectedModels: ModelId[];
  combinationCount: number;
}

export interface StudioPrerequisiteCheck {
  valid: boolean;
  issues: string[];
}

export function validateStudioPrerequisites(params: {
  upload: {
    sourceType: 'demo' | 'file' | 'rejected_demo' | 'empty';
    uploadId?: string | null;
    fileName?: string;
    format: 'JPEG' | 'PNG' | 'UNSUPPORTED';
    validationError: string | null;
    reviewStatus?: string | null;
    reviewerAcknowledged: boolean;
  };
  linkageMode: 'standalone' | 'existing' | 'new';
  selectedPatientId: string;
  newPatientAlias: string;
  patients: Array<{ id?: string; patient_id?: string }>;
  config: AnalysisRequest;
}): StudioPrerequisiteCheck {
  const issues: string[] = [];
  const { upload, linkageMode, selectedPatientId, newPatientAlias, patients, config } = params;

  if (
    upload.sourceType === 'empty' ||
    !upload.uploadId ||
    upload.validationError !== null ||
    upload.format === 'UNSUPPORTED' ||
    upload.sourceType === 'rejected_demo'
  ) {
    issues.push('Upload a valid JPEG or PNG frontal chest radiograph to the server first.');
  }

  if (linkageMode === 'existing') {
    if (
      !selectedPatientId ||
      !patients.some((p) => (p.id ?? p.patient_id) === selectedPatientId)
    ) {
      issues.push('Select an active pseudonymous patient record or switch to standalone mode.');
    }
  } else if (linkageMode === 'new') {
    if (!/^[A-Z]{2,4}-\d{3,6}$/.test(newPatientAlias.trim().toUpperCase())) {
      issues.push('Enter a valid pseudonymous patient ID (e.g., PT-0501) for new patient linkage.');
    }
  }

  const reqCheck = validateAnalysisRequest(config);
  if (!reqCheck.valid) {
    issues.push(...reqCheck.errors);
  }

  return { valid: issues.length === 0, issues };
}

let nextAnalysisSequence = 1000;

export async function listMockPatients(): Promise<MockPatientRecord[]> {
  return MOCK_PATIENTS;
}

export async function listMockAnalyses(): Promise<AnalysisResponse[]> {
  return Object.values(DEMO_ANALYSES);
}

export async function getMockAnalysisById(analysisId: string): Promise<AnalysisResponse | null> {
  return DEMO_ANALYSES[analysisId] ?? null;
}

export function validateImageMetadata(
  file: File,
  width: number,
  height: number
): ImageFileValidation {
  const isJpeg = file.type === 'image/jpeg' || /\.(jpe?g)$/i.test(file.name);
  const isPng = file.type === 'image/png' || /\.png$/i.test(file.name);
  if (!isJpeg && !isPng) {
    return {
      valid: false,
      error: `Unsupported file type (${file.name}). Only JPEG and PNG frontal chest radiographs are permitted.`,
      format: null,
      width,
      height,
      sizeBytes: file.size,
    };
  }
  const format = isJpeg ? 'JPEG' : 'PNG';

  if (file.size > ENGINE_LIMITS.maxImageBytes) {
    return {
      valid: false,
      error: `File exceeds the 25 MiB limit (${(file.size / (1024 * 1024)).toFixed(2)} MiB).`,
      format,
      width,
      height,
      sizeBytes: file.size,
    };
  }
  if (width > ENGINE_LIMITS.maxImageWidth || height > ENGINE_LIMITS.maxImageHeight) {
    return {
      valid: false,
      error: `Image dimensions (${width}×${height} px) exceed the 8192×8192 px ceiling.`,
      format,
      width,
      height,
      sizeBytes: file.size,
    };
  }
  if (width * height > ENGINE_LIMITS.maxImagePixels) {
    return {
      valid: false,
      error: `Image pixel count (${((width * height) / 1e6).toFixed(1)} MP) exceeds the 40 MP ceiling.`,
      format,
      width,
      height,
      sizeBytes: file.size,
    };
  }
  if (width < 32 || height < 32) {
    return {
      valid: false,
      error: `Image dimensions (${width}×${height} px) are too small for radiograph analysis.`,
      format,
      width,
      height,
      sizeBytes: file.size,
    };
  }

  return {
    valid: true,
    error: null,
    format,
    width,
    height,
    sizeBytes: file.size,
  };
}

export function validateAnalysisRequest(req: AnalysisRequest): ConfigValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];
  const selectedModels: ModelId[] =
    req.model_ids && req.model_ids.length > 0 ? req.model_ids : [req.primary_model_id];

  if (selectedModels.length === 0) {
    errors.push('Select at least one classifier.');
  }
  if (selectedModels.length > ENGINE_LIMITS.maxSelectedModels) {
    errors.push(`Maximum ${ENGINE_LIMITS.maxSelectedModels} classifiers allowed.`);
  }

  if (req.use_lung_focused_input && !req.run_segmentation) {
    errors.push('Lung-focused classification input requires lung segmentation to be enabled.');
  }

  if (req.mode === 'quick') {
    if (selectedModels.length !== 1) {
      errors.push('Quick mode executes exactly one classifier.');
    }
    const disallowed = req.explanations.filter((t) => t !== 'gradcam');
    if (disallowed.length > 0) {
      errors.push(`Quick mode supports only optional Grad-CAM (invalid: ${disallowed.join(', ')}).`);
    }
    if (req.compute_attribution_proxy) {
      errors.push('Quick mode does not support the experimental attribution coverage proxy.');
    }
  }

  if (req.mode === 'detailed' && selectedModels.length !== 1) {
    errors.push('Detailed mode analyzes a single classifier.');
  }

  if (req.mode === 'comparative' && selectedModels.length < 2) {
    errors.push('Comparative mode requires at least 2 classifiers (up to 4).');
  }

  if (req.compute_attribution_proxy) {
    if (!req.run_segmentation) {
      errors.push('Experimental attribution coverage proxy requires lung segmentation.');
    }
    if (req.explanations.length === 0) {
      errors.push('Experimental attribution coverage proxy requires at least one compatible XAI method.');
    }
    if (req.attribution_proxy_threshold <= 0 || req.attribution_proxy_threshold >= 1) {
      errors.push('Attribution proxy threshold must be strictly between 0 and 1.');
    }
  }

  const combinationCount = selectedModels.length * req.explanations.length;
  if (combinationCount > ENGINE_LIMITS.maxExplanationCombinations) {
    errors.push(
      `Workload limit exceeded: ${selectedModels.length} models × ${req.explanations.length} XAI methods = ${combinationCount} combinations (max ${ENGINE_LIMITS.maxExplanationCombinations}).`
    );
  }

  if (req.explanations.includes('lime') || req.explanations.includes('shap')) {
    warnings.push('Perturbation-based XAI (LIME/SHAP) uses bounded CPU budgets in production.');
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    selectedModels,
    combinationCount,
  };
}

export interface SimulatedRunInput {
  request: AnalysisRequest;
  patientId: string | null;
  imageMeta: {
    width: number;
    height: number;
    sizeBytes: number;
    format: 'JPEG' | 'PNG';
    previewUrl?: string;
  };
  simulatePartialSuccess?: boolean;
}

/**
 * Generates an explicitly labeled demonstration AnalysisResponse matching backend/schemas.py.
 * Replace with real FastAPI client calls in Phase 5.
 */
export function buildSimulatedAnalysisResponse(input: SimulatedRunInput): AnalysisResponse {
  const { request, patientId, imageMeta, simulatePartialSuccess } = input;
  const models: ModelId[] =
    request.model_ids && request.model_ids.length > 0
      ? request.model_ids
      : [request.primary_model_id];

  const baseScores: Record<ModelId, number> = {
    densenet121: 0.842,
    resnet18: 0.781,
    davit_tiny: 0.714,
    vgg16: 0.44,
  };

  const predictions: Partial<Record<ModelId, ModelPrediction>> = {};
  const successfulModels: ModelId[] = [];
  const failedModels: Record<string, string> = {};

  models.forEach((mid) => {
    const info = CLASSIFIERS.find((c) => c.id === mid)!;
    const pneu = baseScores[mid];
    const norm = Number((1 - pneu).toFixed(3));
    const predClass = pneu >= 0.5 ? 'PNEUMONIA' : 'NORMAL';
    predictions[mid] = {
      model_id: mid,
      architecture: info.architecture,
      status: 'success',
      normal_probability: norm,
      pneumonia_probability: pneu,
      predicted_class: predClass,
      confidence: predClass === 'PNEUMONIA' ? pneu : norm,
      applied_threshold: 0.5,
      threshold_source: 'provisional_default',
      threshold_semantics:
        'Predicted class is PNEUMONIA when P(PNEUMONIA) >= 0.50. Demonstration score only, not clinical certainty.',
      latency_ms: mid === 'resnet18' ? 198 : mid === 'densenet121' ? 312 : mid === 'vgg16' ? 284 : 405,
      model_version: 'v2.1.0-demo',
      device: 'cpu',
      used_lung_focused_input: request.use_lung_focused_input,
      actual_input_used: request.use_lung_focused_input ? 'lung_focused_image' : 'original_image',
      preprocessing_config: null,
      error: null,
    };
    successfulModels.push(mid);
  });

  const explanations: ExplanationResult[] = [];
  models.forEach((mid) => {
    request.explanations.forEach((tech: XAITechnique) => {
      if (explanations.length >= ENGINE_LIMITS.maxExplanationCombinations) return;
      const targetIdx =
        request.target_class_index ??
        (predictions[mid]?.predicted_class === 'PNEUMONIA' ? 1 : 0);
      const isSigned = tech === 'lime' || tech === 'shap';
      explanations.push({
        model_id: mid,
        technique: tech,
        status: 'success',
        explained_target_class: targetIdx === 1 ? 'PNEUMONIA' : 'NORMAL',
        target_class_index: targetIdx,
        model_version: 'v2.1.0-demo',
        preprocessing_provenance: '224×224 Direct Bilinear (Demo)',
        attribution_type: isSigned ? 'signed_contribution' : 'non_negative_activation',
        heatmap_shape: [224, 224],
        min_score: isSigned ? -0.58 : 0.0,
        max_score: isSigned ? 0.76 : 0.92,
        mean_abs_score: 0.21,
        execution_time_ms: tech === 'gradcam' ? 184 : tech === 'gradcam_plus' ? 210 : tech === 'lime' ? 1420 : 1860,
        observed_region_coverage: 1.0,
        surrogate_fidelity: tech === 'lime' ? { r2_score: 0.81 } : tech === 'shap' ? { additivity_error: 0.012 } : null,
        quality_metrics: { alignment: '100% observed' },
        scientific_limitations: [
          'Demonstration attribution output only; does not represent confirmed pathology.',
        ],
        attribution_disclaimer:
          'Attribution maps explain model behavior. They are not confirmed lesion boundaries or clinical diagnoses.',
        error: null,
      });
    });
  });

  const votes = {
    PNEUMONIA: successfulModels.filter((m) => predictions[m]?.predicted_class === 'PNEUMONIA').length,
    NORMAL: successfulModels.filter((m) => predictions[m]?.predicted_class === 'NORMAL').length,
  };
  const probs = successfulModels.map((m) => predictions[m]?.pneumonia_probability ?? 0);

  nextAnalysisSequence += 1;
  const requestId = `ANL-DEMO-${nextAnalysisSequence}`;

  return {
    request_id: requestId,
    mode: request.mode,
    status: simulatePartialSuccess ? 'partial_success' : 'success',
    timestamp_utc: new Date().toISOString(),
    device_used: 'cpu',
    unvalidated_research_output: false,
    demo_label: 'Illustrative Demo Output',
    patient_id: patientId,
    image_preview_url: imageMeta.previewUrl,
    validation: {
      valid: true,
      detected_format: imageMeta.format,
      encoded_width: imageMeta.width,
      encoded_height: imageMeta.height,
      original_width: imageMeta.width,
      original_height: imageMeta.height,
      color_mode: 'L',
      file_size_bytes: imageMeta.sizeBytes,
      exif_transposed: false,
      error: null,
    },
    suitability: {
      outcome: 'ACCEPTED',
      permitted_to_proceed: true,
      assessment_method: 'torchxrayvision_xinario_resnet50_view_screening_demo',
      verifier_model_version: 'TorchXRayVision xinario ResNet-50 ViewModel (View-Only Demo)',
      verifier_weight_source: 'Simulated frontend preview (weights not verified in browser)',
      verifier_license: 'Apache-2.0 / Research',
      verifier_scores: { uncalibrated_frontal_score: 0.97, uncalibrated_lateral_score: 0.03 },
      verifier_thresholds: null,
      original_dimensions: [imageMeta.width, imageMeta.height],
      assessment_dimensions: [
        Math.min(1024, imageMeta.width),
        Math.min(1024, imageMeta.height),
      ],
      downsampled_for_assessment: Math.max(imageMeta.width, imageMeta.height) > 1024,
      reasons: [
        'View-only frontal screening simulated alongside demo reviewer acknowledgment.',
      ],
      technical_metrics: { gray_mean: 119.2, gray_std: 52.1 },
      radiographic_verification_status: 'DEMO_SCREENED_FRONTAL_NOT_AUTONOMOUS',
      limitations: [
        'The frontal-view verifier does not autonomously establish radiograph identity; trusted reviewer confirmation and server-side gating are required in production.',
      ],
    },
    segmentation: request.run_segmentation
      ? {
          status: simulatePartialSuccess ? 'degraded' : 'success',
          architecture: 'torchxrayvision.baseline_models.chestx_det.PSPNet',
          model_input_size: [512, 512],
          original_size: [imageMeta.width, imageMeta.height],
          left_lung_supported: true,
          right_lung_supported: true,
          threshold: 0.5,
          latency_ms: 145,
          quality: {
            dimensions_valid: true,
            values_finite: true,
            binary_valid: true,
            non_empty: true,
            left_lung_present: true,
            right_lung_present: true,
            left_lung_coverage: 0.201,
            right_lung_coverage: 0.212,
            combined_lung_coverage: 0.413,
            lung_overlap_ratio: simulatePartialSuccess ? 0.23 : 0.014,
            plausible_coverage: true,
            plausible_geometry: !simulatePartialSuccess,
            threshold_provenance: 'Provisional technical indicators (Demo).',
            warnings: simulatePartialSuccess
              ? ['Simulated degraded mask geometry for UI state inspection.']
              : [],
          },
          error: null,
        }
      : {
          status: 'skipped',
          architecture: 'torchxrayvision.baseline_models.chestx_det.PSPNet',
          model_input_size: [512, 512],
          original_size: [imageMeta.width, imageMeta.height],
          left_lung_supported: true,
          right_lung_supported: true,
          threshold: 0.5,
          latency_ms: null,
          quality: null,
          error: null,
        },
    segmentation_fallback_applied: false,
    predictions,
    comparison:
      models.length >= 2
        ? {
            models_requested: models,
            successful_models: successfulModels,
            failed_models: failedModels,
            unanimous_agreement: votes.PNEUMONIA === 0 || votes.NORMAL === 0,
            consensus_prediction:
              votes.PNEUMONIA >= votes.NORMAL
                ? `PNEUMONIA (${votes.PNEUMONIA}/${models.length} votes)`
                : `NORMAL (${votes.NORMAL}/${models.length} votes)`,
            vote_counts: votes,
            pneumonia_probability_min: Math.min(...probs),
            pneumonia_probability_max: Math.max(...probs),
            disagreement_summary:
              votes.PNEUMONIA === 0 || votes.NORMAL === 0
                ? 'Unanimous model agreement on this demonstration run.'
                : `Partial disagreement: ${votes.PNEUMONIA} PNEUMONIA · ${votes.NORMAL} NORMAL`,
            note: 'Demonstration comparison output; not clinical consensus.',
          }
        : null,
    explanations,
    severity: request.compute_attribution_proxy && explanations.length > 0 && request.run_segmentation
      ? {
          status: 'unavailable',
          experimental: true,
          methodology: 'experimental_attribution_coverage_proxy_only',
          methodology_verified: false,
          affected_lung_percentage: null,
          rale_inspired_score_out_of_16: null,
          severity_category: 'UNAVAILABLE_EXPERIMENTAL',
          candidate_mask_source: null,
          attribution_proxy: {
            experimental: true,
            methodology_verified: false,
            model_id: explanations[0].model_id,
            technique: explanations[0].technique,
            target_class: explanations[0].explained_target_class,
            normalization: 'min_max_per_lung_mask',
            threshold: request.attribution_proxy_threshold,
            attribution_lung_coverage_fraction: 0.184,
            disclaimer:
              'Experimental attribution-coverage proxy only; NOT confirmed pneumonia lesion extent or clinical severity.',
          },
          limitations: [
            'Clinical severity and RALE scores remain Unavailable / Not Validated.',
          ],
          error: null,
        }
      : null,
    operations_summary: {
      succeeded: ['validation', 'suitability', 'classification'],
      ...(simulatePartialSuccess ? { degraded: ['segmentation'] } : {}),
    },
    total_latency_ms: 920,
    errors: [],
    warnings: simulatePartialSuccess
      ? ['Partial success demo: segmentation mask quality degraded.']
      : ['Illustrative demonstration output only.'],
  };
}
