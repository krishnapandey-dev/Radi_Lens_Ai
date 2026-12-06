import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { StudioProvider } from './context/StudioContext';
import { LandingPage } from './pages/LandingPage';
import { OverviewDashboardPage } from './pages/OverviewDashboardPage';
import { PendingPhase22Page } from './pages/PendingPhase22Page';
import { CreateAccountPage } from './pages/auth/CreateAccountPage';
import { PasswordRecoveryPage } from './pages/auth/PasswordRecoveryPage';
import { ResearchOnboardingPage } from './pages/auth/ResearchOnboardingPage';
import { SignInPage } from './pages/auth/SignInPage';
import { VerifyEmailPage } from './pages/auth/VerifyEmailPage';
import { ExperimentalSeverityPage } from './pages/results/ExperimentalSeverityPage';
import { LungSegmentationPage } from './pages/results/LungSegmentationPage';
import { ModelComparisonPage } from './pages/results/ModelComparisonPage';
import { ResultsExplainabilityPage } from './pages/results/ResultsExplainabilityPage';
import { StudioConfigurePage } from './pages/studio/StudioConfigurePage';
import { StudioReviewPage } from './pages/studio/StudioReviewPage';
import { StudioUploadPage } from './pages/studio/StudioUploadPage';

const queryClient = new QueryClient();

const DevPreviewPage = import.meta.env.DEV
  ? lazy(() => import('./pages/DevPreviewPage').then((m) => ({ default: m.DevPreviewPage })))
  : null;

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <StudioProvider>
        <BrowserRouter>
          <Routes>
            {/* Foundation: 7 screens */}
            <Route path="/" element={<LandingPage />} />
            <Route path="/auth/sign-in" element={<SignInPage />} />
            <Route path="/auth/create-account" element={<CreateAccountPage />} />
            <Route path="/auth/password-recovery" element={<PasswordRecoveryPage />} />
            <Route path="/auth/verify-email" element={<VerifyEmailPage />} />
            <Route path="/onboarding" element={<ResearchOnboardingPage />} />
            <Route path="/dashboard" element={<OverviewDashboardPage />} />

            {/* Core AI Experience: 7 screens */}
            <Route path="/studio/upload" element={<StudioUploadPage />} />
            <Route path="/studio/configure" element={<StudioConfigurePage />} />
            <Route path="/studio/review" element={<StudioReviewPage />} />
            <Route path="/results" element={<Navigate to="/results/ANL-2026-0842" replace />} />
            <Route path="/results/:analysisId" element={<ResultsExplainabilityPage />} />
            <Route path="/results/:analysisId/segmentation" element={<LungSegmentationPage />} />
            <Route path="/results/:analysisId/comparison" element={<ModelComparisonPage />} />
            <Route path="/results/:analysisId/severity" element={<ExperimentalSeverityPage />} />

            {/* Pending Phase 2.2 Routes: 12 screens */}
            <Route
              path="/patients"
              element={
                <PendingPhase22Page
                  title="Patient Registry"
                  stitchRef="radilens_patient_registry"
                  description="Pseudonymous patient record directory and search."
                />
              }
            />
            <Route
              path="/patients/new"
              element={
                <PendingPhase22Page
                  title="New Patient Record"
                  stitchRef="radilens_patient_form"
                  description="Create or edit a pseudonymous patient research record."
                />
              }
            />
            <Route
              path="/patients/:patientId"
              element={
                <PendingPhase22Page
                  title="Patient Profile"
                  stitchRef="radilens_patient_profile"
                  description="Longitudinal chest X-ray analyses and notes for a pseudonymous patient ID."
                />
              }
            />
            <Route
              path="/history"
              element={
                <PendingPhase22Page
                  title="Analysis History"
                  stitchRef="radilens_analysis_history"
                  description="Searchable history of prior chest X-ray analyses and statuses."
                />
              }
            />
            <Route
              path="/reports"
              element={
                <PendingPhase22Page
                  title="Report Center"
                  stitchRef="radilens_report_center"
                  description="Generated A4 PDF research summaries and export archive."
                />
              }
            />
            <Route
              path="/reports/:reportId/preview"
              element={
                <PendingPhase22Page
                  title="PDF Report Preview"
                  stitchRef="radilens_pdf_report_preview"
                  description="Printable A4 research report preview with provenance and limitations."
                />
              }
            />
            <Route
              path="/analytics"
              element={
                <PendingPhase22Page
                  title="Analytics Dashboard"
                  stitchRef="radilens_analytics_dashboard"
                  description="Aggregate model usage, prediction trends, and latency analytics."
                />
              }
            />
            <Route
              path="/models"
              element={
                <PendingPhase22Page
                  title="Model Library"
                  stitchRef="radilens_model_library"
                  description="Architecture specifications, checkpoints, and preprocessing provenance."
                />
              }
            />
            <Route
              path="/notifications"
              element={
                <PendingPhase22Page
                  title="Notifications"
                  stitchRef="radilens_notifications"
                  description="Pipeline completion alerts and system notices."
                />
              }
            />
            <Route
              path="/settings"
              element={
                <PendingPhase22Page
                  title="Account Settings"
                  stitchRef="radilens_account_settings"
                  description="Individual researcher profile, security, and preferences."
                />
              }
            />
            <Route
              path="/help"
              element={
                <PendingPhase22Page
                  title="Help, Methodology & Legal"
                  stitchRef="radilens_help_methodology_legal"
                  description="Scientific methodology documentation, privacy policy, and research-use terms."
                />
              }
            />
            <Route
              path="/system-states"
              element={
                <PendingPhase22Page
                  title="System & Error States"
                  stitchRef="radilens_system_error_states"
                  description="Dedicated reference views for network, timeout, and validation error states."
                />
              }
            />

            {/* Development-only layout preview route */}
            {DevPreviewPage && (
              <Route
                path="/dev/preview"
                element={
                  <Suspense fallback={<div className="p-lg text-body-sm text-text-muted">Loading preview…</div>}>
                    <DevPreviewPage />
                  </Suspense>
                }
              />
            )}

            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </StudioProvider>
    </QueryClientProvider>
  );
}

export default App;
