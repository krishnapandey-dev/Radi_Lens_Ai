import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { StudioProvider } from './context/StudioContext';
import { LandingPage } from './pages/LandingPage';
import { OverviewDashboardPage } from './pages/OverviewDashboardPage';
import { SystemErrorStatesPage } from './pages/SystemErrorStatesPage';
import { AnalyticsDashboardPage } from './pages/analytics/AnalyticsDashboardPage';
import { CreateAccountPage } from './pages/auth/CreateAccountPage';
import { PasswordRecoveryPage } from './pages/auth/PasswordRecoveryPage';
import { ResearchOnboardingPage } from './pages/auth/ResearchOnboardingPage';
import { SignInPage } from './pages/auth/SignInPage';
import { VerifyEmailPage } from './pages/auth/VerifyEmailPage';
import { HelpMethodologyPage } from './pages/help/HelpMethodologyPage';
import { AnalysisHistoryPage } from './pages/history/AnalysisHistoryPage';
import { ModelLibraryPage } from './pages/model-library/ModelLibraryPage';
import { NotificationsPage } from './pages/notifications/NotificationsPage';
import { PatientFormPage } from './pages/patients/PatientFormPage';
import { PatientProfilePage } from './pages/patients/PatientProfilePage';
import { PatientRegistryPage } from './pages/patients/PatientRegistryPage';
import { PdfReportPreviewPage } from './pages/reports/PdfReportPreviewPage';
import { ReportCenterPage } from './pages/reports/ReportCenterPage';
import { ExperimentalSeverityPage } from './pages/results/ExperimentalSeverityPage';
import { LungSegmentationPage } from './pages/results/LungSegmentationPage';
import { ModelComparisonPage } from './pages/results/ModelComparisonPage';
import { ResultsExplainabilityPage } from './pages/results/ResultsExplainabilityPage';
import { AccountSettingsPage } from './pages/settings/AccountSettingsPage';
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

            {/* Phase 2.2 SaaS Interfaces: 12 screens */}
            <Route path="/patients" element={<PatientRegistryPage />} />
            <Route path="/patients/new" element={<PatientFormPage />} />
            <Route path="/patients/:patientId/edit" element={<PatientFormPage />} />
            <Route path="/patients/:patientId" element={<PatientProfilePage />} />
            <Route path="/history" element={<AnalysisHistoryPage />} />
            <Route path="/reports" element={<ReportCenterPage />} />
            <Route path="/reports/:reportId/preview" element={<PdfReportPreviewPage />} />
            <Route path="/analytics" element={<AnalyticsDashboardPage />} />
            <Route path="/models" element={<ModelLibraryPage />} />
            <Route path="/notifications" element={<NotificationsPage />} />
            <Route path="/settings" element={<AccountSettingsPage />} />
            <Route path="/help" element={<HelpMethodologyPage />} />
            <Route path="/system-states" element={<SystemErrorStatesPage />} />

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

            <Route path="*" element={<SystemErrorStatesPage initialState="notfound" />} />
          </Routes>
        </BrowserRouter>
      </StudioProvider>
    </QueryClientProvider>
  );
}

export default App;
