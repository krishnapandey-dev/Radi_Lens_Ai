import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ProtectedRoute } from './components/auth/ProtectedRoute';
import { AuthProvider } from './context/AuthContext';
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
      <AuthProvider>
        <StudioProvider>
          <BrowserRouter>
            <Routes>
              {/* Public Landing & Supabase Authentication */}
              <Route path="/" element={<LandingPage />} />
              <Route path="/auth/sign-in" element={<SignInPage />} />
              <Route path="/auth/create-account" element={<CreateAccountPage />} />
              <Route path="/auth/password-recovery" element={<PasswordRecoveryPage />} />
              <Route path="/auth/verify-email" element={<VerifyEmailPage />} />
              <Route
                path="/onboarding"
                element={
                  <ProtectedRoute requireOnboarding={false}>
                    <ResearchOnboardingPage />
                  </ProtectedRoute>
                }
              />

              {/* Protected Workspace Routes */}
              <Route
                path="/dashboard"
                element={
                  <ProtectedRoute>
                    <OverviewDashboardPage />
                  </ProtectedRoute>
                }
              />

              {/* Core AI Experience */}
              <Route
                path="/studio/upload"
                element={
                  <ProtectedRoute>
                    <StudioUploadPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/studio/configure"
                element={
                  <ProtectedRoute>
                    <StudioConfigurePage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/studio/processing"
                element={
                  <ProtectedRoute>
                    <StudioReviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/studio/review"
                element={
                  <ProtectedRoute>
                    <StudioReviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results"
                element={
                  <ProtectedRoute>
                    <Navigate to="/history" replace />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results/:analysisId"
                element={
                  <ProtectedRoute>
                    <ResultsExplainabilityPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results/:analysisId/segmentation"
                element={
                  <ProtectedRoute>
                    <LungSegmentationPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results/:analysisId/comparison"
                element={
                  <ProtectedRoute>
                    <ModelComparisonPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results/:analysisId/severity"
                element={
                  <ProtectedRoute>
                    <ExperimentalSeverityPage />
                  </ProtectedRoute>
                }
              />

              {/* SaaS Interfaces */}
              <Route
                path="/patients"
                element={
                  <ProtectedRoute>
                    <PatientRegistryPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/patients/new"
                element={
                  <ProtectedRoute>
                    <PatientFormPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/patients/:patientId/edit"
                element={
                  <ProtectedRoute>
                    <PatientFormPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/patients/:patientId"
                element={
                  <ProtectedRoute>
                    <PatientProfilePage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/history"
                element={
                  <ProtectedRoute>
                    <AnalysisHistoryPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/reports"
                element={
                  <ProtectedRoute>
                    <ReportCenterPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/reports/:reportId/preview"
                element={
                  <ProtectedRoute>
                    <PdfReportPreviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/analytics"
                element={
                  <ProtectedRoute>
                    <AnalyticsDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/models"
                element={
                  <ProtectedRoute>
                    <ModelLibraryPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/notifications"
                element={
                  <ProtectedRoute>
                    <NotificationsPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/settings"
                element={
                  <ProtectedRoute>
                    <AccountSettingsPage />
                  </ProtectedRoute>
                }
              />
              <Route path="/help" element={<HelpMethodologyPage />} />
              <Route path="/system-states" element={<SystemErrorStatesPage />} />

              {DevPreviewPage && (
                <Route
                  path="/dev/preview"
                  element={
                    <Suspense
                      fallback={<div className="p-lg text-body-sm text-text-muted">Loading preview…</div>}
                    >
                      <DevPreviewPage />
                    </Suspense>
                  }
                />
              )}

              <Route path="*" element={<SystemErrorStatesPage initialState="notfound" />} />
            </Routes>
          </BrowserRouter>
        </StudioProvider>
      </AuthProvider>
    </QueryClientProvider>
  );
}

export default App;
