import { useQuery } from '@tanstack/react-query';
import { useAuth } from '../context/AuthContext';
import { ApiError, fetchAnalysisJob, fetchArtifactManifest } from '../services/apiClient';

export function useAnalysisWithArtifacts(analysisId: string | undefined) {
  const { user } = useAuth();

  const jobQuery = useQuery({
    queryKey: ['analysis', user?.id, analysisId],
    queryFn: ({ signal }) => fetchAnalysisJob(analysisId as string, signal),
    enabled: Boolean(user?.id && analysisId),
    retry: (failureCount, error) => {
      if (error instanceof ApiError && (error.status === 401 || error.status === 403 || error.status === 404)) {
        return false;
      }
      return failureCount < 2;
    },
    refetchInterval: (query) => {
      if (query.state.error) return false;
      const status = query.state.data?.job_status;
      if (status === 'queued' || status === 'running') {
        return 1500;
      }
      return false;
    },
  });

  const job = jobQuery.data ?? null;
  const terminalOk = job?.job_status === 'completed' || job?.job_status === 'partial_success';

  const manifestQuery = useQuery({
    queryKey: ['analysis-artifacts', user?.id, analysisId],
    queryFn: ({ signal }) => fetchArtifactManifest(analysisId as string, signal),
    enabled: Boolean(user?.id && analysisId && terminalOk),
  });

  return {
    job,
    result: job?.result ?? null,
    artifacts: manifestQuery.data?.artifacts ?? [],
    isLoading: jobQuery.isLoading,
    isArtifactsLoading: manifestQuery.isLoading,
    error: jobQuery.error instanceof ApiError ? jobQuery.error : null,
    refetch: () => {
      void jobQuery.refetch();
      if (terminalOk) void manifestQuery.refetch();
    },
  };
}
