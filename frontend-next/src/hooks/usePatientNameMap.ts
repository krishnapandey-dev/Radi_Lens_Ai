import { useQuery } from '@tanstack/react-query';
import { useMemo } from 'react';
import { useAuth } from '../context/AuthContext';
import { listBackendPatients } from '../services/apiClient';
import type { BackendPatientRecord } from '../types/radiology';

export function usePatientNameMap() {
  const { user } = useAuth();
  const query = useQuery({
    queryKey: ['patients', user?.id, 'lookup'],
    queryFn: ({ signal }) => listBackendPatients({ limit: 200, offset: 0, signal }),
    enabled: Boolean(user?.id),
    staleTime: 30_000,
  });

  const patientMap = useMemo(() => {
    const map = new Map<string, BackendPatientRecord>();
    for (const p of query.data?.items ?? []) {
      map.set(p.patient_id, p);
    }
    return map;
  }, [query.data?.items]);

  const getPatientDisplay = (patientId: string | null | undefined): string => {
    if (!patientId) return 'Standalone';
    const rec = patientMap.get(patientId);
    if (!rec) return patientId;
    return rec.full_name?.trim() || 'Name not recorded';
  };

  return {
    patients: query.data?.items ?? [],
    patientMap,
    getPatientDisplay,
  };
}
