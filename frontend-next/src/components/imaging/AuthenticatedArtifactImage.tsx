import { Loader2 } from 'lucide-react';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';

interface AuthenticatedArtifactImageProps {
  url: string | null | undefined;
  alt: string;
  className?: string;
  emptyLabel?: string;
}

export function AuthenticatedArtifactImage({
  url,
  alt,
  className = 'w-full h-full object-contain',
  emptyLabel = 'Artifact not generated',
}: AuthenticatedArtifactImageProps) {
  const { objectUrl, loading, error } = useAuthenticatedImage(url);

  if (!url) {
    return (
      <div className="w-full h-full flex items-center justify-center text-body-sm text-text-muted p-md text-center">
        {emptyLabel}
      </div>
    );
  }

  if (loading) {
    return (
      <div className="w-full h-full flex items-center justify-center text-text-muted">
        <Loader2 className="w-6 h-6 animate-spin" aria-hidden="true" />
      </div>
    );
  }

  if (error || !objectUrl) {
    return (
      <div className="w-full h-full flex items-center justify-center text-body-sm text-error p-md text-center">
        {error || 'Unable to load authenticated artifact.'}
      </div>
    );
  }

  return <img src={objectUrl} alt={alt} className={className} />;
}
