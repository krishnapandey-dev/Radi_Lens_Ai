export function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true" className="shrink-0">
      <rect x="2" y="2" width="28" height="28" rx="6" fill="#E0F2FE" stroke="#0369A1" strokeWidth="1.75" />
      <path d="M7 7H10M22 7H25M7 25H10M22 25H25" stroke="#0369A1" strokeWidth="1.5" strokeLinecap="round" />
      <path
        d="M14.5 9.5C12.2 10.2 9.5 13 9.5 17.5C9.5 20.5 11 22 13 22C14.2 22 14.8 21.2 14.8 19.5V9.5H14.5Z"
        fill="#FFFFFF"
        stroke="#0369A1"
        strokeWidth="1.25"
      />
      <path
        d="M17.5 9.5C19.8 10.2 22.5 13 22.5 17.5C22.5 20.5 21 22 19 22C17.8 22 17.2 21.2 17.2 19.5V9.5H17.5Z"
        fill="#FFFFFF"
        stroke="#0369A1"
        strokeWidth="1.25"
      />
      <circle cx="16" cy="16" r="4.5" fill="#0369A1" fillOpacity="0.14" stroke="#0369A1" strokeWidth="1.5" />
      <circle cx="16" cy="16" r="1.5" fill="#0D9488" />
    </svg>
  );
}
