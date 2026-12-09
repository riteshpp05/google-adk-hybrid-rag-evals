interface CairnMarkProps {
  className?: string;
}

export function CairnMark({ className = "h-5 w-5" }: CairnMarkProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect x="7" y="4" width="10" height="4" rx="2" fill="currentColor" />
      <rect x="4.5" y="10" width="15" height="4" rx="2" fill="currentColor" opacity="0.72" />
      <rect x="2.5" y="16" width="19" height="4.25" rx="2.1" fill="currentColor" opacity="0.45" />
    </svg>
  );
}
