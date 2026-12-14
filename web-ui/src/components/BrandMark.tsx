/**
 * Brand mark: a rounded "U" with a dot escaping to the top right.
 * Two shapes only, so it stays crisp from 16 px to 96 px.
 */

type BrandMarkProps = {
  className?: string;
  /** Draw only the mark, without the rounded tile behind it. */
  plain?: boolean;
  title?: string;
};

export function BrandMark({ className, plain = false, title }: BrandMarkProps) {
  const gradientId = plain ? "ub-mark-plain" : "ub-mark-tile";

  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      className={className}
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
    >
      {title ? <title>{title}</title> : null}
      <defs>
        <linearGradient id={gradientId} x1="3" y1="2" x2="29" y2="30" gradientUnits="userSpaceOnUse">
          <stop stopColor="oklch(0.8 0.13 195)" />
          <stop offset="0.55" stopColor="oklch(0.66 0.19 280)" />
          <stop offset="1" stopColor="oklch(0.74 0.17 315)" />
        </linearGradient>
      </defs>
      {plain ? null : (
        <rect x="0.5" y="0.5" width="31" height="31" rx="9.5" fill={`url(#${gradientId})`} />
      )}
      <g
        stroke={plain ? `url(#${gradientId})` : "white"}
        strokeWidth="3.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M10.5 9.5v5.5a5.5 5.5 0 0 0 11 0V9.5" />
      </g>
      <circle cx="25.2" cy="8.4" r="2.4" fill={plain ? `url(#${gradientId})` : "white"} />
    </svg>
  );
}

export default BrandMark;
