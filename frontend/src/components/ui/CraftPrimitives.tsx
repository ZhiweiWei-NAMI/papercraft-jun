/** CraftPrimitives — tactile Japanese-zine papercraft UI kit (styling lives in src/index.css). */
import type { ButtonHTMLAttributes, CSSProperties, HTMLAttributes, ReactNode } from "react";
import { Eye, EyeOff } from "lucide-react";

const cx = (...parts: Array<string | false | null | undefined>) => parts.filter(Boolean).join(" ");
const pad2 = (n: number) => String(n).padStart(2, "0");

export interface PaperCardProps extends HTMLAttributes<HTMLDivElement> {
  tone?: "card" | "kraft" | "washi";
  flat?: boolean;
  lift?: boolean;
  as?: "div" | "section" | "article" | "aside";
}
export function PaperCard({ tone = "card", flat, lift, as: Tag = "div", className, ...rest }: PaperCardProps) {
  return <Tag className={cx("paper-card", tone !== "card" && `paper-card--${tone}`, flat && "paper-card--flat", lift && "paper-card--lift", className)} {...rest} />;
}

export interface InkButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "paper" | "primary" | "sage" | "ink" | "ghost";
  size?: "sm" | "md" | "lg" | "icon";
  icon?: ReactNode;
}
export function InkButton({ variant = "paper", size = "md", icon, className, children, type = "button", ...rest }: InkButtonProps) {
  return (
    <button type={type} className={cx("ink-btn", variant !== "paper" && `ink-btn--${variant}`, size !== "md" && `ink-btn--${size}`, className)} {...rest}>
      {icon}{children}
    </button>
  );
}

export interface StampBadgeProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: "vermilion" | "sage" | "ink";
  mono?: boolean;
  tilt?: number;
  icon?: ReactNode;
}
export function StampBadge({ tone = "vermilion", mono, tilt, icon, className, style, children, ...rest }: StampBadgeProps) {
  return (
    <span
      className={cx("stamp-badge", tone !== "vermilion" && `stamp-badge--${tone}`, mono && "stamp-badge--mono", className)}
      style={{ ...(tilt !== undefined ? ({ "--stamp-rot": `${tilt}deg` } as CSSProperties) : null), ...style }}
      {...rest}
    >
      {icon}{children}
    </span>
  );
}

export interface PressOption<T extends string> { value: T; label: ReactNode; icon?: ReactNode; }
export interface SegmentedPressSwitchProps<T extends string> {
  options: ReadonlyArray<PressOption<T>>;
  value: T;
  onChange: (value: T) => void;
  size?: "sm" | "md";
  showIndex?: boolean;
  "aria-label"?: string;
  className?: string;
}
export function SegmentedPressSwitch<T extends string>({ options, value, onChange, size = "md", showIndex, className, ...aria }: SegmentedPressSwitchProps<T>) {
  return (
    <div role="radiogroup" aria-label={aria["aria-label"]} className={cx("press-switch", size === "sm" && "press-switch--sm", className)}>
      {options.map((o, i) => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === value} className="press-switch__key" onClick={() => o.value !== value && onChange(o.value)}>
          {showIndex && <span className="press-switch__index">{pad2(i + 1)}</span>}
          {o.icon}{o.label}
        </button>
      ))}
    </div>
  );
}

export interface KraftSliderProps {
  label: ReactNode; value: number; min: number; max: number; step?: number;
  onChange: (v: number) => void; format?: (v: number) => string; disabled?: boolean; className?: string;
}
export function KraftSlider({ label, value, min, max, step = 1, onChange, format, disabled, className }: KraftSliderProps) {
  return (
    <label className={cx("kraft-slider", className)} style={disabled ? { opacity: 0.45 } : undefined}>
      <span className="kraft-slider__label">{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={(e) => onChange(Number(e.currentTarget.value))} style={{ "--pct": `${((value - min) / (max - min)) * 100}%` } as CSSProperties} />
      <span className="kraft-slider__value tabular">{format ? format(value) : value}</span>
    </label>
  );
}

export function InkToggle({ checked, onChange, label }: { checked: boolean; onChange: () => void; label: string }) {
  return <button type="button" role="switch" aria-checked={checked} aria-label={label} className="ink-toggle" onClick={onChange} />;
}

export interface LayerIndexTabProps {
  index: number; name: string; meta?: ReactNode; swatchHex?: string; thumbnail?: ReactNode;
  selected?: boolean; hidden?: boolean; onSelect?: () => void; onToggleVisibility?: () => void;
  onHover?: (hovering: boolean) => void; style?: CSSProperties;
}
export function LayerIndexTab({ index, name, meta, swatchHex, thumbnail, selected, hidden, onSelect, onToggleVisibility, onHover, style }: LayerIndexTabProps) {
  return (
    <div
      role="option" tabIndex={0} aria-selected={!!selected} data-hidden={!!hidden} className="layer-tab" style={style}
      onClick={onSelect}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect?.(); } }}
      onPointerEnter={() => onHover?.(true)} onPointerLeave={() => onHover?.(false)}
    >
      <span className="layer-tab__index">{pad2(index + 1)}</span>
      <span className="layer-tab__thumb">{thumbnail}</span>
      <span>
        <span className="layer-tab__name">{name}</span>
        {meta && (
          <span className="layer-tab__meta tabular" style={{ display: "block" }}>
            {swatchHex && <i className="layer-tab__swatch" style={{ background: swatchHex }} />}{meta}
          </span>
        )}
      </span>
      <button type="button" className="layer-tab__eye" aria-label={hidden ? "显示图层" : "隐藏图层"} onClick={(e) => { e.stopPropagation(); onToggleVisibility?.(); }}>
        {hidden ? <EyeOff size={16} strokeWidth={1.8} /> : <Eye size={16} strokeWidth={1.8} />}
      </button>
    </div>
  );
}
