import { paint, text, truncate, widthOf, type Frame } from "tui";
import { isOver, onClick, type Button } from "./mouse.ts";

export const palette = {
  background: "#121219", surface: "#1c1c27", raised: "#2a293a", active: "#403752",
  divider: "#3f3d50", line: "#68657e", muted: "#b0aec5", white: "#f6f3ee",
  amber: "#ffb586", green: "#87dfbf", red: "#ff939d", violet: "#c5b0ff",
} as const;
export type Color = (typeof palette)[keyof typeof palette];
const p = palette;

export function draw(frame: Frame, x: number, y: number, value: string, color: Color = p.white, bg: Color = p.background, bold = false, max = frame.rect.columns - x) {
  if (y < 0 || y >= frame.rect.rows || max <= 0) return;
  const clean = value.replace(/[\x00-\x1F\x7F-\x9F]/g, " ");
  text(frame, x, y, truncate(clean, max), { fg: color, bg, bold });
}

export function fill(frame: Frame, x: number, y: number, columns: number, rows: number, bg: Color) {
  paint(frame, { x, y, columns, rows }, { bg });
}

export function masthead(frame: Frame, page: string, status: string) {
  const { columns, rows } = frame.rect;
  fill(frame, 0, 0, columns, rows, p.background);
  fill(frame, 0, 0, columns, 1, p.surface);
  draw(frame, 3, 0, "▂▅▇▃", p.amber, p.surface);
  draw(frame, 9, 0, "Video to Tab", p.white, p.surface, true);
  draw(frame, 23, 0, "/", p.line, p.surface);
  draw(frame, 26, 0, page, p.violet, p.surface, true);
  const label = truncate(status, Math.max(0, columns - 46));
  draw(frame, columns - 3 - widthOf(label), 0, label, p.muted, p.surface);
}

// Keep a full line below every card for validation and engine messages.
export function card(frame: Frame, height: number) {
  const columns = Math.min(88, frame.rect.columns - 6);
  const left = Math.floor((frame.rect.columns - columns) / 2);
  const top = Math.max(2, Math.floor((frame.rect.rows - height) / 2));
  fill(frame, left, top, columns, height, p.surface);
  return { x: left + 3, y: top + 1, width: columns - 6 };
}

const pairs = {
  "← →": ["←", "→"], "↑ ↓": ["↑", "↓"], "[ ]": ["[", "]"], "− +": ["−", "+"],
} as const;
export type Shortcut = [key: Button | keyof typeof pairs | "Type", action: string];
export function shortcuts(frame: Frame, x: number, y: number, items: Shortcut[], bg: Color = p.surface, primary = false) {
  for (const [i, [key, label]] of items.entries()) {
    const main = primary && i === 0;
    const cap = main ? ` ${key} ` : key;
    const width = widthOf(cap) + 1 + widthOf(label);
    const hover = key !== "Type" && isOver(frame, x, y, width);
    if (key === "← →" || key === "↑ ↓" || key === "[ ]" || key === "− +") {
      const [previous, next] = pairs[key];
      onClick(frame, x, y, 2, previous);
      onClick(frame, x + 2, y, width - 2, next);
      draw(frame, x, y, previous, p.violet, hover && frame.pointer.x < x + 2 ? p.active : bg, true);
      draw(frame, x + 2, y, next, p.violet, hover && frame.pointer.x >= x + 2 ? p.active : bg, true);
    } else {
      if (key !== "Type") onClick(frame, x, y, width, key);
      const capBg = main ? (hover ? p.green : p.amber) : (hover ? p.active : bg);
      draw(frame, x, y, cap, main ? p.background : p.violet, capBg, true);
    }
    x += widthOf(cap) + 1;
    draw(frame, x, y, label, main || hover ? p.white : p.muted, hover ? p.active : bg, main);
    x += widthOf(label) + 3;
  }
}

export function rule(frame: Frame, x: number, y: number, width: number, label: string, right: string | Shortcut = "") {
  draw(frame, x, y, label, p.violet, p.surface, true);
  const offset = widthOf(label) + 2;
  const rightWidth = widthOf(typeof right === "string" ? right : right.join(" "));
  const span = width - offset - (right ? rightWidth + 2 : 0);
  draw(frame, x + offset, y, "─".repeat(Math.max(0, span)), p.divider, p.surface);
  if (typeof right !== "string") shortcuts(frame, x + width - rightWidth, y, [right]);
  else if (right) draw(frame, x + width - rightWidth, y, right, p.muted, p.surface);
}

export function time(seconds: number, precision = 1) {
  const units = 10 ** precision;
  const ticks = Math.round(seconds * units);
  const rest = ((ticks % (60 * units)) / units).toFixed(precision);
  return `${Math.floor(ticks / (60 * units))}:${rest.padStart(precision ? 3 + precision : 2, "0")}`;
}
