import type { Frame, Key, KeyName, Mouse, Rect } from "tui";

const namedKeys = {
  Enter: "enter", Esc: "escape", Tab: "tab", "←": "left", "→": "right", "↑": "up", "↓": "down",
  PgUp: "pageup", PgDn: "pagedown", F2: "f2", F3: "f3", F4: "f4", F5: "f5", F6: "f6",
} satisfies Record<string, KeyName>;

export type Button = keyof typeof namedKeys | "Space" | "Ctrl+U" | "Ctrl+C" |
  "A" | "C" | "E" | "F" | "L" | "O" | "Q" | "R" | "T" | "W" | "Z" | "?" | "[" | "]" | "−" | "+";

// Use the same handlers as keyboard input, including the file list's navigation.
export function buttonKey(button: Button): Key {
  const name = button in namedKeys ? namedKeys[button as keyof typeof namedKeys] : "char";
  const ctrl = button.startsWith("Ctrl+");
  const text = name !== "char" ? "" : button === "Space" ? " " : button === "−" ? "-" : button.slice(-1).toLowerCase();
  const base = name !== "char" ? name : text === " " ? "space" : text;
  return { name, base, text, ctrl, alt: false, shift: false, event: "press", alone: true };
}

type Click = Button | ((x: number) => void);
type Target = Rect & { click?: Click; wheel?: [Click, Click] };
const targets = new WeakMap<Frame, Target[]>();

export function beginMouse(frame: Frame) {
  targets.set(frame, []);
}

export function isOver({ pointer }: Frame, x: number, y: number, columns: number, rows = 1) {
  return pointer.x >= x && pointer.x < x + columns && pointer.y >= y && pointer.y < y + rows;
}

export function onClick(frame: Frame, x: number, y: number, columns: number, click: Click, rows = 1) {
  targets.get(frame)?.push({ x, y, columns, rows, click });
}

export function onWheel(frame: Frame, rect: Rect, up: Click, down: Click) {
  targets.get(frame)?.push({ ...rect, wheel: [up, down] });
}

export function mouseAction(frame: Frame, mouse: Mouse) {
  const { action, button } = mouse;
  const click = action === "press" && button === "left";
  if (!click && action !== "scroll-up" && action !== "scroll-down") return;
  // Later draws (e.g. a fret on top of a string) take priority.
  const hit = targets.get(frame)?.findLast(t =>
    (click ? t.click : t.wheel) && isOver(frame, t.x, t.y, t.columns, t.rows));
  return click ? hit?.click : hit?.wheel?.[action === "scroll-up" ? 0 : 1];
}
