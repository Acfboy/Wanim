/**
 * Read-only scene inspection for AI / agent tooling in video mode.
 *
 * Returns lightweight descriptors for the currently visible mobjects on a
 * Scene (id, class name, text, screen-space pixel bbox in canvas coordinates,
 * world bbox, opacity) plus interactive controls (value, range, enabled).
 * Screen coordinates use canvas pixel space (origin top-left, y down), so an
 * agent can draw bounding boxes or click positions directly on a frame.
 */
import type { Scene } from "../scene/scene.js";
import type { Mobject } from "../mobject/mobject.js";

export interface MobjectScreenBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SceneMobjectInfo {
  id: number;
  type: string;
  label: string;
  text?: string;
  /** Screen-space bbox in canvas pixels (top-left origin). */
  bbox: MobjectScreenBox | null;
  /** World-space [xmin, ymin, xmax, ymax] when points exist. */
  worldBox: [number, number, number, number] | null;
  opacity: number;
  submobjectCount: number;
  isControl: boolean;
  controlIndex?: number;
}

export interface VideoControlInfo {
  controlIndex: number;
  type: string;
  value: unknown;
  valueRange: [number, number] | null;
  enabled: boolean;
  bbox: MobjectScreenBox | null;
}

function pointRow(p: unknown, idx: number): number {
  if (Array.isArray(p)) return Number(p[idx] ?? 0);
  if (p && typeof (p as { toArray?: unknown }).toArray === "function") {
    const arr = (p as { toArray(): number[] }).toArray();
    return Number(arr[idx] ?? 0);
  }
  return Number((p as Record<string, unknown>)?.[String(idx)] ?? 0);
}

export function mobjectScreenBox(mob: Mobject, scene: Scene): { box: MobjectScreenBox | null; world: [number, number, number, number] | null } {
  // Compute tight world bounds over the family using critical points (works
  // for numpy-ts NDArray points, containers and VMobjects alike).
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  let found = false;
  const visit = (m: Mobject): void => {
    try {
      if (typeof m.has_points === "function" && m.has_points()) {
        for (const dir of [[-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]]) {
          const pt = m.get_critical_point(dir);
          const wx = pointRow(pt, 0);
          const wy = pointRow(pt, 1);
          if (Number.isFinite(wx) && Number.isFinite(wy)) {
            found = true;
            if (wx < xmin) xmin = wx;
            if (wx > xmax) xmax = wx;
            if (wy < ymin) ymin = wy;
            if (wy > ymax) ymax = wy;
          }
        }
      }
    } catch {
      /* empty geometry */
    }
    for (const sub of (m.submobjects ?? []) as Mobject[]) visit(sub);
  };
  visit(mob);
  if (!found) return { box: null, world: null };
  const camera = (scene as unknown as { camera?: Record<string, unknown> }).camera ?? {};
  const pw = Number(camera.pixel_width ?? 1280) || 1280;
  const ph = Number(camera.pixel_height ?? 720) || 720;
  const fw = Number(camera.frame_width ?? 14.22) || 14.22;
  const fh = Number(camera.frame_height ?? 8) || 8;
  const fc = camera.frame_center;
  const fcx = pointRow(fc, 0);
  const fcy = pointRow(fc, 1);

  let sxmin = Infinity, sxmax = -Infinity, symin = Infinity, symax = -Infinity;
  for (const [wx, wy] of [[xmin, ymin], [xmax, ymin], [xmin, ymax], [xmax, ymax]] as const) {
    const px = ((wx - fcx) * pw) / fw + pw / 2;
    const py = ((wy - fcy) * -ph) / fh + ph / 2;
    if (px < sxmin) sxmin = px;
    if (px > sxmax) sxmax = px;
    if (py < symin) symin = py;
    if (py > symax) symax = py;
  }
  if (!Number.isFinite(sxmin)) return { box: null, world: null };
  return {
    box: { x: round2(sxmin), y: round2(symin), width: round2(sxmax - sxmin), height: round2(symax - symin) },
    world: [round2(xmin), round2(ymin), round2(xmax), round2(ymax)],
  };
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function extractText(mob: Mobject): string | undefined {
  const anyMob = mob as unknown as Record<string, unknown>;
  if (typeof anyMob.tex_string === "string" && anyMob.tex_string.trim() !== "") return anyMob.tex_string;
  if (typeof anyMob.text === "string" && anyMob.text.trim() !== "") return anyMob.text;
  if (typeof anyMob.string === "string" && anyMob.string.trim() !== "") return anyMob.string;
  if (typeof anyMob.get_value === "function" && anyMob.value !== undefined) return String(anyMob.value);
  return undefined;
}

function mobjectOpacity(mob: Mobject): number {
  const c = (mob as unknown as { color?: { to_rgba?: () => number[] } }).color;
  if (c && typeof c.to_rgba === "function") {
    try {
      const rgba = c.to_rgba();
      if (Array.isArray(rgba) && rgba.length >= 4) return round2(Number(rgba[3]));
    } catch {
      /* fall through */
    }
  }
  return 1;
}

/** Flatten top-level scene mobjects into one entry per leaf/container with points. */
export function describeSceneMobjects(scene: Scene, controls: unknown[] = [], pixelWidth?: number, pixelHeight?: number): SceneMobjectInfo[] {
  const anyScene = scene as unknown as { mobjects?: Mobject[]; foreground_mobjects?: Mobject[] };
  const rawList = [...(anyScene.mobjects ?? []), ...(anyScene.foreground_mobjects ?? [])];
  const out: SceneMobjectInfo[] = [];
  const seen = new Set<Mobject>();
  let nextId = 1;

  const walk = (mob: Mobject, depth: number): void => {
    if (seen.has(mob)) return;
    seen.add(mob);
    const subs = (mob.submobjects ?? []) as Mobject[];
    const isControl = controls.indexOf(mob) >= 0;
    // Emit leaf nodes and containers with their own points, plus groups as
    // summary rows so agents can reference either a whole group or a child box.
    const geom = mobjectScreenBox(mob, scene);
    const shouldEmit = geom.box !== null || isControl || (depth === 0 && subs.length > 0);
    if (shouldEmit) {
      const label = extractText(mob) ?? String((mob as unknown as { label?: unknown }).label ?? "");
      const ci = controls.indexOf(mob);
      out.push({
        id: nextId++,
        type: (mob as unknown as { constructor?: { name?: string } }).constructor?.name || "Mobject",
        label: label.slice(0, 80),
        ...(extractText(mob) !== undefined ? { text: extractText(mob) } : {}),
        bbox: geom.box,
        worldBox: geom.world,
        opacity: mobjectOpacity(mob),
        submobjectCount: subs.length,
        isControl: ci >= 0,
        ...(ci >= 0 ? { controlIndex: ci } : {}),
      });
    }
    if (depth < 3) {
      for (const sub of subs) walk(sub, depth + 1);
    }
  };

  for (const mob of rawList) {
    if (mob && typeof mob === "object") walk(mob, 0);
  }
  void pixelWidth;
  void pixelHeight;
  return out;
}
