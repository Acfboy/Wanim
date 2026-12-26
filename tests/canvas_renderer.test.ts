import { describe, expect, test, vi } from "vitest";
import { array } from "numpy-ts";
import {
  applyMobject3DFlags,
  backgroundCss,
  clearCanvas,
  colorStyle,
  computeSubpathRanges,
  configureFrameCamera,
  deserialize_vmobject,
  drawFrame,
  drawPointCloud,
  drawVmobject,
  isThreeDFrame,
  pixelArrayToRgbaBytes,
  PreviewThreeDCamera,
  setCanvasPath,
  type MJSONFrame,
  type MJSONMobject,
} from "../src/renderer/canvas.js";
import { CanvasSceneRenderer } from "../src/renderer/canvas_renderer.js";
import { serialize_frame } from "../src/renderer/json_renderer.js";
import { Scene } from "../src/scene/scene.js";
import { is_thenable, type RenderScheduler } from "../src/utils/scheduler.js";
import { ImageMobject } from "../src/mobject/types/image_mobject.js";
import { PMobject } from "../src/mobject/types/point_cloud_mobject.js";
import { Square } from "../src/mobject/geometry/polygram.js";
import { Cube } from "../src/mobject/three_d/three_dimensions.js";
import { Camera } from "../src/camera/camera.js";
import { ThreeDCamera } from "../src/camera/three_d_camera.js";
import { VMobject } from "../src/mobject/types/vectorized_mobject.js";
import { Matrix } from "../src/mobject/matrix.js";
import { BLUE, DEGREES, GREEN, RED } from "../src/index.js";

function cubic(a: number[], h1: number[], h2: number[], b: number[]): number[][] {
  return [a, h1, h2, b];
}

describe("computeSubpathRanges", () => {
  test("matches VMobject.get_subpath_split_indices_from_points", () => {
    const vmobject = new VMobject();
    const subpathA = [...cubic([0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]), ...cubic([3, 1, 0], [4, 1, 0], [5, 0, 0], [6, 0, 0])];
    const subpathB = cubic([10, 10, 0], [11, 10, 0], [12, 11, 0], [13, 11, 0]);
    const points = [...subpathA, ...subpathB];
    vmobject.set_points(array(points));
    const expected = (vmobject.get_subpath_split_indices_from_points(vmobject.points, 2).toArray() as number[][]);
    const actual = computeSubpathRanges(points, vmobject.n_points_per_cubic_curve, vmobject.tolerance_for_point_equality, 2);
    expect(actual).toEqual(expected);
    expect(actual).toEqual([[0, 8], [8, 12]]);
  });

  test("closed loop yields one range", () => {
    const points = [
      ...cubic([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]),
      ...cubic([0, 1, 0], [-1, 1, 0], [-1, 0, 0], [0, 0, 0]),
    ];
    expect(computeSubpathRanges(points, 4, 1e-6)).toEqual([[0, 8]]);
  });
});

describe("deserialize_vmobject", () => {
  test("restores geometry and style", () => {
    const record: MJSONMobject = {
      p: [...cubic([0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0])],
      f: [[0.5, 0.25, 0.1, 1]],
      s: [[1, 1, 1, 1]],
      bs: [[0, 0, 0, 0]],
      sw: 6,
      bsw: 3,
      jt: 1,
      cs: 2,
      z: 4,
      bi: null,
    };
    const vmobject = deserialize_vmobject(record);
    expect(vmobject.get_num_points()).toBe(4);
    expect(vmobject.stroke_width).toBe(6);
    expect(vmobject.background_stroke_width).toBe(3);
    expect(vmobject.joint_type).toBe("ROUND");
    expect(vmobject.cap_style).toBe("BUTT");
    expect(vmobject.z_index).toBe(4);
    expect((vmobject.fill_rgbas.toArray() as number[][])[0]).toEqual([0.5, 0.25, 0.1, 1]);
  });
});

interface Call {
  name: string;
  args: number[];
}

function mockContext(): {
  ctx: CanvasRenderingContext2D;
  calls: Call[];
  state: Record<string, unknown>;
  fillStyles: unknown[];
  drawImageArgs: unknown[][];
  gradients: Array<{ from: number[]; to: number[]; stops: Array<[number, string]> }>;
} {
  const calls: Call[] = [];
  const state: Record<string, unknown> = {};
  const fillStyles: unknown[] = [];
  const drawImageArgs: unknown[][] = [];
  const gradients: Array<{ from: number[]; to: number[]; stops: Array<[number, string]> }> = [];
  const record = (name: string) => (...args: unknown[]) => {
    calls.push({ name, args: args.map(Number) });
  };
  const ctx = {
    calls,
    state,
    fillStyles,
    drawImageArgs,
    gradients,
    setTransform: (...args: number[]) => {
      calls.push({ name: "setTransform", args });
      state.transform = args;
    },
    set fillStyle(value: string | CanvasGradient) { state.fillStyle = value; fillStyles.push(value); calls.push({ name: "fillStyle", args: [] }); },
    get fillStyle() { return state.fillStyle as string; },
    set strokeStyle(value: string | CanvasGradient) { state.strokeStyle = value; calls.push({ name: "strokeStyle", args: [] }); },
    get strokeStyle() { return state.strokeStyle as string; },
    set lineWidth(value: number) { state.lineWidth = value; },
    get lineWidth() { return state.lineWidth as number; },
    set lineJoin(value: string) { state.lineJoin = value; },
    get lineJoin() { return state.lineJoin as string; },
    set lineCap(value: string) { state.lineCap = value; },
    get lineCap() { return state.lineCap as string; },
    beginPath: record("beginPath"),
    moveTo: record("moveTo"),
    bezierCurveTo: record("bezierCurveTo"),
    rect: record("rect"),
    closePath: record("closePath"),
    fill: record("fill"),
    stroke: record("stroke"),
    fillRect: record("fillRect"),
    save: record("save"),
    restore: record("restore"),
    transform: record("transform"),
    drawImage: (...args: unknown[]) => {
      calls.push({ name: "drawImage", args: [] });
      drawImageArgs.push(args);
    },
    createLinearGradient: (x0: number, y0: number, x1: number, y1: number) => {
      const gradient = {
        from: [x0, y0],
        to: [x1, y1],
        stops: [] as Array<[number, string]>,
        addColorStop(offset: number, color: string) { gradient.stops.push([offset, color]); },
      };
      gradients.push(gradient);
      return gradient;
    },
  } as unknown as CanvasRenderingContext2D;
  return { ctx, calls, state, fillStyles, drawImageArgs, gradients };
}

const pointRows = (value: unknown): number[][] => value as number[][];

interface PointLayerStub {
  putImages: ImageData[];
  putArgs: number[][];
  clearRects: number[][];
  putImageData: ReturnType<typeof vi.fn>;
}

/** Stub the full-frame scratch bitmap point clouds rasterize into. */
function stubPointLayer(): PointLayerStub {
  const putImages: ImageData[] = [];
  const putArgs: number[][] = [];
  const clearRects: number[][] = [];
  const putImageData = vi.fn((image: ImageData, ...args: number[]) => {
    putImages.push(image);
    putArgs.push(args);
  });
  const scratch = {
    width: 0,
    height: 0,
    getContext: () => ({
      createImageData: (width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4),
        width,
        height,
      }),
      putImageData,
      clearRect: (...args: number[]) => { clearRects.push(args); },
    }),
  };
  vi.stubGlobal("document", { createElement: () => scratch });
  return { putImages, putArgs, clearRects, putImageData };
}

describe("setCanvasPath", () => {
  test("emits one moveTo and bezierCurveTo per cubic in a subpath", () => {
    const { ctx, calls } = mockContext();
    const vmobject = new VMobject();
    vmobject.set_points(array([...cubic([0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]), ...cubic([3, 1, 0], [4, 1, 0], [5, 0, 0], [6, 0, 0])]));
    const camera = new Camera({ pixel_width: 100, pixel_height: 100, frame_width: 10, frame_height: 10 });
    setCanvasPath(ctx, camera, vmobject);
    expect(calls.filter((c) => c.name === "beginPath")).toHaveLength(1);
    expect(calls.filter((c) => c.name === "moveTo")).toHaveLength(1);
    expect(calls.filter((c) => c.name === "bezierCurveTo")).toHaveLength(2);
    expect(calls.filter((c) => c.name === "closePath")).toHaveLength(0);
  });

  test("closes a closed subpath", () => {
    const { ctx, calls } = mockContext();
    const square = new Square();
    const camera = new Camera({ pixel_width: 100, pixel_height: 100, frame_width: 10, frame_height: 10 });
    setCanvasPath(ctx, camera, square);
    expect(calls.filter((c) => c.name === "closePath").length).toBeGreaterThan(0);
    expect(calls.filter((c) => c.name === "bezierCurveTo").length).toBe(pointRows(square.points.toArray()).length / 4);
  });
});

describe("colorStyle", () => {
  test("uniform rgba collapses to a flat colour", () => {
    const { ctx } = mockContext();
    const vmobject = new Square();
    const camera = new Camera();
    const style = colorStyle(ctx, camera, [[1, 0.5, 0, 1], [1, 0.5, 0, 1]], vmobject);
    expect(style).toBe("rgba(255, 128, 0, 1)");
  });

  test("multi-colour produces a gradient", () => {
    const { ctx } = mockContext();
    const vmobject = new Square();
    const camera = new Camera();
    const style = colorStyle(ctx, camera, [[1, 0, 0, 1], [0, 0, 1, 1]], vmobject);
    expect(typeof style).toBe("object");
  });

  // Regression: the gradient endpoints used to be gathered with
  // `array([startPoint, endPoint])` where both are NDArrays.  numpy-ts coerces
  // NDArray objects to NaN, so the projected endpoints collapsed to (0, 0) and
  // `createLinearGradient` received a zero-length axis -- which Canvas2D treats
  // as an empty pattern, painting nothing.  Colour-list mobjects (and any
  // multi-colour fill) silently disappeared.
  test("gradient endpoints are finite and distinct", () => {
    const { ctx, gradients } = mockContext();
    const vmobject = new Square();
    const camera = new Camera();
    const style = colorStyle(ctx, camera, [[1, 0, 0, 1], [0, 0, 1, 1]], vmobject);
    expect(typeof style).toBe("object");
    expect(gradients).toHaveLength(1);
    const gradient = gradients[0]!;
    for (const value of [...gradient.from, ...gradient.to]) {
      expect(Number.isFinite(value)).toBe(true);
    }
    expect(gradient.from).not.toEqual(gradient.to);
    expect(gradient.stops.map(([, color]) => color)).toEqual([
      "rgba(255, 0, 0, 1)",
      "rgba(0, 0, 255, 1)",
    ]);
    expect(gradient.stops.map(([stop]) => stop)).toEqual([0, 1]);
  });

  test("a collapsed gradient axis falls back to the first stop", () => {
    const { ctx, gradients } = mockContext();
    const vmobject = new Square();
    vmobject.get_gradient_start_and_end_points = () => [array([1, 1, 0]), array([1, 1, 0])];
    const style = colorStyle(ctx, new Camera(), [[1, 0, 0, 1], [0, 0, 1, 1]], vmobject);
    expect(style).toBe("rgba(255, 0, 0, 1)");
    expect(gradients).toHaveLength(0);
  });
});

describe("Matrix.set_column_colors (gradient-coloured glyphs stay visible)", () => {
  // Reproduces the reported bug: a Python-legal colour list
  // (`set_column_colors([RED, BLUE, GREEN])`, cf. manim's own
  // SetColumnColorsExample) assigns a multi-stop gradient to the first column,
  // whose glyphs then painted nothing because their gradient axis was
  // degenerate.
  test("colour-list argument keeps every glyph painted", () => {
    const matrix = new Matrix([
      [1, 0, 0],
      [1, 1, 0],
      [1, 1, 1],
    ]);
    matrix.set_column_colors([RED, BLUE, GREEN]);
    expect(matrix.get_entries().submobjects).toHaveLength(9);

    const { ctx, gradients } = mockContext();
    const camera = new Camera();
    let paintedLeaves = 0;
    for (const entry of matrix.get_entries().submobjects as VMobject[]) {
      for (const leaf of entry.family_members_with_points() as VMobject[]) {
        if (leaf.get_num_points() === 0) continue;
        paintedLeaves += 1;
        drawVmobject(ctx, camera, leaf);
      }
    }
    // Nine digits, each one glyph path.
    expect(paintedLeaves).toBe(9);
    // The three first-column glyphs are gradient filled (MathTex has no
    // stroke, so the fill is the only gradient-styled paint).
    expect(gradients).toHaveLength(3);
    for (const gradient of gradients) {
      for (const value of [...gradient.from, ...gradient.to]) {
        expect(Number.isFinite(value)).toBe(true);
      }
      expect(gradient.from).not.toEqual(gradient.to);
    }
  });
});

describe("backgroundCss", () => {
  test("adds opacity", () => {
    expect(backgroundCss({ background_color: "#123456", background_opacity: 0.5 })).toBe("rgba(18, 52, 86, 0.5)");
  });
});

describe("clearCanvas style cache", () => {
  test("re-writes the stroke after the context was reset between runs", () => {
    const { ctx, calls, state } = mockContext();
    const camera = new Camera({ pixel_width: 100, pixel_height: 100, frame_width: 10, frame_height: 10 });
    const square = new Square(2, { color: BLUE });
    clearCanvas(ctx, camera, "#000000");
    drawVmobject(ctx, camera, square);
    const afterFirst = calls.filter((call) => call.name === "strokeStyle").length;
    expect(afterFirst).toBeGreaterThan(0);
    // `canvas.width = ...` at the start of a rerun resets the real context to
    // its default styles; the cached stroke must not survive that.
    state.strokeStyle = "#000000";
    clearCanvas(ctx, camera, "#000000");
    drawVmobject(ctx, camera, square);
    expect(calls.filter((call) => call.name === "strokeStyle").length).toBeGreaterThan(afterFirst);
  });
});

describe("drawPointCloud", () => {
  function flatCamera(pixel = 100, frame = 10): Camera {
    const camera = new Camera({ pixel_width: pixel, pixel_height: pixel, frame_width: frame, frame_height: frame });
    // `adjusted_thickness` rescales by the global config resolution; pin it so
    // the expected pixel squares are deterministic in tests.
    camera.adjusted_thickness = (thickness: number) => thickness;
    return camera;
  }

  function pixelBytes(image: ImageData, x: number, y: number): number[] {
    const base = (y * image.width + x) * 4;
    return [...image.data.slice(base, base + 4)];
  }

  test("writes each point as a thickness-sized pixel square", () => {
    const stub = stubPointLayer();
    try {
      const { ctx, drawImageArgs } = mockContext();
      const pmobject = new PMobject({ stroke_width: 1 });
      pmobject.add_points([[0, 0, 0], [-3, 2, 0]], [[1, 0, 0, 1], [0, 0, 1, 1]]);
      drawPointCloud(ctx, flatCamera(), pmobject);
      expect(stub.putImages).toHaveLength(1);
      const image = stub.putImages[0]!;
      // The bitmap spans the union bounding box of the squares, (20, 30) to
      // (50, 50): 31x21 px.  100x100 px over a 10x10 frame means 10 px per
      // world unit, (0, 0) -> (50, 50) and (-3, 2) -> (20, 30).
      expect([image.width, image.height]).toEqual([31, 21]);
      expect(pixelBytes(image, 0, 0)).toEqual([0, 0, 255, 255]);
      expect(pixelBytes(image, 30, 20)).toEqual([255, 0, 0, 255]);
      // Uploaded with the plain 3-argument form, then composited with the
      // dirty rect as both source and destination.
      expect(stub.putArgs[0]).toEqual([20, 30]);
      expect(drawImageArgs).toHaveLength(1);
      expect(drawImageArgs[0]?.slice(1)).toEqual([20, 30, 31, 21, 20, 30, 31, 21]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("thickness grows the square around the point", () => {
    const stub = stubPointLayer();
    try {
      const { ctx } = mockContext();
      const pmobject = new PMobject({ stroke_width: 3 });
      pmobject.add_points([[0, 0, 0]], [[1, 0, 0, 1]]);
      drawPointCloud(ctx, flatCamera(), pmobject);
      const image = stub.putImages[0]!;
      // Thickening nudges [-1, 1] -> exactly a 3x3 square starting at (49, 49).
      expect([image.width, image.height]).toEqual([3, 3]);
      expect(stub.putArgs[0]).toEqual([49, 49]);
      for (let y = 0; y < 3; y += 1) {
        for (let x = 0; x < 3; x += 1) {
          expect(pixelBytes(image, x, y)).toEqual([255, 0, 0, 255]);
        }
      }
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("fractional thickness truncates; below 1 draws nothing", () => {
    const stub = stubPointLayer();
    try {
      const { ctx } = mockContext();
      const thin = new PMobject({ stroke_width: 0.5 });
      thin.add_points([[0, 0, 0]]);
      drawPointCloud(ctx, flatCamera(), thin);
      expect(stub.putImages).toHaveLength(0);

      const wide = new PMobject({ stroke_width: 2.9 });
      wide.add_points([[0, 0, 0]], [[1, 0, 0, 1]]);
      drawPointCloud(ctx, flatCamera(), wide);
      const image = stub.putImages[0]!;
      expect([image.width, image.height]).toEqual([2, 2]);
      expect(pixelBytes(image, 0, 0)).toEqual([255, 0, 0, 255]);
      expect(pixelBytes(image, 1, 1)).toEqual([255, 0, 0, 255]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("clamps out-of-range colour channels", () => {
    const stub = stubPointLayer();
    try {
      const { ctx } = mockContext();
      const pmobject = new PMobject({ stroke_width: 1 });
      pmobject.add_points([[0, 0, 0]], [[2, -1, 0.5, 1]]);
      drawPointCloud(ctx, flatCamera(), pmobject);
      expect(pixelBytes(stub.putImages[0]!, 0, 0)).toEqual([255, 0, 128, 255]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("composites in device space (identity transform)", () => {
    const stub = stubPointLayer();
    try {
      const { ctx, calls } = mockContext();
      const pmobject = new PMobject({ stroke_width: 1 });
      pmobject.add_points([[0, 0, 0]], [[1, 0, 0, 1]]);
      drawPointCloud(ctx, flatCamera(), pmobject);
      expect(calls.filter((call) => call.name === "setTransform").map((call) => call.args)).toContainEqual([1, 0, 0, 1, 0, 0]);
      expect(calls.filter((call) => call.name === "save")).toHaveLength(1);
      expect(calls.filter((call) => call.name === "restore")).toHaveLength(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("clears the previous composite from the layer before the next write", () => {
    const stub = stubPointLayer();
    try {
      const { ctx } = mockContext();
      const camera = flatCamera();
      const first = new PMobject({ stroke_width: 1 });
      first.add_points([[0, 0, 0]], [[1, 0, 0, 1]]);
      drawPointCloud(ctx, camera, first);
      const second = new PMobject({ stroke_width: 1 });
      second.add_points([[-3, 2, 0]], [[0, 0, 1, 1]]);
      drawPointCloud(ctx, camera, second);
      expect(stub.clearRects).toEqual([[50, 50, 1, 1]]);
      expect(stub.putImages).toHaveLength(2);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("CanvasSceneRenderer", () => {
  test("extract/draw timing is finite and frames counted", () => {
    const { ctx } = mockContext();
    const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: true, recordFrames: false });
    // A 0x0 object list still exercises get_mobjects_to_display via update_frame.
    const scene = { mobjects: [] } as unknown as Parameters<CanvasSceneRenderer["update_frame"]>[0];
    renderer.update_frame(scene);
    renderer.add_frame(null, 3);
    expect(renderer.stats.frames).toBe(3);
    expect(Number.isFinite(renderer.stats.extractMs)).toBe(true);
    expect(Number.isFinite(renderer.stats.drawMs)).toBe(true);
  });

  test("draws a PMobject instead of throwing", () => {
    const stub = stubPointLayer();
    try {
      const { ctx, drawImageArgs } = mockContext();
      const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: true, recordFrames: false });
      const pmobject = new PMobject();
      pmobject.add_points([[0, 0, 0]]);
      const scene = { mobjects: [pmobject] } as unknown as Parameters<CanvasSceneRenderer["update_frame"]>[0];
      renderer.update_frame(scene);
      expect(drawImageArgs.length).toBeGreaterThan(0);
      expect(stub.putImageData).toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("draws point clouds alongside vector mobjects", () => {
    stubPointLayer();
    try {
      const { ctx, calls, drawImageArgs } = mockContext();
      const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: true, recordFrames: false });
      const pmobject = new PMobject();
      pmobject.add_points([[-4, 0, 0], [4, 0, 0]]);
      const scene = { mobjects: [new Square(2), pmobject] } as unknown as Parameters<CanvasSceneRenderer["update_frame"]>[0];
      renderer.update_frame(scene);
      expect(drawImageArgs.length).toBeGreaterThan(0);
      expect(calls.filter((call) => call.name === "bezierCurveTo").length).toBeGreaterThan(0);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test("draws an ImageMobject through a cached scratch canvas", () => {
    const putImageData = vi.fn();
    const scratchCanvas = {
      width: 0,
      height: 0,
      getContext: () => ({
        createImageData: (width: number, height: number) => ({
          data: new Uint8ClampedArray(width * height * 4),
          width,
          height,
        }),
        putImageData,
      }),
    };
    vi.stubGlobal("document", { createElement: () => scratchCanvas });
    try {
      const { ctx, drawImageArgs } = mockContext();
      const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: true, recordFrames: false });
      const image = new ImageMobject([[0, 1], [0.5, 1]]);
      const scene = { mobjects: [image] } as unknown as Parameters<CanvasSceneRenderer["update_frame"]>[0];
      renderer.update_frame(scene);
      expect(drawImageArgs).toHaveLength(1);
      expect(drawImageArgs[0]?.[0]).toBe(scratchCanvas);
      expect(drawImageArgs[0]?.slice(1)).toEqual([0, 0, 2, 2]);
      // Second frame reuses the cached scratch canvas (no re-upload).
      renderer.update_frame(scene);
      expect(drawImageArgs).toHaveLength(2);
      expect(putImageData).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("static wait realtime pacing", () => {
  test("frozen wait yields to a realtime scheduler", async () => {
    const { ctx } = mockContext();
    const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: false, recordFrames: false });
    const scene = new Scene({ renderer } as never);
    let calls = 0;
    const scheduler: RenderScheduler = {
      async: true,
      cancelled: false,
      cancel() { (this as unknown as { cancelled: boolean }).cancelled = true; },
      async next_frame() { calls += 1; await new Promise((resolve) => setTimeout(resolve, 5)); },
    };
    scene.set_run_scheduler(scheduler);
    const startedAt = performance.now();
    const played = scene.wait(0.15);
    expect(is_thenable(played)).toBe(true);
    await played;
    expect(calls).toBeGreaterThan(0);
    expect(performance.now() - startedAt).toBeGreaterThanOrEqual(80);
  });

  test("skip_animations fast-forward stays synchronous", async () => {
    const { ctx } = mockContext();
    const renderer = new CanvasSceneRenderer("", { ctx, drawFrames: false, recordFrames: false });
    renderer.set_skip_animations(true);
    const scene = new Scene({ renderer } as never);
    let calls = 0;
    const scheduler: RenderScheduler = {
      async: true,
      cancelled: false,
      cancel() { (this as unknown as { cancelled: boolean }).cancelled = true; },
      async next_frame() { calls += 1; },
    };
    scene.set_run_scheduler(scheduler);
    const played = scene.wait(0.15);
    expect(is_thenable(played)).toBe(false);
    await played;
    expect(calls).toBe(0);
  });
});

describe("pixelArrayToRgbaBytes", () => {
  test("grayscale byte arrays replicate to RGB with opaque alpha", () => {
    const { data, width, height } = pixelArrayToRgbaBytes(array([[0, 128], [255, 64]]));
    expect([width, height]).toEqual([2, 2]);
    expect([...data]).toEqual([
      0, 0, 0, 255,
      128, 128, 128, 255,
      255, 255, 255, 255,
      64, 64, 64, 255,
    ]);
  });

  test("float arrays are scaled from 0..1", () => {
    const { data } = pixelArrayToRgbaBytes(array([[0, 1], [0.5, 1]]));
    expect(data[0]).toBe(0);
    expect(data[3]).toBe(255);
    expect(data[4]).toBe(255);
    expect(data[8]).toBe(128);
  });

  test("byte RGBA arrays pass through unchanged", () => {
    const rgba = array([[[10, 20, 30, 40], [50, 60, 70, 80]]]).astype("uint8");
    const { data } = pixelArrayToRgbaBytes(rgba);
    expect([...data]).toEqual([10, 20, 30, 40, 50, 60, 70, 80]);
  });
});

function threeDFrame(overrides: Partial<MJSONFrame["cam"]> = {}): MJSONFrame {
  return {
    cam: {
      fc: [0, 0, 0], fw: 14, fh: 8, "3d": true,
      fd: 20, phi: 65 * DEGREES, theta: -45 * DEGREES, gamma: 0, zoom: 1,
      ls: [-7, -9, 10], sh: 0.2, sa: true, ep: false,
      ...overrides,
    },
    m: [],
  };
}

describe("3D canvas rendering", () => {
  test("isThreeDFrame only matches 3d cameras", () => {
    expect(isThreeDFrame(threeDFrame())).toBe(true);
    expect(isThreeDFrame({ cam: { fc: [0, 0, 0], fw: 14, fh: 8 }, m: [] })).toBe(false);
  });

  test("configureFrameCamera restores the 3D camera state", () => {
    const cam = new PreviewThreeDCamera();
    configureFrameCamera(cam, threeDFrame());
    expect(cam.get_phi()).toBeCloseTo(65 * DEGREES, 12);
    expect(cam.get_theta()).toBeCloseTo(-45 * DEGREES, 12);
    expect(cam.get_focal_distance()).toBe(20);
    expect(cam.get_zoom()).toBe(1);
    expect(cam.should_apply_shading).toBe(true);
    expect(cam.exponential_projection).toBe(false);
    // Rotation matrix was regenerated from the restored angles.
    const expected = new ThreeDCamera();
    expected.set_phi(65 * DEGREES);
    expected.set_theta(-45 * DEGREES);
    expected.reset_rotation_matrix();
    expect(cam.get_rotation_matrix().toArray()).toEqual(expected.get_rotation_matrix().toArray());
  });

  test("applyMobject3DFlags restores s3d / fif / fo", () => {
    const cam = new PreviewThreeDCamera();
    const vmobject = new Square(1);
    applyMobject3DFlags(cam, vmobject, { p: [], sw: 0, bsw: 0, jt: 0, cs: 0, z: 0, s3d: true, fif: true, fo: [2, 0, 2] });
    expect((vmobject as { shade_in_3d?: boolean }).shade_in_3d).toBe(true);
    expect(cam.fixed_in_frame_mobjects.has(vmobject)).toBe(true);
    const func = cam.fixed_orientation_mobjects.get(vmobject);
    expect(func?.()).toEqual([2, 0, 2]);
  });

  test("drawFrame projects 3D points and shades shade_in_3d faces", () => {
    const cam = new PreviewThreeDCamera();
    const cube = new Cube(2);
    cube.set_fill(BLUE, 1);
    cam.set_phi(65 * DEGREES);
    cam.set_theta(-45 * DEGREES);
    const frame = serialize_frame(cam, [cube]) as unknown as MJSONFrame;
    // Cube faces are marked shade_in_3d in the serialized records.
    expect(frame.m.some((record) => record.s3d === true)).toBe(true);

    const { ctx, calls, fillStyles } = mockContext();
    drawFrame(ctx, cam, frame);
    // The projected x of a raw corner differs from its world coordinate, i.e. a
    // projection was actually applied before drawing.  (A Cube stores its
    // geometry in face submobjects, not on the top-level VGroup.)
    const face = cube.get_family().find(
      (member) => member instanceof VMobject && member.get_num_points() > 0,
    ) as VMobject;
    const rawX = (face.points.toArray() as number[][])[0]![0]!;
    const moveX = calls.find((call) => call.name === "moveTo")?.args[0];
    expect(moveX).not.toBe(rawX);
    // Shaded faces have two distinct rgba rows, so their fill is a gradient
    // (an object) rather than a flat rgba string.
    expect(fillStyles.some((style) => typeof style === "object")).toBe(true);
  });
});
