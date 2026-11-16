// Regression test: tuple values inside Python dict literals must compile to
// arrays, not comma expressions.
//
// `{"value_range": (0, 15)}` used to compile the value to `0, 15` (a JS comma
// expression), so the dict ended up holding only the last element (`15`) and
// any consumer reading `value_range[0]` saw `undefined`.  The fix wraps an
// AST_Seq dict value in an AST_Array in rapydscript's `object_()` parser (see
// py2js/patches/rapydscript-ng.patch).
//
// Run with:  pnpm test:py2js   (needs `pnpm build:rapydscript` first).
// Skips with a notice when the browser compiler bundle is not built, so the
// rest of the node test suite stays runnable without a rapydscript checkout.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { createRuntimeCore } from "../dist/runtime_core.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const rapydscriptPath = resolve(root, "dist", "rapydscript.js");

if (!existsSync(rapydscriptPath)) {
  console.log("skip - dist/rapydscript.js not built (run pnpm build:rapydscript)");
  process.exit(0);
}

let passed = 0;
async function check(name, fn) {
  await fn();
  passed += 1;
  console.log(`ok - ${name}`);
}

// Load the patched browser compiler into a plain sandbox; `bare: false` output
// carries rapydscript's baselib, so it runs standalone.
const sandbox = {
  console: { log() {}, warn() {}, error() {} },
  self: null,
  window: null,
  navigator: { userAgent: "node" },
  setTimeout,
  clearTimeout,
};
sandbox.self = sandbox;
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(readFileSync(rapydscriptPath, "utf8"), sandbox);

// Minimal stand-ins for the wanim runtime helpers the parser lowers
// Python-only syntax to (the real ones live in py2js/src/runtime_core.ts).
sandbox.__wan_spread = (x) => Array.from(x);
sandbox.__wan_flatten1 = (x) => [].concat(...x);
sandbox.__wan_abs = (x) => Math.abs(x);
sandbox.__wan_sum = (xs) => [...xs].reduce((a, b) => a + b, 0);
sandbox.__wan_reversed = (x) => [...x].reverse();
sandbox.__wan_dict_get = (obj, key, ...rest) => {
  if (Object.prototype.hasOwnProperty.call(obj, key)) return obj[key];
  return rest.length > 0 ? rest[0] : null;
};
sandbox.__wan_matmul = (a, b) => a * b;
sandbox.__wan_complex = (re, im) => ({ re, im });
sandbox.__wan_slice = (start, stop, step) =>
  `${start === null ? "" : start}:${stop === null ? "" : stop}` +
  (step === undefined ? "" : `:${step === null ? "" : step}`);
sandbox.__wan_getitem = (obj, ...specs) => {
  let value = obj;
  for (const spec of specs) {
    if (typeof spec === "number") value = value[spec < 0 ? value.length + spec : spec];
    else if (spec === "...") continue;
    else {
      const [start, stop] = spec.split(":");
      value = value.slice(start === "" ? 0 : Number(start), stop === "" ? undefined : Number(stop));
    }
  }
  return value;
};
sandbox.__wan_setitem = (obj, ...args) => {
  const value = args[args.length - 1];
  const specs = args.slice(0, -1);
  let target = obj;
  for (let i = 0; i < specs.length - 1; i += 1) target = target[specs[i]];
  target[specs[specs.length - 1]] = value;
  return value;
};

// `operator_overloading` routes attribute reads through ρσ_getdot (the real
// wanim runtime binds prototype methods to their instance); this minimal
// version is enough for the reserved-word attribute regression test below.
sandbox.ρσ_op_add = (a, b) => a + b;
sandbox.ρσ_op_sub = (a, b) => a - b;
sandbox.ρσ_op_mul = (a, b) => a * b;
sandbox.ρσ_op_div = (a, b) => a / b;
sandbox.ρσ_op_floordiv = (a, b) => Math.floor(a / b);
sandbox.ρσ_op_mod = (a, b) => a % b;
sandbox.ρσ_op_pow = (a, b) => a ** b;
sandbox.ρσ_op_bitand = (a, b) => a & b;
sandbox.ρσ_op_bitor = (a, b) => a | b;
sandbox.ρσ_op_bitxor = (a, b) => a ^ b;
sandbox.ρσ_getdot = (obj, name) => {
  const value = obj[name];
  if (
    typeof value === "function" &&
    !Object.prototype.hasOwnProperty.call(obj, name)
  ) {
    return value.bind(obj);
  }
  return value;
};
sandbox.ρσ_call_attr = (value, name) => {
  if (typeof value === "function") return value;
  throw new TypeError(`'${typeof value}' object is not callable (attribute '${name}')`);
};

async function compilePython(source, extraOptions = {}) {
  return sandbox.RapydScript.compile(source, "test.py", {
    bare: false,
    beautify: true,
    python_extensions: true,
    ...extraOptions,
  });
}

async function runPython(source, extraOptions) {
  const js = await compilePython(source, extraOptions);
  const lines = [];
  const previous = sandbox.console;
  sandbox.console = { log: (...args) => lines.push(args.join(" ")), warn() {}, error() {} };
  try {
    vm.runInContext(js, sandbox);
  } finally {
    sandbox.console = previous;
  }
  return lines;
}

await check("tuple values in dict literals compile to arrays", async () => {
  const lines = await runPython(
    [
      'd = {"v": (-15, 15)}',
      'e = {"v": (0, 15), "w": (1, 2)}',
      'print(len(d["v"]))',
      'print(d["v"][0])',
      'print(d["v"][1])',
      'print(len(e["v"]))',
      'print(e["v"][0])',
      'print(e["w"][1])',
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["2", "-15", "15", "2", "0", "2"]);
});

await check("nested tuple in a dict value stays a single element", async () => {
  const lines = await runPython(
    [
      'n = {"k": ((1, 2), 3)}',
      'print(len(n["k"]))',
      'print(n["k"][0][1])',
      'print(n["k"][1])',
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["2", "2", "3"]);
});

await check("keyword-argument tuples still compile to arrays", async () => {
  const lines = await runPython(
    [
      "def f(value_range=(0, 1)):",
      "    return value_range[1]",
      "print(f(value_range=(-4, 9)))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["9"]);
});

// --- parser-level Python features (python_extensions) -----------------------

await check("tuple trailing commas and one-element tuples", async () => {
  const lines = await runPython(
    [
      "a = (1, 2,)",
      "b = (3,)",
      "c = ((1, 2), 3,)",
      "print(len(a), len(b), b[0], len(c), c[0][1])",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["2 1 3 2 2"]);
});

await check("starred list/tuple displays use __wan_spread", async () => {
  const lines = await runPython(
    [
      "a = [1, 2]",
      "b = [*a, 3]",
      "c = (*a, 4)",
      "d = [0, *a, *a]",
      "print(b, c, d)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["[1, 2, 3] [1, 2, 4] [0, 1, 2, 1, 2]"]);
});

await check("multi-for comprehensions lower through __wan_flatten1", async () => {
  const lines = await runPython(
    [
      "pairs = [i * 10 + j for i in [1, 2] for j in [3, 4]]",
      "flat = [i for i in [1, 2] for j in [3, 4] if j == 4]",
      "three = [a + b + c for a in [1] for b in [2] for c in [3]]",
      "print(pairs)",
      "print(flat)",
      "print(three)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["[13, 14, 23, 24]", "[1, 2]", "[6]"]);
});

await check("multi-line generator expressions parse", async () => {
  const lines = await runPython(
    [
      "total = sum((",
      "    x",
      "    for x in [1, 2, 3]",
      "))",
      "print(total)",
      "print(list(",
      "    y * 2",
      "    for y in [1, 2]",
      "))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["6", "[2, 4]"]);
});

await check("complex literals become __wan_complex objects", async () => {
  const lines = await runPython(
    [
      "z = 1.5j",
      "print(z.re, z.im)",
      "v = 1e-3j",
      "print(v.im)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["0 1.5", "0.001"]);
});

await check("matrix multiplication lowers to __wan_matmul", async () => {
  const lines = await runPython(
    [
      "x = 6 @ 7",
      "x @= 2",
      "print(x)",
      "print(1 + 2 @ 3)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["84", "7"]);
});

await check("dotted and tuple except handlers", async () => {
  const lines = await runPython(
    [
      "class Errors:",
      "    Value = ValueError",
      "try:",
      "    raise ValueError('boom')",
      "except Errors.Value as e:",
      "    print('caught', str(e))",
      "try:",
      "    raise TypeError('bad')",
      "except (ValueError, TypeError) as e:",
      "    print('caught2', str(e))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["caught ValueError: boom", "caught2 TypeError: bad"]);
});

await check("dict.get, abs, sum and reversed use the __wan_* helpers", async () => {
  const lines = await runPython(
    [
      'd = {"a": 1}',
      'print(d.get("a"))',
      'print(d.get("b", 5))',
      "print(abs(-3))",
      "print(sum([1, 2, 3]))",
      "print(list(reversed([1, 2, 3])))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["1", "5", "3", "6", "[3, 2, 1]"]);
});

await check("max/min key= return the element, not the key", async () => {
  // CPython's max(iterable, key=f) compares f(item) but returns the original
  // item.  rapydscript's baselib replaced the sequence with its key values
  // before selecting, so `far = max(q, key=...)` produced the score (e.g.
  // 25.25) and the subsequent `R(*far)` silently became [0, 0, 0].
  const lines = await runPython(
    [
      "q = [(0.0, 0.0), (1.0, 2.0), (2.0, 5.0)]",
      "far = max(q, key=lambda p: (p[0] - q[0][0]) ** 2 + (p[1] - q[0][1]) ** 2)",
      "near = min(q, key=lambda p: p[0])",
      "print(far[0], far[1])",
      "print(near[0], near[1])",
      "print(max([1, 5, 3], key=lambda x: -x))",
      "print(min([1, 5, 3], key=lambda x: -x))",
      "print(max(1, 5, 3, key=lambda x: -x))",
      "print(min(1, 5, 3, key=lambda x: -x))",
      "print(max(range(5), key=lambda x: -x))",
      "print(max([1, 2], key=None))",
      "print(min([3, 1, 2], key=None))",
      "print(max([1, 5, 3]), min(4, 2, 8))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, [
    "2 5",
    "0 0",
    "1",
    "5",
    "1",
    "5",
    "0",
    "2",
    "1",
    "5 2",
  ]);
});

await check("builtin rewrites respect module-level shadowing", async () => {
  const js = await compilePython("def sum(xs):\n    return 42\nprint(sum([1]))\n");
  assert.ok(!js.includes("__wan_sum"));
  const js2 = await compilePython("values = [1]\nprint(sum(values))\n");
  assert.ok(js2.includes("__wan_sum"));
});

await check("multi-dim subscripts lower to __wan_getitem/__wan_setitem", async () => {
  const js = await compilePython(
    [
      "x = a[:, 1]",
      "y = a[1:2, 0]",
      "z = a[::-1, ...]",
      "w = a[0][:, 1]",
      "a[:, 1] = v",
      "a[:, 1] += v",
      "a[1:2, 0] *= w",
      "",
    ].join("\n"),
  );
  assert.ok(js.includes("__wan_getitem(a, __wan_slice(null, null), 1)"));
  assert.ok(js.includes("__wan_getitem(a, __wan_slice(1, 2), 0)"));
  assert.ok(js.includes('__wan_getitem(a, __wan_slice(null, null, -1), "...")'));
  assert.ok(js.includes("__wan_getitem(a[0], __wan_slice(null, null), 1)"));
  assert.ok(js.includes("__wan_setitem(a, __wan_slice(null, null), 1, v)"));
  assert.ok(
    js.includes(
      "__wan_setitem(a, __wan_slice(null, null), 1, __wan_getitem(a, __wan_slice(null, null), 1) + v)",
    ),
  );
  assert.ok(js.includes("__wan_setitem(a, __wan_slice(1, 2), 0, __wan_getitem(a, __wan_slice(1, 2), 0) * w)"));
});

await check("stepped slice stores go through __wan_setitem", async () => {
  const js = await compilePython("a[::2] = q\na[::2] *= 3\n");
  assert.ok(js.includes("__wan_setitem(a, __wan_slice(null, null, 2), q)"));
  assert.ok(
    js.includes(
      "__wan_setitem(a, __wan_slice(null, null, 2), __wan_getitem(a, __wan_slice(null, null, 2)) * 3)",
    ),
  );
});

await check("reserved-word identifiers are renamed", async () => {
  const lines = await runPython(
    [
      "new = 3",
      "default = 1",
      "default += 1",
      "let = new + default",
      "print(let)",
      "obj = {}",
      "obj.new = 9",
      "print(obj.new)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["5", "9"]);
});

await check("reserved-word methods and attributes use the renamed slot", async () => {
  // A method declared under a JavaScript reserved word is stored as
  // `<name>_modified` (see token_as_symbol); attribute reads used the raw
  // spelling and looked up a missing property, so `self.switch()` failed with
  // "ρσ_getdot(...) is not a function".
  const source = [
    "class T:",
    "    def switch(self, v):",
    "        self.i = v",
    "    def case(self, v):",
    "        self.j = v",
    "    def default(self):",
    "        return self.i + self.j",
    "    def new(self, v):",
    "        self.k = v",
    "    def construct(self):",
    "        self.i = 0",
    "        self.switch(1)",
    "        self.case(2)",
    "        self.new(3)",
    "        self.switch_attr = 6",
    "        print(self.default(), self.k, self.switch_attr)",
    "t = T()",
    "t.construct()",
    "",
  ].join("\n");
  const js = await compilePython(source, { operator_overloading: true });
  assert.match(js, /T\.prototype\.switch_modified = function switch_modified/);
  assert.match(js, /T\.prototype\.case_modified/);
  assert.match(js, /T\.prototype\.default_modified/);
  assert.match(js, /T\.prototype\.new_modified/);
  assert.match(js, /ρσ_call_attr\(ρσ_getdot\(self, "switch_modified"\), "switch_modified"\)\(1\)/);
  assert.doesNotMatch(js, /ρσ_getdot\(self, "switch"\)/);
  const lines = await runPython(source, { operator_overloading: true });
  assert.deepEqual(lines, ["3 3 6"]);
});

await check("reserved words are accepted as parameter names", async () => {
  const lines = await runPython(
    [
      "def f(new=1, do=2):",
      "    return new + do",
      "print(f(), f(new=3, do=4))",
      "g = lambda m, old, new: old + new",
      "print(g(1, 2, 3))",
      "def h(*new):",
      "    return len(new)",
      "print(h(1, 2, 3))",
      "class new:",
      "    pass",
      "d = new()",
      "print(isinstance(d, new))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["3 7", "5", "3", "True"]);
});

await check("tuple branches of a conditional expression become arrays", async () => {
  const lines = await runPython(
    [
      "c = 1",
      "a, b = (-1, 0) if c < 0 else (0, 1)",
      "print(a, b)",
      "c = -1",
      "x, y = (-1, 0) if c < 0 else (0, 1)",
      "print(x, y)",
      "d = {'k': (1, 2) if c < 0 else (3, 4)}",
      "print(d['k'][0], d['k'][1])",
      "print(((5, 6) if c < 0 else (7, 8))[1])",
      "e = [v for v in ((1, 2) if c < 0 else (3, 4))]",
      "print(e)",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["0 1", "-1 0", "1 2", "6", "[1, 2]"]);
});

await check("f-strings still work", async () => {
  const lines = await runPython(
    ["a = 3", 'b = f"This is {a} and {a * 2}"', "print(b)", ""].join("\n"),
  );
  assert.deepEqual(lines, ["This is 3 and 6"]);
});

// --- python_truthiness ------------------------------------------------------
//
// Python containers are falsy when empty; JavaScript's `[]`/`{}` are truthy.
// The compiler lowers every boolean context through the baselib `ρσ_bool`, so
// `if not crits:` takes the "empty" branch (the bug this option was added
// for), `[] or x` evaluates to `x`, and `[] and x` evaluates to `[]`.

const TRUTHY = { python_truthiness: true };

await check("python_truthiness: bool()/if follow Python container truthiness", async () => {
  const lines = await runPython(
    [
      "def f(x):",
      "    return 1 if x else 0",
      "print(f([]), f({}), f(''), f(0), f(0.0), f(None), f(()))",
      "print(f([0]), f({'a': 1}), f(' '), f(1), f([[]]))",
      "print(bool([]), bool([0]), bool({}), bool({'a': 1}))",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, [
    "0 0 0 0 0 0 0",
    "1 1 1 1 1",
    "False True False True",
  ]);
});

await check("python_truthiness: `not` on containers", async () => {
  const lines = await runPython(
    [
      "print(not [], not [1], not {}, not {'a': 1}, not '', not 'x')",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["True False True False True False"]);
});

await check("python_truthiness: `and`/`or` return operands and short-circuit", async () => {
  const lines = await runPython(
    [
      "def boom():",
      "    print('BOOM')",
      "    return 'b'",
      "print([] and 'x')",
      "print([] or 'x')",
      "print([0] and 'x')",
      "print([0] or 'x')",
      "print(0 or '' or 'y')",
      "print('a' and '' and 'c')",
      "print(0 and boom())",
      "print([1] or boom())",
      "",
    ].join("\n"),
    TRUTHY,
  );
  // `boom()` must never run (both operands short-circuit).
  assert.deepEqual(lines, ["[]", "x", "x", "[0]", "y", "", "0", "[1]"]);
});

await check("python_truthiness: empty-list branch selection (the crits bug)", async () => {
  const lines = await runPython(
    [
      "crits = []",
      "if not crits:",
      "    print('single')",
      "else:",
      "    print('split', crits[0])",
      "crits.append(2)",
      "if not crits:",
      "    print('single')",
      "else:",
      "    print('split', crits[0])",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["single", "split 2"]);
});

await check("python_truthiness: while/comprehension/assert use Python truthiness", async () => {
  const lines = await runPython(
    [
      "items = [1, 2]",
      "times = 0",
      "while items:",
      "    items.pop()",
      "    times += 1",
      "print(times)",
      "flags = [[], [1], []]",
      "print([i for i in range(3) if flags[i]])",
      "assert [1]",
      "assert {'a': 1}",
      "print('asserts-pass')",
      "caught = False",
      "try:",
      "    assert []",
      "except AssertionError:",
      "    caught = True",
      "print(caught)",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["2", "[1]", "asserts-pass", "True"]);
});

await check("python_truthiness: numpy-style arrays", async () => {
  // Stub the numpy-ts NDArray surface (shape/size/dtype/tolist/item) the
  // baselib detects; the real arrays behave the same way.
  sandbox.fake_nd_empty = { shape: [0], size: 0, dtype: "float64", tolist: () => [] };
  sandbox.fake_nd_zero = {
    shape: [1],
    size: 1,
    dtype: "float64",
    item: () => 0,
    tolist: () => [0],
  };
  sandbox.fake_nd_two = {
    shape: [2],
    size: 2,
    dtype: "float64",
    item: () => 1,
    tolist: () => [1, 1],
  };
  const lines = await runPython(
    [
      "print(bool(fake_nd_empty), bool(fake_nd_zero))",
      "ambiguous = False",
      "try:",
      "    print(bool(fake_nd_two))",
      "except ValueError:",
      "    ambiguous = True",
      "print(ambiguous)",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["False False", "True"]);
});

await check("python_truthiness: __bool__ is honoured", async () => {
  sandbox.fake_tracker = { __bool__: () => false };
  const lines = await runPython(
    ["print(bool(fake_tracker), not fake_tracker)", ""].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["False True"]);
});

await check("python_truthiness: off by default keeps upstream JS truthiness", async () => {
  const lines = await runPython(
    ["print(1 if [] else 0)", "print([] or 'x', [] and 'x')", ""].join("\n"),
  );
  assert.deepEqual(lines, ["1", "[] x"]);
});

await check("python_truthiness: tricky operand shapes", async () => {
  const lines = await runPython(
    [
      "print((1, 2) and 3)",
      "print(() or 'empty')",
      "print(not (1 < 2))",
      "print('a' if (1, 2) else 'b')",
      "print(f\"{[] or 'f'}\")",
      "f = lambda: [] or 'lam'",
      "print(f())",
      "d = {'k': [] or 'v'}",
      "print(d['k'])",
      "g = [[1], []]",
      "print([(x or 'none') for x in g])",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ["3", "empty", "False", "a", "f", "lam", "v", '[[1], "none"]']);
});

await check("python_truthiness: and/or inside generators", async () => {
  // NOTE: a bare `yield` *nested inside* an expression is broken upstream
  // (`[] || yield "first";`), so only generator bodies are covered here.
  const lines = await runPython(
    [
      "def gen(flag):",
      "    yield [1] and flag",
      "    yield [] or 'y'",
      "    yield flag and []",
      "print(list(gen('x')))",
      "",
    ].join("\n"),
    TRUTHY,
  );
  assert.deepEqual(lines, ['["x", "y", []]']);
});

await check("python_truthiness: auto-await inside and/or stays valid", async () => {
  // `await` must stay in the same expression: wrapping the right operand in a
  // function would produce `() => await ...` (a syntax error) and break the
  // real-time scene renderer.
  const js = await compilePython(
    [
      "class Scene:",
      "    def play(self, *args, **kwargs):",
      "        return 'played'",
      "    def run(self):",
      "        first = self.play(1) or 'fallback'",
      "        second = [1] and self.play(2)",
      "        return first, second",
      "Scene().run()",
      "",
    ].join("\n"),
    { ...TRUTHY, await_scene_methods: true },
  );
  assert.match(js, /await self\.play\(/);
  assert.doesNotMatch(js, /=>\s*await\s/);
  vm.runInContext(js, sandbox);
});

await check("python truthiness: all()/any() (baselib, option-independent)", async () => {
  const lines = await runPython(
    [
      "print(all([[1], [2]]), all([[1], []]), all([]))",
      "print(any([[], [1]]), any([[], []]), any([]))",
      "print(all([{'a': 1}]), any([{}]), all([{}, 1]))",
      "",
    ].join("\n"),
  );
  assert.deepEqual(lines, ["True False True", "True False False", "True False False"]);
});

await check("await_scene_methods: self.move_camera is auto-awaited", async () => {
  // `move_camera` blocks on an internal play (ThreeDScene), so the
  // real-time renderer must await it like `play`/`wait`; otherwise the
  // camera animation runs detached and interactive 3D scenes never move.
  const js = await compilePython(
    [
      "class Demo:",
      "    def construct(self):",
      "        self.move_camera(phi=75, theta=30)",
      "        self.wait()",
      "",
    ].join("\n"),
    { ...TRUTHY, await_scene_methods: true },
  );
  assert.match(js, /await.*move_camera/);
});

await check("top-level function kwargs map through __argnames__", async () => {
  const calls = [];
  function rotate_vector(vector, angle) {
    calls.push([vector, angle]);
    return angle;
  }
  const core = createRuntimeCore({
    wanim: {},
    np: {},
    NDArray: class FakeNDArray {},
  });
  const wrapped = core.wrapWanimNamespace({ rotate_vector });
  sandbox.rotate_vector = wrapped.rotate_vector;
  sandbox.RIGHT = [1, 0, 0];
  sandbox.PI = Math.PI;
  const lines = await runPython("print(rotate_vector(RIGHT, angle=PI/2))\n");
  assert.deepEqual(lines, [String(Math.PI / 2)]);
  assert.deepEqual(calls, [[[1, 0, 0], Math.PI / 2]]);
});

await check("attribute callees are routed through getdot without a Mobject Proxy", async () => {
  const js = await compilePython(
    [
      "x = m.get_answer()",
      "y = m.width",
      "m.width = 3",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.match(js, /ρσ_call_attr\(ρσ_getdot\(m, "get_answer"\), "get_answer"\)\(\)/);
  assert.match(js, /ρσ_getdot\(m, "width"\)/);
  // Assignment targets stay lvalues, not helper calls.
  assert.match(js, /m\.width = 3/);
});

await check("nested helper can await an async sibling", async () => {
  const js = await compilePython(
    [
      "class Demo(Scene):",
      "    def construct(self):",
      "        def a():",
      "            b()",
      "        def b():",
      "            self.play(Create(Circle()))",
      "        a()",
      "",
    ].join("\n"),
    { operator_overloading: true, await_scene_methods: true },
  );
  assert.match(js, /async function a\(\)/);
  assert.match(js, /await b\(\)/);
  assert.match(js, /await a\(\)/);
});

await check("nested def with self.play is awaited at its call site", async () => {
  const js = await compilePython(
    [
      "class Demo(Scene):",
      "    def construct(self):",
      "        def step():",
      "            self.play(Create(Circle()))",
      "            self.wait(1)",
      "        step()",
      "        self.wait(2)",
      "",
    ].join("\n"),
    { operator_overloading: true, await_scene_methods: true },
  );
  assert.match(js, /async function step\(\)/);
  assert.match(js, /await step\(\)/);
});

await check("next_slide is auto-awaited and makes the method async", async () => {
  const js = await compilePython(
    [
      "class Demo(InteractiveScene):",
      "    def construct(self):",
      "        self.next_slide()",
      "        print('after')",
      "",
    ].join("\n"),
    { await_scene_methods: true },
  );
  assert.match(js, /async function construct/);
  assert.match(js, /await self\.next_slide\(\)/);
});

await check("direction-vector arithmetic lowers to ρσ_op_* helpers", async () => {
  const js = await compilePython(
    ["a = UP + DOWN", "b = 3 * UP", "c = UP * 3", ""].join("\n"),
    { operator_overloading: true },
  );
  assert.match(js, /ρσ_op_add\(UP, DOWN\)/);
  assert.match(js, /ρσ_op_mul\(3, UP\)/);
  assert.match(js, /ρσ_op_mul\(UP, 3\)/);
});

await check("item stores dispatch through __setitem__ (direct, augmented, tuple)", async () => {
  // `obj[key] = value` is `__setitem__` in Python.  It used to compile to a
  // raw JavaScript property write, so a VGroup tuple swap (`bars[j], bars[k]
  // = bars[k], bars[j]`) never reordered `submobjects` and later comparisons
  // highlighted non-adjacent bars.
  const lines = await runPython(
    [
      "class Box:",
      "    def __init__(self):",
      "        self.items = [10, 20, 30]",
      "        self.calls = []",
      "    def __setitem__(self, key, value):",
      "        self.calls.append((key, value))",
      "        self.items[key] = value",
      "    def __getitem__(self, key):",
      "        return self.items[key]",
      "",
      "box = Box()",
      "box[1] = 99",
      "box[2] += 5",
      "box[0], box[2] = box[2], box[0]",
      "print(box.items)",
      "print(len(box.calls))",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.deepEqual(lines, ["[35, 99, 10]", "4"]);
});

await check("attribute augmented assignment uses overloaded operators", async () => {
  // `obj.x += y` used to fall through to JavaScript's `+=`, which stringifies
  // arrays (`[0, 0, 0] + [1, 2, 3]`); route it through the same ρσ_op_*
  // helpers as a bare-name `x += y`.
  const js = await compilePython(
    ["c.v += [1, 2, 3]", "c.n += 2", "c.s += 'b'", "c.flag &= 1", ""].join("\n"),
    { operator_overloading: true },
  );
  assert.match(js, /c\.v = ρσ_iadd\(c\.v,/);
  assert.match(js, /c\.n = ρσ_iadd\(c\.n, 2\)/);
  assert.match(js, /c\.s = ρσ_iadd\(c\.s, "b"\)/);
  assert.match(js, /c\.flag = ρσ_iand\(c\.flag, 1\)/);
  assert.doesNotMatch(js, /c\.v \+=/);

  const lines = await runPython(
    [
      "class C:",
      "    def __init__(self):",
      "        self.n = 1",
      "        self.s = 'a'",
      "c = C()",
      "c.n += 2",
      "c.s += 'b'",
      "print(c.n, c.s)",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.deepEqual(lines, ["3 ab"]);
});

await check("augmented assignment prefers __iadd__/__isub__ over __add__", async () => {
  const lines = await runPython(
    [
      "class Acc:",
      "    def __init__(self):",
      "        self.v = 0",
      "    def __iadd__(self, x):",
      "        self.v += x",
      "        return self",
      "    def __isub__(self, x):",
      "        self.v -= x",
      "        return self",
      "a = Acc()",
      "b = a",
      "a += 2",
      "a -= 1",
      "print(a.v, b.v, a is b)",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.deepEqual(lines, ["1 1 True"]);
});

await check("slice stores dispatch through __setitem__ with a slice object", async () => {
  const lines = await runPython(
    [
      "class Sink:",
      "    def __init__(self):",
      "        self.got = None",
      "    def __setitem__(self, key, value):",
      "        self.got = (key.start, key.stop, value)",
      "sink = Sink()",
      "sink[1:3] = [7, 8]",
      "print(sink.got)",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.deepEqual(lines, ["[1, 3, [7, 8]]"]);
});

await check("item stores without __setitem__ keep plain array behavior", async () => {
  const lines = await runPython(
    [
      "items = [10, 20, 30]",
      "j = 0",
      "items[j] = 1",
      "items[j] += 4",
      "items[j], items[2] = items[2], items[j]",
      "print(items)",
      "",
    ].join("\n"),
    { operator_overloading: true },
  );
  assert.deepEqual(lines, ["[30, 20, 5]"]);
});

console.log(`\n${passed} passed`);
