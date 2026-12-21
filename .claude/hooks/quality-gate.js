#!/usr/bin/env node
/**
 * H-14: End-of-Turn Quality Gate  *** THE MOST CRITICAL HOOK ***
 * Fires on: Stop [*]
 * Claude CANNOT end a turn with broken tests, lint errors,
 * security issues, or merge conflicts. Exit 2 = keep working.
 *
 * Work is SCOPED to the files changed this session:
 *   - Python changes run only the owning module's test dir
 *     (shared/ or unknown paths fall back to the full suite).
 *   - UI changes run `vitest related` + eslint, never pytest.
 * This keeps the common case fast instead of re-running the
 * entire ~1,750-test suite on every turn.
 */
const { run, git, feedback, getProjectDir, normPath } = require("./hook-utils");
const path = require("path");
const fs = require("fs");

const projectDir = getProjectDir();
const logPath = path.join(projectDir, ".claude", "session-log.jsonl");

// Internal pytest timeout. Kept below the registered Stop-hook timeout in
// settings.json (600s) so a slow run fails cleanly here instead of being
// killed mid-flight by the harness.
const PYTEST_TIMEOUT = 540000;

// Skip if no files modified this session
if (!fs.existsSync(logPath)) process.exit(0);

let modified;
try {
  modified = [
    ...new Set(
      fs
        .readFileSync(logPath, "utf-8")
        .trim()
        .split("\n")
        .map((line) => {
          try {
            return JSON.parse(line).file;
          } catch {
            return null;
          }
        })
        .filter(Boolean),
    ),
  ];
} catch {
  process.exit(0);
}

if (modified.length === 0) process.exit(0);

// --- Classify changed files -------------------------------------------------
const rel = (file) => normPath(path.relative(projectDir, file));

// Map a Python file to the test dir that exercises it. Returns null when the
// change is cross-cutting (shared/) or unrecognized — caller runs full suite.
function pyTestDirFor(relPath) {
  if (relPath.startsWith("scripts/")) return undefined; // not under test
  if (relPath.startsWith("shared/")) return null; // cross-cutting -> full suite
  if (relPath.startsWith("quarry/")) return "quarry/tests";
  if (relPath.startsWith("forge/")) return "forge/tests";
  if (relPath.startsWith("foundry/")) return "foundry/tests";
  if (relPath.startsWith("hearth/")) return "hearth/tests";
  if (relPath.startsWith("tests/")) return "tests/integration";
  return null; // unknown py path -> be safe, full suite
}

const pyFiles = [];
const uiFiles = []; // ui/ source + test files (js/ts/tsx)
const pyTestTargets = new Set();
let pyFullSuite = false;
let runPytest = false;

for (const file of modified) {
  const relPath = rel(file);
  const ext = path.extname(relPath).toLowerCase();

  if (ext === ".py") {
    pyFiles.push(file);
    runPytest = true;
    const dir = pyTestDirFor(relPath);
    if (dir === null) pyFullSuite = true;
    else if (dir) pyTestTargets.add(dir);
  } else if (
    relPath.startsWith("ui/") &&
    [".js", ".jsx", ".ts", ".tsx"].includes(ext)
  ) {
    uiFiles.push(file);
  }
}

const uiDir = path.join(projectDir, "ui");
const hasPython =
  fs.existsSync(path.join(projectDir, "pyproject.toml")) ||
  fs.existsSync(path.join(projectDir, "pytest.ini")) ||
  fs.existsSync(path.join(projectDir, "setup.py")) ||
  fs.existsSync(path.join(projectDir, "tests"));

let failures = 0;
const report = [];

feedback("=== QUALITY GATE ===");

// 1. Tests (scoped to what changed) -----------------------------------------
feedback("[1/5] Tests...");
let ranSomething = false;

// 1a. Python
if (runPytest && hasPython) {
  ranSomething = true;
  let cmd;
  let scope;
  if (pyFullSuite || pyTestTargets.size === 0) {
    cmd = "python -m pytest --tb=short"; // uses testpaths from pyproject
    scope = "full suite";
  } else {
    const targets = [...pyTestTargets];
    cmd = `python -m pytest ${targets.join(" ")} --tb=short`;
    scope = targets.join(", ");
  }
  feedback(`  pytest (${scope})...`);
  const r = run(cmd, projectDir, { timeout: PYTEST_TIMEOUT });
  if (r.exitCode !== 0) {
    failures++;
    report.push(
      `FAIL: Tests failed:\n${r.stdout.split("\n").slice(-20).join("\n")}`,
    );
  } else {
    feedback("  Python tests passed.");
  }
}

// 1b. UI (vitest, scoped to related files)
if (uiFiles.length > 0 && fs.existsSync(path.join(uiDir, "package.json"))) {
  ranSomething = true;
  const uiRel = uiFiles.map((f) => normPath(path.relative(uiDir, f)));
  feedback(`  vitest related (${uiRel.length} file(s))...`);
  const r = run(
    `npx vitest related ${uiRel.map((f) => `"${f}"`).join(" ")} --run`,
    uiDir,
    { timeout: 300000 },
  );
  if (r.exitCode !== 0) {
    failures++;
    report.push(
      `FAIL: UI tests failed:\n${r.stdout.split("\n").slice(-20).join("\n")}`,
    );
  } else {
    feedback("  UI tests passed.");
  }
}

if (!ranSomething) feedback("  No testable changes detected.");

// 2. Lint changed files ------------------------------------------------------
feedback("[2/5] Linting...");
let lintFail = false;

for (const file of pyFiles) {
  if (!fs.existsSync(file)) continue;
  const { exitCode, stdout } = run(`ruff check "${file}"`, projectDir);
  if (exitCode !== 0 && stdout) {
    lintFail = true;
    report.push(`LINT: ${rel(file)}\n${stdout}`);
  }
}

const uiEslint = path.join(uiDir, "node_modules", ".bin", "eslint");
if (uiFiles.length > 0 && fs.existsSync(uiEslint)) {
  for (const file of uiFiles) {
    if (!fs.existsSync(file)) continue;
    const relToUi = normPath(path.relative(uiDir, file));
    const { exitCode, stdout } = run(`npx eslint "${relToUi}"`, uiDir);
    if (exitCode !== 0 && stdout) {
      lintFail = true;
      report.push(`LINT: ${rel(file)}\n${stdout}`);
    }
  }
}

if (lintFail) failures++;
else feedback("  Lint passed.");

// 3. Security scan (bandit, batched over all changed Python files) -----------
feedback("[3/5] Security scan...");
const pyExisting = pyFiles.filter((f) => fs.existsSync(f));
if (pyExisting.length > 0) {
  const { exitCode, stdout } = run(
    `bandit -q ${pyExisting.map((f) => `"${f}"`).join(" ")}`,
    projectDir,
  );
  if (exitCode !== 0 && stdout) {
    failures++;
    report.push(`SECURITY:\n${stdout}`);
  } else {
    feedback("  Security scan passed.");
  }
} else {
  feedback("  No Python files to scan.");
}

// 4. Secrets scan on git diff ------------------------------------------------
feedback("[4/5] Secrets scan...");
const diff = git("diff HEAD");
if (diff) {
  const secretPattern =
    /(?:api[_-]?key|secret|password|token|credential)\s*[:=]/i;
  const secretLines = diff
    .split("\n")
    .filter(
      (line) =>
        line.startsWith("+") &&
        !line.startsWith("+++") &&
        secretPattern.test(line) &&
        !/#.*TODO|#.*FIXME|\.example/.test(line),
    );
  if (secretLines.length > 0) {
    failures++;
    report.push(
      `SECRETS DETECTED in diff:\n${secretLines.slice(0, 5).join("\n")}`,
    );
  } else {
    feedback("  No secrets detected.");
  }
} else {
  feedback("  No diff to scan.");
}

// 5. Conflict check (only when commits are actually ahead of main) -----------
feedback("[5/5] Conflict check...");
const branch = git("branch --show-current");
if (branch && branch !== "main" && branch !== "master") {
  // Skip the network fetch entirely when there are no local commits to merge.
  const ahead = git("rev-list --count origin/main..HEAD");
  if (ahead && parseInt(ahead, 10) > 0) {
    git("fetch origin main --quiet");
    const mergeBase = git("merge-base HEAD origin/main");
    if (mergeBase) {
      const mergeTree = git(`merge-tree ${mergeBase} origin/main HEAD`);
      const conflicts = (mergeTree.match(/^<<<<<<</gm) || []).length;
      if (conflicts > 0) {
        failures++;
        report.push(
          `CONFLICT: ${conflicts} merge conflict(s) with origin/main. Rebase needed.`,
        );
      } else {
        feedback("  No conflicts with main.");
      }
    }
  } else {
    feedback("  Skipped (no local commits ahead of main).");
  }
} else {
  feedback("  Skipped (on main or no branch).");
}

// Verdict --------------------------------------------------------------------
feedback("");
if (failures > 0) {
  feedback(`=== QUALITY GATE FAILED (${failures} issue(s)) ===`);
  report.forEach((r) => feedback(r));
  feedback("");
  feedback("Fix all issues before completing this turn.");
  process.exit(2);
} else {
  feedback("=== QUALITY GATE PASSED ===");
  process.exit(0);
}
