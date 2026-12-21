#!/usr/bin/env node
/**
 * H-15: Task Continuation Nudge
 * Fires on: Stop [*] (after quality gate passes)
 * Keeps the sprint loop going when tasks remain.
 *
 * Source of truth is GitHub issues (the backlog is being migrated there).
 * Counts ALL open issues as remaining work. If `gh` is unavailable,
 * unauthenticated, or offline, falls back to counting unchecked
 * BACKLOG.md checkboxes so the loop still works mid-migration.
 */
const {
  readBacklog,
  feedback,
  run,
  getProjectDir,
  commandExists,
} = require("./hook-utils");
const fs = require("fs");

// Only nudge in sprint mode
if (process.env.SPRINT_MODE !== "1") process.exit(0);

/** Resolve the gh CLI, which may not be on the hook's PATH on Windows. */
function resolveGh() {
  if (process.env.GH_PATH) return `"${process.env.GH_PATH}"`;
  if (commandExists("gh")) return "gh";
  const win = "C:/tools/gh/bin/gh.exe";
  if (fs.existsSync(win)) return `"${win}"`;
  return "gh"; // let it fail -> BACKLOG fallback
}

const GH = resolveGh();

/**
 * Count open GitHub issues (excluding pull requests).
 * Returns a non-negative count, or null if gh could not be queried.
 */
function countOpenIssues() {
  // --search "-linked:pr" is not needed; `gh issue list` already excludes PRs.
  const { exitCode, stdout } = run(
    `${GH} issue list --state open --limit 200 --json number`,
    getProjectDir(),
    { timeout: 15000 },
  );
  if (exitCode !== 0 || !stdout) return null;
  try {
    const issues = JSON.parse(stdout);
    return Array.isArray(issues) ? issues.length : null;
  } catch {
    return null;
  }
}

/** Fallback: count unchecked checkboxes in BACKLOG.md. */
function countBacklogTasks() {
  const backlog = readBacklog();
  if (!backlog) return null;
  return (backlog.match(/^- \[ \]/gm) || []).length;
}

let remaining = countOpenIssues();
let source = "open GitHub issue(s)";

if (remaining === null) {
  remaining = countBacklogTasks();
  source = "task(s) remaining in BACKLOG.md";
}

if (remaining === null) process.exit(0); // no source available

if (remaining > 0) {
  feedback("");
  feedback(`Quality gate passed. ${remaining} ${source}.`);
  feedback("Run /pick-task to start the next highest-priority unblocked task.");
  process.exit(2);
}
