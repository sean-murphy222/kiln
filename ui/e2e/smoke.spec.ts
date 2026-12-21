import { expect, test } from "@playwright/test";
import path from "path";

/**
 * Smoke story: the two things Kiln must always be able to do through the UI.
 *
 *   1. Quarry: create a project and ingest a document into retrievable chunks.
 *   2. Hearth: ask a question and get an answer with citations into that document.
 *
 * Runs against a live kiln_server with the default mock inference backend, so
 * the generated answer text is fixed but retrieval, chunking, and citation
 * plumbing are all real.
 */

const API = "http://127.0.0.1:8420";
const SLOT_ID = "e2e-mock-slot";
const SLOT_NAME = "E2E Mock Model";
const FIXTURE = path.join(__dirname, "fixtures", "field-manual.md");
const FIXTURE_NAME = path.basename(FIXTURE);

test.describe.configure({ mode: "serial" });

test.describe("Kiln smoke: ingest in Quarry, ask in Hearth", () => {
  test.beforeAll(async ({ request }) => {
    // Hearth refuses queries without a READY slot; register and load a mock one.
    const existing = await request.get(`${API}/api/hearth/models`);
    expect(existing.ok()).toBeTruthy();
    const { models } = (await existing.json()) as {
      models: { slot_id: string }[];
    };
    if (!models.some((m) => m.slot_id === SLOT_ID)) {
      const reg = await request.post(`${API}/api/hearth/models/register`, {
        data: {
          slot_id: SLOT_ID,
          display_name: SLOT_NAME,
          base_model_family: "phi",
        },
      });
      expect(reg.status()).toBe(201);
    }
    const load = await request.post(`${API}/api/hearth/models/${SLOT_ID}/load`);
    expect(load.ok()).toBeTruthy();
  });

  test("app shell loads and routes to Quarry", async ({ page }) => {
    await page.goto("/");
    await expect(page).toHaveURL(/#\/quarry/);
    await expect(
      page.getByRole("navigation", { name: /tool navigation/i }),
    ).toBeVisible();
  });

  test("create a project and ingest a markdown manual", async ({
    page,
    request,
  }) => {
    await page.goto("/#/quarry");

    // A fresh isolated backend shows the welcome screen. When a developer
    // reuses an already-running server that has a project, skip creation.
    const newProject = page.getByRole("button", { name: /new project/i });
    const addDoc = page.getByTitle("Add document");
    await expect(newProject.or(addDoc)).toBeVisible();
    if (await newProject.isVisible()) {
      await newProject.click();
      await page.getByPlaceholder("My RAG Project").fill("E2E Smoke");
      await page.getByRole("button", { name: "Create", exact: true }).click();
    }

    // A first visit opens the onboarding tour as a full-screen overlay that
    // intercepts clicks; dismiss it the way a user would.
    const skipTour = page.getByRole("button", { name: "Skip Tour", exact: true });
    await expect(skipTour.or(addDoc).first()).toBeVisible();
    if (await skipTour.isVisible()) {
      await skipTour.click();
      await expect(skipTour).toBeHidden();
    }

    const chooserPromise = page.waitForEvent("filechooser");
    await addDoc.click();
    const chooser = await chooserPromise;
    await chooser.setFiles(FIXTURE);

    // Sidebar lists the document; the default Diagnostic view reports a
    // non-zero chunk count for it.
    await expect(page.getByTitle(FIXTURE_NAME)).toBeVisible({
      timeout: 90_000,
    });
    await expect(
      page.getByText(new RegExp(`${FIXTURE_NAME}\\s+•\\s+[1-9]\\d* chunks`)),
    ).toBeVisible();

    // Backend agrees: the document was chunked into several retrievable units.
    const project = await request.get(`${API}/api/project`);
    expect(project.ok()).toBeTruthy();
    const body = (await project.json()) as {
      documents: { source_path: string; chunks: unknown[] }[];
    };
    const doc = body.documents.find((d) =>
      d.source_path.endsWith(FIXTURE_NAME),
    );
    expect(doc, "uploaded document present in project").toBeTruthy();
    expect(doc!.chunks.length).toBeGreaterThan(3);
  });

  test("Hearth answers with citations grounded in the ingested manual", async ({
    page,
  }) => {
    await page.goto("/#/hearth");
    await expect(page.getByText(SLOT_NAME).first()).toBeVisible();
    await expect(page.getByText(/Citations will appear here/)).toBeVisible();

    const input = page.getByPlaceholder(/Ask a question about your documents/i);
    await input.fill("How often should the hydraulic filter be replaced?");
    await input.press("Enter");

    // Mock inference returns a fixed answer; retrieval and citations are real.
    await expect(page.getByText(/I don't know/)).toBeVisible({
      timeout: 60_000,
    });
    await expect(page.getByText(/Citations will appear here/)).toBeHidden();

    const sourcesBadge = page
      .locator("span", { hasText: /^Sources$/ })
      .locator("..")
      .locator("span.rounded-full");
    await expect(sourcesBadge).toHaveText(/^[1-9]\d*$/);
  });
});
