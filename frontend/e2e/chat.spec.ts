import { expect, test } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE_DOC_PATH = path.resolve(
  __dirname,
  "../../evals/corpus/nexus_rag_architecture.md"
);

test.describe("Multimodal RAG Chat & Eval Inspector E2E", () => {
  test("toggles Eval Inspector drawer, uploads document, streams SSE citations, and inspects trace", async ({
    page,
  }) => {
    await page.goto("/");

    // 1. Verify minimal empty state and toggleable Eval Inspector drawer (collapsed by default)
    await expect(page.getByText("What would you like to explore?")).toBeVisible();
    const drawer = page.getByTestId("eval-inspector-drawer");
    await expect(drawer).toBeHidden();

    await page.getByTestId("inspector-toggle-btn").click();
    await expect(drawer).toBeVisible();

    await page.getByTestId("inspector-toggle-btn").click();
    await expect(drawer).toBeHidden();

    // 2. Upload reference architecture markdown document via hidden file input
    const fileInput = page.getByTestId("file-upload-input");
    await fileInput.setInputFiles(SAMPLE_DOC_PATH);

    const attachedChip = page.getByTestId("attached-doc-chip");
    await expect(attachedChip).toBeVisible({ timeout: 30_000 });
    await expect(attachedChip).toContainText("nexus_rag_architecture.md");

    // 3. Submit a RAG query and verify real-time SSE token streaming + citations
    const chatInput = page.getByTestId("chat-input");
    await chatInput.fill(
      "Which Groq model is the primary reasoning model and what is the RRF constant k?"
    );
    await page.getByTestId("send-message-btn").click();

    const assistantMessage = page.getByTestId("assistant-message").first();
    await expect(assistantMessage).toBeVisible({ timeout: 30_000 });

    // Wait for streaming completion and citation badge or response text
    await expect(assistantMessage).toContainText(/gpt-oss-120b/i, { timeout: 45_000 });
    await expect(assistantMessage).toContainText(/60/);

    // 4. Verify clickable citation pill & citation preview modal
    const firstCitation = page.getByTestId("citation-pill-1");
    await expect(firstCitation).toBeVisible({ timeout: 15_000 });
    await firstCitation.click();

    const citationModal = page.getByTestId("citation-modal");
    await expect(citationModal).toBeVisible();
    await expect(citationModal).toContainText("nexus_rag_architecture.md");
    await page.keyboard.press("Escape");
    await expect(citationModal).toBeHidden();

    // 5. Open Inspector via message Inspect button and verify TTFT, active model, chunks & faithfulness
    await page.getByTestId("inspect-message-btn").first().click();
    await expect(drawer).toBeVisible();
    await expect(page.getByTestId("inspector-active-model")).toContainText("openai/gpt-oss-120b", {
      timeout: 20_000,
    });
    await expect(page.getByTestId("inspector-ttft")).toContainText("ms");
    await expect(page.getByTestId("inspector-chunk-1")).toBeVisible();
    await expect(page.getByTestId("inspector-faithfulness")).not.toHaveText("N/A", {
      timeout: 20_000,
    });
  });
});
