import { expect, test } from "@playwright/test";

test("asks a question and shows the quote with its source", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Ask your notes").fill("Which breaker feeds the oven?");
  await page.getByRole("button", { name: "Ask", exact: true }).last().click();
  await expect(page.locator("blockquote").first()).toContainText("Breaker 14 feeds the oven");
  await expect(page.locator("figcaption").first()).toContainText("Kitchen/Oven Runbook.md");

  await page.getByRole("button", { name: "History" }).click();
  await expect(page.getByRole("heading", { name: "Which breaker feeds the oven?" })).toBeVisible();
});

test("says so when the notes do not answer", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Ask your notes").fill("Who won the 1998 World Cup?");
  await page.keyboard.press("Enter");
  await expect(page.getByText("I could not find that in your notes.")).toBeVisible();
  await expect(page.locator("blockquote")).toHaveCount(0);
});

for (const width of [1280, 390]) {
  test(`every screen opens without errors or sideways scrolling at ${width}px`, async ({ page }) => {
    const problems: string[] = [];
    page.on("console", (entry) => ["error", "warning"].includes(entry.type()) && problems.push(entry.text()));
    page.on("request", (request) => {
      if (new URL(request.url()).hostname !== "127.0.0.1") problems.push(`outside request: ${request.url()}`);
    });
    await page.setViewportSize({ width, height: 844 });
    await page.goto("/");
    for (const name of ["Ask", "History", "Links", "Held back", "Memory", "Evals"]) {
      await page.locator("nav").getByRole("button", { name }).click();
      await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
      await expect(page.getByText("Loading", { exact: true })).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${name} scrolls sideways`).toBe(true);
    }
    expect(problems).toEqual([]);
  });
}
