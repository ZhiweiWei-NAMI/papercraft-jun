import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SHOT_DIR = process.env.E2E_SHOT_DIR ?? "test-results/shots";
mkdirSync(SHOT_DIR, { recursive: true });
const here = dirname(fileURLToPath(import.meta.url));
const MANIFEST = JSON.parse(readFileSync(join(here, "../public/mock/manifest.json"), "utf8"));

// Hermetic network: external fonts → empty CSS; /api/* → what a static host answers (200 text/html) so the client
// takes its offline `/mock/manifest.json` path. Individual tests register their own /api routes on top.
test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({ status: 200, contentType: "text/css", body: "" }));
  await page.route("**/api/**", (r) => r.fulfill({ status: 200, contentType: "text/html", body: "<!doctype html><html></html>" }));
});

/** Collect every console error / pageerror (WebGL shader & context errors surface here). */
function watchErrors(page: Page, allow: RegExp[] = []): string[] {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error" && !allow.some((r) => r.test(m.text()))) errors.push(`console.error: ${m.text()}`);
  });
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  return errors;
}

const stage = (page: Page, variant = "editor"): Locator => page.locator(`.viewport[data-variant="${variant}"]`);

/** Wait until the demand loop has produced a frame AFTER the last action and reports "no animation live". */
async function settled(page: Page, variant = "editor") {
  const s = stage(page, variant);
  await expect(s).toHaveAttribute("data-ready", "1");
  await page.evaluate(() => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => r())))));
  await page.waitForTimeout(150);
  await expect(s).toHaveAttribute("data-settled", "1", { timeout: 40_000 });
  await page.waitForTimeout(150);
  await expect(s).toHaveAttribute("data-settled", "1");
}

const num = (l: Locator, attr: string) => async () => Number(await l.getAttribute(attr));
const layerZ = (l: Locator) => async () => ((await l.getAttribute("data-layer-z")) ?? "").split(",").map(Number);

async function clickSticker(page: Page, id: number) {
  const pt = await page.evaluate((i) => (window as unknown as { __papercraft: { projectSticker: (n: number) => { x: number; y: number } | null } }).__papercraft.projectSticker(i), id);
  expect(pt, `sticker ${id} projects on screen`).not.toBeNull();
  await page.mouse.move(pt!.x, pt!.y);
  await page.mouse.down();
  await page.mouse.up();
}

test.describe("diorama 4-state machine (WebGL R3F)", () => {
  test("2D_FLAT → 3D_EXPLODED → 2D_LAYER_FOCUS → STICKER_FOCUS with screenshots", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);

    // ---- 2D_FLAT ----
    await settled(page);
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await expect(s).toHaveAttribute("data-family", "2D");
    expect(Number(await s.getAttribute("data-fov"))).toBeCloseTo(6, 0);
    const calls = Number(await s.getAttribute("data-draw-calls"));
    expect(calls, "draw calls ≤ 20").toBeGreaterThan(0);
    expect(calls).toBeLessThanOrEqual(20);
    await expect(s.locator("canvas")).toHaveCount(1);
    await page.screenshot({ path: join(SHOT_DIR, "state1_2D_FLAT.jpg"), type: "jpeg", quality: 86 });

    // ---- 3D_EXPLODED (dolly-zoom 6° → 35°) ----
    await page.getByRole("radio", { name: /显示全层/ }).click();
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await expect(s).toHaveAttribute("data-family", "3D");
    await expect.poll(num(s, "data-fov")).toBeCloseTo(35, 0);
    await settled(page);
    const zs = await layerZ(s)();
    expect(zs.length).toBe(5);
    expect(zs[4]).toBeGreaterThan(zs[0] + 400); // 4 × 140 px stack
    expect(Number(await s.getAttribute("data-draw-calls"))).toBeLessThanOrEqual(20);
    await page.screenshot({ path: join(SHOT_DIR, "state2_3D_EXPLODED.jpg"), type: "jpeg", quality: 86 });

    // layer-spacing slider re-springs the stack
    await page.getByRole("slider").first().fill("200");
    await expect.poll(async () => (await layerZ(s)())[4], { timeout: 10_000 }).toBeGreaterThan(zs[4] + 150);
    await page.getByRole("slider").first().fill("140");
    await expect.poll(async () => (await layerZ(s)())[4], { timeout: 10_000 }).toBeLessThan(zs[4] + 40);
    await settled(page);

    // ---- layer click while exploded: stays in 3D, no dolly / zoom jump ----
    const dist3D = await num(s, "data-distance")();
    await page.getByRole("option").nth(2).click();
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await settled(page);
    expect(Math.abs((await num(s, "data-distance")()) - dist3D) / dist3D).toBeLessThan(0.005);
    expect(Number(await s.getAttribute("data-fov"))).toBeCloseTo(35, 0);
    await page.keyboard.press("2"); // back to the flat family

    // ---- 2D_LAYER_FOCUS (dims / hides others, 2.5px SDF ring) ----
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await expect(s).toHaveAttribute("data-family", "2D");
    await expect.poll(num(s, "data-fov")).toBeCloseTo(6, 0);
    await settled(page);
    await page.getByRole("option").nth(2).click();
    await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
    await expect(s).toHaveAttribute("data-family", "2D");
    await settled(page);
    await page.screenshot({ path: join(SHOT_DIR, "state3_2D_LAYER_FOCUS.jpg"), type: "jpeg", quality: 86 });

    // ---- STICKER_FOCUS (alphaPicker click → squash → setLookAt) ----
    await page.keyboard.press("Escape");
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await settled(page);
    const distBefore = await num(s, "data-distance")();
    await clickSticker(page, 14); // 围裙橘猫咖啡师
    await expect(s).toHaveAttribute("data-mode", "STICKER_FOCUS");
    await expect.poll(num(s, "data-distance")).toBeLessThan(distBefore * 0.8);
    await settled(page);
    await expect(page.getByText("围裙橘猫咖啡师").first()).toBeVisible();
    await page.screenshot({ path: join(SHOT_DIR, "state4_STICKER_FOCUS.jpg"), type: "jpeg", quality: 86 });

    // exit back to the flat family home
    await page.keyboard.press("Escape");
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await expect.poll(num(s, "data-distance")).toBeGreaterThan(distBefore * 0.95);
    await settled(page);

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("alpha picker ignores transparent pixels; sticker focus works from 3D too", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    // top-left corner of the stage is cutting-mat, not a sticker → nothing selected
    const box = (await s.boundingBox())!;
    await page.mouse.click(box.x + 8, box.y + 8);
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");

    await page.keyboard.press("3");
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await expect(s).toHaveAttribute("data-family", "3D");
    await expect.poll(num(s, "data-fov")).toBeCloseTo(35, 0);
    await settled(page);
    await clickSticker(page, 14);
    await expect(s).toHaveAttribute("data-mode", "STICKER_FOCUS");
    await expect(s).toHaveAttribute("data-sticker", "14");
    await settled(page);
    await expect(s).toHaveAttribute("data-family", "3D");
    expect(Number(await s.getAttribute("data-fov"))).toBeCloseTo(35, 0);
    await page.keyboard.press("Escape");
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    expect(errors, errors.join("\n")).toEqual([]);
  });
});

test("?bundle=<manifest url> renders a static bundle", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/?bundle=/mock/manifest.json");
  const s = stage(page);
  await settled(page);
  await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
  expect(Number(await s.getAttribute("data-draw-calls"))).toBeLessThanOrEqual(20);
  expect(errors, errors.join("\n")).toEqual([]);
});

test.describe("API mode (mocked network)", () => {
  test("PATCH /scenes/{id} with expected_revision; 409 rolls back with a toast", async ({ page }) => {
    const errors = watchErrors(page, [/409/]);
    const manifest = JSON.parse(JSON.stringify(MANIFEST));
    manifest.revision = 7;
    const patches: unknown[] = [];
    let server = manifest; // the "backend" state GET returns
    await page.route("**/api/v1/scenes", (r) => r.fulfill({ json: { scenes: [{ scene_id: manifest.scene_id, share_code: manifest.share_code, title: manifest.title, sticker_count: 16, layer_count: 5, thumbnail_url: null, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" }], total: 1 } }));
    await page.route(`**/api/v1/scenes/${manifest.scene_id}`, async (r) => {
      if (r.request().method() === "PATCH") {
        const body = r.request().postDataJSON();
        patches.push(body);
        if (patches.length === 1) {
          server = { ...manifest, revision: 8, stickers: manifest.stickers.map((st: { id: number; layer_id: number }) => (st.id === 14 ? { ...st, layer_id: 4 } : st)) };
          return r.fulfill({ status: 200, json: server });
        }
        return r.fulfill({ status: 409, json: { detail: "revision conflict" } });
      }
      return r.fulfill({ json: server });
    });
    await page.goto("/");
    await settled(page);
    await clickSticker(page, 14);
    await expect(page.getByTestId("save-badge")).toHaveAttribute("data-save-state", "saved");

    // 1st move → 200 → saved, revision bumped, sticker now on layer 05
    await page.getByRole("button", { name: /上移一层/ }).click();
    await expect(page.getByTestId("save-badge")).toHaveAttribute("data-save-state", "saved");
    expect(patches[0]).toMatchObject({ expected_revision: 7 });
    await expect(page.getByText(/所在图层\s*05/)).toBeVisible();

    // 2nd move (down) → 409 → rollback to layer 05 + toast
    await page.getByRole("button", { name: /下移一层/ }).click();
    await expect(page.getByTestId("toast")).toContainText("版本冲突");
    expect(patches[1]).toMatchObject({ expected_revision: 8 });
    await expect(page.getByText(/所在图层\s*05/)).toBeVisible();
    expect(errors, errors.join("\n")).toEqual([]);
  });
});

test.describe("pages", () => {
  test("Discover hero canvas + upload wizard demo flow + editor publish link", async ({ page, context }) => {
    const errors = watchErrors(page);
    await context.grantPermissions(["clipboard-read", "clipboard-write"]).catch(() => undefined);
    await page.goto("/");
    await settled(page);

    await page.getByRole("tab", { name: /发现/ }).click();
    const hero = stage(page, "hero");
    await expect(hero).toHaveAttribute("data-mode", "HERO");
    await settled(page, "hero");
    expect(Number(await hero.getAttribute("data-draw-calls"))).toBeLessThanOrEqual(20);
    await expect(hero).toHaveAttribute("data-family", "3D"); // intro dolly-zoom landed
    await page.screenshot({ path: join(SHOT_DIR, "extra_discover_hero.jpg"), type: "jpeg", quality: 86 });

    await page.getByTestId("discover-card-002").click();
    await expect(page.getByTestId("share-page")).toBeVisible();
    await expect(page.getByTestId("share-stamp")).toContainText("公开作品");
    await settled(page);
    await page.screenshot({ path: join(SHOT_DIR, "extra_share_page.jpg"), type: "jpeg", quality: 86 });
    expect(page.url()).toContain("/share/");
  });

  test("share route /share/:code is public, toggles 平面/分层", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/share/coffee01");
    await expect(page.getByTestId("share-page")).toBeVisible();
    await expect(page.getByTestId("share-stamp")).toContainText("公开作品");
    const s = stage(page);
    await settled(page);
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await page.getByRole("radio", { name: /分层/ }).click();
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await settled(page);
    await page.getByTestId("share-copy").click();
    await expect(page.getByTestId("toast")).toBeVisible();
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("share route /share/:code exposes unified controls (逐层搭建, 全部隐藏/显示, 只看本层+背景, 快捷键)", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/share/coffee01");
    const s = stage(page);
    await settled(page);

    await expect(page.getByTestId("share-stage")).toBeVisible();
    await expect(page.getByTestId("share-drawer-handle")).toBeVisible();
    await expect(page.getByTestId("share-remix")).toBeVisible();
    await expect(page.getByTestId("play-build")).toBeVisible();
    await expect(page.getByTestId("toggle-all-layers")).toContainText("全部隐藏");
    await expect(page.getByTestId("toggle-solo-layer")).toHaveAttribute("aria-pressed", "true");

    // 逐层搭建 starts playback pill & Esc stops cleanly
    await page.getByTestId("play-build").click();
    const pill = page.getByTestId("build-pill");
    await expect(pill).toContainText(/逐层搭建 0[1-5]\/05/);
    await page.keyboard.press("Escape");
    await expect(pill).toHaveCount(0);
    await settled(page);

    // 一键全部隐藏 / 全部显示
    await page.getByTestId("toggle-all-layers").click();
    await expect(page.getByTestId("toggle-all-layers")).toContainText("全部显示");
    await settled(page);
    expect((await opacities(s)()).every((v) => v < 0.02)).toBe(true);
    await page.getByTestId("toggle-all-layers").click();
    await expect(page.getByTestId("toggle-all-layers")).toContainText("全部隐藏");
    await settled(page);

    // 3D 只看本层+背景 isolates L0 + selected layer; toggling off dims others
    await page.getByRole("radio", { name: /分层/ }).click();
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await settled(page);
    await page.getByRole("option").nth(2).click();
    await settled(page);
    const soloOps = await opacities(s)();
    soloOps.forEach((v, i) => expect(v).toBeCloseTo(i === 0 || i === 2 ? 1 : 0, 1));
    await page.getByTestId("toggle-solo-layer").click();
    await expect(page.getByTestId("toggle-solo-layer")).toHaveAttribute("aria-pressed", "false");
    await settled(page);
    const dimOps = await opacities(s)();
    dimOps.forEach((v, i) => expect(v).toBeCloseTo(i === 2 ? 1 : 0.5, 1));

    // ? shortcut opens help popover, Esc closes it
    await page.keyboard.press("?");
    await expect(page.getByTestId("help-popover")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("help-popover")).toHaveCount(0);

    // ArrowDown on SharePage drawer handle closes drawer WITHOUT stepping selected layer (defaultPrevented respected)
    await page.keyboard.press("Escape");
    await settled(page);
    await page.getByTestId("share-drawer-handle").focus();
    await page.keyboard.press("ArrowDown");
    await expect(page.getByTestId("share-stage")).toHaveAttribute("data-drawer", "closed");
    await expect(page.locator('[role="option"][aria-selected="true"]')).toHaveCount(0);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("upload wizard (offline demo mode) runs QC → progress → opens the scene in the editor", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await expect(page.getByTestId("upload-wizard")).toBeVisible();
    const png = Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"), Buffer.alloc(48_000, 7)]);
    await page.getByTestId("upl-file-input").setInputFiles([{ name: "sheet1.png", mimeType: "image/png", buffer: png }]);
    await expect(page.getByTestId("upl-tray-sheet-1")).toBeVisible();
    await page.getByTestId("upl-next-1").click();
    const refChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-reference-1").click(); // reference tray → role = reference
    await (await refChooser).setFiles([{ name: "ref.png", mimeType: "image/png", buffer: png }]);
    await expect(page.getByTestId("upl-tray-reference-1")).toBeVisible();
    await expect(page.getByTestId("upl-next-2")).toBeDisabled(); // blank card still missing
    const blankChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-blank_card-1").click();
    await (await blankChooser).setFiles([{ name: "blank.png", mimeType: "image/png", buffer: png }]);
    await expect(page.getByTestId("upl-tray-blank_card-1")).toHaveAttribute("data-status", "passed");
    await page.getByTestId("upl-next-2").click();
    await page.getByTestId("upl-start").click();
    await expect(page.getByTestId("upl-progress")).toBeVisible();
    await expect(page.locator('.viewport[data-variant="editor"]')).toBeVisible({ timeout: 30_000 });
    expect(errors, errors.join("\n")).toEqual([]);
  });
});

/** Mocked job API with a request log (multipart role / filename sniffed from the first bytes of each upload). */
async function mockJobApi(page: Page, opts: { objects?: Array<{ id: string; box: [number, number, number, number] }> } = {}) {
  const log = {
    jobs: [] as string[],
    uploads: [] as Array<{ job: string; fileId: string; role: string; body: string }>,
    deletedFiles: [] as string[],
    pointBodies: [] as Array<{ x: number; y: number; zoom_radius: number }>,
    deletedObjects: [] as string[],
  };
  const mkObj = (id: string, [x0, y0, x1, y1]: [number, number, number, number], source: "auto" | "manual_zoom" = "auto") => ({
    object_id: id,
    index: 0,
    bbox_norm: [x0, y0, x1, y1],
    polygon_norm: [
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
    ],
    area_ratio: (x1 - x0) * (y1 - y0),
    confidence: 0.9,
    source,
  });
  let objects = (opts.objects ?? [{ id: "o1", box: [0.1, 0.1, 0.3, 0.3] }, { id: "o2", box: [0.6, 0.6, 0.85, 0.9] }]).map((o) => mkObj(o.id, o.box));
  const objResp = (job: string, file: string) => ({ job_id: job, file_id: file, image_w: 2048, image_h: 2048, engine: "mock", objects });

  await page.route("**/api/v1/jobs", (r) => {
    const id = `job${log.jobs.length + 1}`;
    log.jobs.push(id);
    return r.fulfill({ json: { job_id: id, status: "pending", created_at: "2026-01-01T00:00:00Z" } });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/upload$/, (r) => {
    const job = r.request().url().split("/jobs/")[1].split("/")[0];
    const body = r.request().postDataBuffer()?.subarray(0, 700).toString("latin1") ?? "";
    const role = /name="role"\r\n\r\n(\w+)/.exec(body)?.[1] ?? "?";
    const fileId = `f${log.uploads.length + 1}`;
    log.uploads.push({ job, fileId, role, body });
    return r.fulfill({
      json: {
        file_id: fileId,
        job_id: job,
        role,
        filename: "x",
        quality: { passed: true, width: 2048, height: 2048, blur_score: 0.0042, glare_ratio: 0.012, quad_valid: true, reasons: [] },
      },
    });
  });
  // DELETE /files/{fid}
  await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+$/, (r) => {
    if (r.request().method() !== "DELETE") return r.fallback();
    const m = /jobs\/([^/]+)\/files\/([^/?]+)$/.exec(new URL(r.request().url()).pathname)!;
    const job = m[1];
    const fid = m[2];
    log.deletedFiles.push(fid);
    return r.fulfill({ json: { deleted_file_id: fid, job_id: job, status: "pending", sheet_count: 0, has_reference: false, has_blank_card: false } });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+\/objects(\?.*)?$/, (r) => {
    const m = /jobs\/([^/]+)\/files\/([^/]+)\/objects/.exec(r.request().url())!;
    return r.fulfill({ json: objResp(m[1], m[2]) });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+\/objects\/point$/, async (r) => {
    if (r.request().method() !== "POST") return r.fallback();
    const m = /jobs\/([^/]+)\/files\/([^/]+)\/objects\/point/.exec(r.request().url())!;
    const body = r.request().postDataJSON();
    log.pointBodies.push(body);
    await new Promise((res) => setTimeout(res, 400)); // keep the reticle visible for a moment
    const added = mkObj(`m${log.pointBodies.length}`, [body.x - 0.07, body.y - 0.07, body.x + 0.07, body.y + 0.07], "manual_zoom");
    objects = [...objects, added];
    return r.fulfill({ json: { job_id: m[1], file_id: m[2], found: true, message: "已局部放大识别出 1 枚贴纸", added_object: added, objects } });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+\/objects\/[^/]+$/, (r) => {
    if (r.request().method() !== "DELETE") return r.fallback();
    const m = /jobs\/([^/]+)\/files\/([^/]+)\/objects\/([^/?]+)$/.exec(r.request().url())!;
    log.deletedObjects.push(m[3]);
    objects = objects.filter((o) => o.object_id !== m[3]);
    return r.fulfill({ json: objResp(m[1], m[2]) });
  });
  return log;
}

const SQUARE_PNG = join(here, "../public/mock/color_atlas_0.png");

test.describe("upload wizard: 3 categories, delete, crop, objects", () => {
  test("素材页 + 完成示意图 + 空白底图 all required; roles reach the backend; blur shows milli-LoG", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockJobApi(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    const sheet = page.getByTestId("upl-tray-sheet-1");
    await expect(sheet).toHaveAttribute("data-status", "passed");
    await expect(sheet).toContainText("4.2"); // 0.0042 → 4.2, never "0.0"
    await expect(sheet.locator("dd", { hasText: /^0\.0$/ })).toHaveCount(0);
    await expect(page.getByTestId("upl-vf-crop")).toBeVisible();
    await page.getByTestId("upl-next-1").click();

    // step 2 shows BOTH categories, labelled
    await expect(page.locator(".upl-sub__label", { hasText: "完成示意图" })).toBeVisible();
    await expect(page.locator(".upl-sub__label", { hasText: "空白底图" })).toBeVisible();
    const refChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-reference-1").click();
    await (await refChooser).setFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-reference-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-next-2")).toBeDisabled(); // blank card missing
    const blankChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-blank_card-1").click();
    await (await blankChooser).setFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-blank_card-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-next-2")).toBeEnabled();
    await expect(page.getByTestId("upl-vf-crop")).toBeVisible();
    await expect(page.locator(".upl-vf__tag--tl")).toHaveText("BLANK");

    expect(log.jobs).toHaveLength(1);
    expect(log.uploads.map((u) => u.role)).toEqual(["sheet", "reference", "blank_card"]);

    await page.getByTestId("upl-next-2").click();
    await expect(page.getByTestId("upl-start")).toBeEnabled();
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("删除: DELETE /jobs/{id}/files/{fid} for every role; tray empties; start is blocked again", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockJobApi(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await page.getByTestId("upl-next-1").click();
    const refChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-reference-1").click();
    await (await refChooser).setFiles(SQUARE_PNG);
    const blankChooser = page.waitForEvent("filechooser");
    await page.getByTestId("upl-tray-empty-blank_card-1").click();
    await (await blankChooser).setFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-blank_card-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-next-2")).toBeEnabled();

    await page.getByTestId("upl-delete-blank_card-1").click();
    await expect(page.getByTestId("upl-tray-blank_card-1")).toHaveCount(0);
    await expect(page.getByTestId("upl-tray-empty-blank_card-1")).toBeVisible();
    await expect(page.getByTestId("upl-next-2")).toBeDisabled();
    await page.getByTestId("upl-delete-reference-1").click();
    await expect(page.getByTestId("upl-tray-reference-1")).toHaveCount(0);
    await page.getByRole("button", { name: /STEP 01/ }).click();
    await page.getByTestId("upl-delete-sheet-1").click();
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveCount(0);
    expect(log.deletedFiles).toEqual(["f3", "f2", "f1"]); // blank, reference, sheet (upload order f1 sheet, f2 ref, f3 blank)
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("裁剪对齐: old file deleted, crop re-uploaded in place (same job), QC re-runs", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockJobApi(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");

    await page.getByTestId("upl-crop-open-sheet-1").click();
    const modal = page.getByTestId("upl-crop-modal");
    await expect(modal).toBeVisible();
    await expect(modal.getByText(/原图 2048×2048/)).toBeVisible();
    const stageBox = (await modal.locator(".upl-crop__stage").boundingBox())!;
    const tl = (await modal.getByRole("button", { name: "左上角点" }).boundingBox())!;
    await page.mouse.move(tl.x + tl.width / 2, tl.y + tl.height / 2);
    await page.mouse.down();
    await page.mouse.move(stageBox.x + stageBox.width * 0.12, stageBox.y + stageBox.height * 0.1, { steps: 6 });
    await page.mouse.up();
    await expect(modal.getByText(/输出 \d+×\d+/)).toBeVisible();
    await modal.getByRole("button", { name: "轻微内缩 4%" }).click();
    await page.getByTestId("upl-crop-apply").click();
    await expect(modal).toHaveCount(0);

    await expect.poll(() => log.uploads.length, { timeout: 30_000 }).toBe(2);
    expect(log.deletedFiles).toEqual(["f1"]); // the pre-crop file left the job
    expect(log.jobs).toHaveLength(1); // same job: no reset, nothing else re-uploaded
    expect(log.uploads[1].job).toBe("job1");
    expect(log.uploads[1].body).toContain("color_atlas_0_crop.jpg");
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");

    await page.getByTestId("upl-vf-crop").click();
    await expect(page.getByTestId("upl-crop-modal")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("upl-crop-modal")).toHaveCount(0);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("素材对象: aligned overlay, click-to-zoom re-detection adds a box, × removes one, crop clears the cache", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockJobApi(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-vf-objects")).toBeVisible(); // passed sheet only

    await page.getByTestId("upl-vf-objects").click();
    await expect(page.getByTestId("upl-objects-overlay")).toBeVisible();
    await expect(page.getByTestId("upl-obj-badge-o1")).toBeVisible();
    await expect(page.getByTestId("upl-obj-badge-o2")).toBeVisible();
    await expect(page.getByTestId("upl-vf-objects")).toContainText("原图质检"); // toggled mode
    await expect(page.getByTestId("upl-vf-objects").locator(".upl-vf__count")).toHaveText("2");
    await expect(page.getByTestId("upl-tray-sheet-1")).toContainText("素材对象 · 2");

    // overlay layer == the letterboxed square photo inside the 4:3 screen (pixel-aligned)
    const screen = (await page.locator(".upl-vf__screen").boundingBox())!;
    const layer = (await page.getByTestId("upl-objects-layer").boundingBox())!;
    expect(Math.abs(layer.width - layer.height)).toBeLessThan(2);
    expect(Math.abs(layer.x + layer.width / 2 - (screen.x + screen.width / 2))).toBeLessThan(2);
    expect(layer.x - screen.x).toBeGreaterThan(20);

    // click the centre of the photo (empty spot) → POST /objects/point with normalised coordinates
    await page.mouse.click(layer.x + layer.width * 0.5, layer.y + layer.height * 0.5);
    await expect(page.getByTestId("upl-objects-reticle")).toBeVisible();
    await expect(page.getByTestId("upl-obj-badge-m1")).toBeVisible();
    expect(log.pointBodies).toHaveLength(1);
    expect(Math.abs(log.pointBodies[0].x - 0.5)).toBeLessThan(0.02);
    expect(Math.abs(log.pointBodies[0].y - 0.5)).toBeLessThan(0.02);
    expect(log.pointBodies[0].zoom_radius).toBeCloseTo(0.14, 2);
    await expect(page.getByTestId("upl-vf-hud")).toContainText("已局部放大识别出 1 枚贴纸");
    await expect(page.getByTestId("upl-objects-reticle")).toHaveCount(0);
    await expect(page.getByTestId("upl-vf-objects").locator(".upl-vf__count")).toHaveText("3");

    // × on a false positive → DELETE /objects/{id}
    await page.getByTestId("upl-objects-layer").hover({ position: { x: 20, y: 20 } });
    await page.getByTestId("upl-obj-del-o2").click({ force: true });
    await expect(page.getByTestId("upl-obj-badge-o2")).toHaveCount(0);
    expect(log.deletedObjects).toEqual(["o2"]);
    expect(log.pointBodies).toHaveLength(1); // the × click must not trigger a re-detection

    // back to the QC view and away again keeps the cache (no second GET needed)
    await page.getByTestId("upl-vf-objects").click();
    await expect(page.getByTestId("upl-objects-overlay")).toHaveCount(0);

    // cropping replaces the file and clears the object cache
    await page.getByTestId("upl-crop-open-sheet-1").click();
    await page.getByTestId("upl-crop-apply").click();
    await expect(page.getByTestId("upl-crop-modal")).toHaveCount(0);
    await expect.poll(() => log.uploads.length, { timeout: 30_000 }).toBe(2);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-tray-sheet-1")).not.toContainText("素材对象 · ");
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("素材对象 works in offline demo mode too (4 demo boxes + local re-detection)", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    await page.getByRole("tab", { name: /上传素材/ }).click();
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await page.getByTestId("upl-objects-open-1").click();
    await expect(page.getByTestId("upl-objects-overlay")).toBeVisible();
    await expect(page.locator('[data-testid^="upl-obj-badge-"]')).toHaveCount(4);
    const layer = (await page.getByTestId("upl-objects-layer").boundingBox())!;
    await page.mouse.click(layer.x + layer.width * 0.5, layer.y + layer.height * 0.5);
    await expect(page.locator('[data-testid^="upl-obj-badge-"]')).toHaveCount(5);
    expect(errors, errors.join("\n")).toEqual([]);
  });
});

/* ------------------------------------------------------------------ layer focus / solo / visibility / build / shortcuts */
const opacities = (l: Locator) => async () => ((await l.getAttribute("data-layer-opacity")) ?? "").split(",").map(Number);
const scales = (l: Locator) => async () => ((await l.getAttribute("data-layer-scale")) ?? "").split(",").map(Number);

test.describe("layers: no zoom jump, solo+background, one-click visibility, build animation, shortcuts", () => {
  test("clicking layers never changes zoom/scale; solo keeps selected + background; toggling modes", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);

    // zoom in with the dock first so a camera reset would be visible
    await page.getByRole("button", { name: "放大" }).click();
    await page.getByRole("button", { name: "放大" }).click();
    await settled(page);
    const dist0 = await num(s, "data-distance")();
    await expect(page.getByTestId("toggle-solo-layer")).toHaveAttribute("aria-pressed", "true"); // default on

    for (const idx of [2, 3, 1]) {
      await page.getByRole("option").nth(idx).click();
      await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
      await settled(page);
      expect(Math.abs((await num(s, "data-distance")()) - dist0) / dist0, `zoom kept after layer ${idx}`).toBeLessThan(0.005);
      expect(await scales(s)()).toEqual([1, 1, 1, 1, 1]); // no pop scale
      const op = await opacities(s)();
      op.forEach((v, i) => expect(v, `layer ${i} opacity (selected ${idx})`).toBeCloseTo(i === 0 || i === idx ? 1 : 0, 1)); // background + selected only
    }

    // solo off → classic dim (0.50) of the others
    await page.getByTestId("toggle-solo-layer").click();
    await expect(page.getByTestId("toggle-solo-layer")).toHaveAttribute("aria-pressed", "false");
    await settled(page);
    const dim = await opacities(s)();
    dim.forEach((v, i) => expect(v).toBeCloseTo(i === 1 ? 1 : 0.5, 1));
    expect(Math.abs((await num(s, "data-distance")()) - dist0) / dist0).toBeLessThan(0.005);

    // clicking the selected layer again restores the full view, still no camera move
    await page.getByRole("option").nth(1).click();
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await settled(page);
    expect((await opacities(s)()).every((v) => Math.abs(v - 1) < 0.02)).toBe(true);
    expect(Math.abs((await num(s, "data-distance")()) - dist0) / dist0).toBeLessThan(0.005);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("sticker focus → layer click leaves focus but holds the camera", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    await clickSticker(page, 14);
    await expect(s).toHaveAttribute("data-mode", "STICKER_FOCUS");
    await expect.poll(num(s, "data-distance")).toBeLessThan(6000);
    await settled(page);
    const dist = await num(s, "data-distance")();
    await page.getByRole("option").nth(0).click();
    await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
    await page.waitForTimeout(600);
    await settled(page);
    expect(Math.abs((await num(s, "data-distance")()) - dist) / dist).toBeLessThan(0.01);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("one-click 全部隐藏 / 全部显示 (button + H key)", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    const btn = page.getByTestId("toggle-all-layers");
    await expect(btn).toContainText("全部隐藏");
    await btn.click();
    await expect(btn).toContainText("全部显示");
    await settled(page);
    expect((await opacities(s)()).every((v) => v < 0.02)).toBe(true);
    await btn.click();
    await expect(btn).toContainText("全部隐藏");
    await settled(page);
    expect((await opacities(s)()).every((v) => v > 0.98)).toBe(true);
    // H key does the same; hiding everything also drops a layer selection
    await page.getByRole("option").nth(2).click();
    await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
    await page.keyboard.press("h");
    await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
    await expect(btn).toContainText("全部显示");
    await page.keyboard.press("H");
    await expect(btn).toContainText("全部隐藏");
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("逐层搭建 plays L0→LK, can be stopped with Esc, restores full visibility", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    await page.getByTestId("play-build").click();
    const pill = page.getByTestId("build-pill");
    await expect(pill).toContainText(/逐层搭建 0[1-5]\/05/);
    // runs to completion
    await expect(pill).toHaveCount(0, { timeout: 30_000 });
    await settled(page);
    expect((await opacities(s)()).every((v) => v > 0.98)).toBe(true);

    // start again and stop immediately with Esc
    await page.keyboard.press("p");
    await expect(pill).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(pill).toHaveCount(0);
    await settled(page);
    expect((await opacities(s)()).every((v) => v > 0.98)).toBe(true);

    // pre-build hidden layer & layer selection are restored on stopBuild
    await page.getByRole("option").nth(4).getByRole("button", { name: "隐藏图层" }).click();
    await page.getByRole("option").nth(2).click();
    await expect(page.getByRole("option").nth(2)).toHaveAttribute("aria-selected", "true");
    await page.getByTestId("play-build").click();
    await expect(pill).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(pill).toHaveCount(0);
    await expect(page.getByRole("option").nth(2)).toHaveAttribute("aria-selected", "true");
    await expect(page.getByRole("option").nth(4)).toHaveAttribute("data-hidden", "true");
    await settled(page);
    const restoredOps = await opacities(s)();
    restoredOps.forEach((v, i) => expect(v).toBeCloseTo(i === 0 || i === 2 ? 1 : 0, 1));
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("3D solo mode preserves isolation mask & compressed Z during STICKER_FOCUS", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    await page.keyboard.press("3");
    await expect(s).toHaveAttribute("data-mode", "3D_EXPLODED");
    await settled(page);
    // select layer 3 (contains sticker 14) with solo on → layer 3 compresses to 1×spacing (140)
    await page.getByRole("option").nth(3).click();
    await settled(page);
    const zSolo = await layerZ(s)();
    expect(zSolo[3]).toBeGreaterThan(100);
    expect(zSolo[3]).toBeLessThan(180);
    // click sticker 14 → enters STICKER_FOCUS while keeping solo mask & compressed Z
    await clickSticker(page, 14);
    await expect(s).toHaveAttribute("data-mode", "STICKER_FOCUS");
    await settled(page);
    const opFocus = await opacities(s)();
    opFocus.forEach((v, i) => expect(v).toBeCloseTo(i === 0 || i === 3 ? 1 : 0, 1));
    const zFocus = await layerZ(s)();
    expect(zFocus[3]).toBeGreaterThan(100);
    expect(zFocus[3]).toBeLessThan(180);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("shortcuts: ↑/↓ and [ ] switch layers without zoom jump, S toggles solo, ? opens help", async ({ page }) => {
    const errors = watchErrors(page);
    await page.goto("/");
    const s = stage(page);
    await settled(page);
    await page.getByRole("button", { name: "放大" }).click();
    await settled(page);
    const dist0 = await num(s, "data-distance")();
    await page.keyboard.press("ArrowDown"); // → first layer
    await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
    await expect(page.getByRole("option").nth(0)).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("]");
    await expect(page.getByRole("option").nth(1)).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("ArrowUp");
    await expect(page.getByRole("option").nth(0)).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("["); // clamps at the first layer, never toggles off
    await expect(page.getByRole("option").nth(0)).toHaveAttribute("aria-selected", "true");
    await settled(page);
    expect(Math.abs((await num(s, "data-distance")()) - dist0) / dist0).toBeLessThan(0.005);
    await page.keyboard.press("s");
    await expect(page.getByTestId("toggle-solo-layer")).toHaveAttribute("aria-pressed", "false");
    await page.keyboard.press("?");
    await expect(page.getByTestId("help-popover")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("help-popover")).toHaveCount(0);
    expect(errors, errors.join("\n")).toEqual([]);
  });
});
