import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { createServer } from "node:http";
import type { Server } from "node:http";
import type { AddressInfo } from "node:net";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const SQUARE_PNG = join(here, "../public/mock/color_atlas_0.png");

test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({ status: 200, contentType: "text/css", body: "" }));
  await page.route("**/api/**", (r) => r.fulfill({ status: 200, contentType: "text/html", body: "<!doctype html><html></html>" }));
});

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(`console.error: ${m.text()}`));
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  return errors;
}

interface Quality {
  passed: boolean;
  width: number;
  height: number;
  blur_score: number;
  glare_ratio: number;
  quad_valid: boolean;
  reasons: string[];
  detected_quad_norm?: number[][] | null;
  auto_cropped: boolean;
}
const quality = (over: Partial<Quality> = {}): Quality => ({
  passed: true,
  width: 2048,
  height: 2048,
  blur_score: 0.0042,
  glare_ratio: 0.012,
  quad_valid: true,
  reasons: [],
  detected_quad_norm: null,
  auto_cropped: false,
  ...over,
});

/** Mocked job API; `respond(n)` decides the n-th upload's quality / preview_url / delay. */
async function mockUpload(
  page: Page,
  respond: (n: number) => { quality: Quality; preview_url?: string | null; delayMs?: number } = () => ({ quality: quality() }),
) {
  const log = { uploads: [] as Array<{ role: string; autoCrop: string; body: Buffer; head: string }>, deleted: [] as string[], jobs: 0, inflight: 0, maxInflight: 0 };
  await page.route("**/api/v1/jobs", (r) => {
    log.jobs++;
    return r.fulfill({ json: { job_id: "job1", status: "pending", created_at: "2026-01-01T00:00:00Z" } });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/upload$/, async (r) => {
    const body = r.request().postDataBuffer() ?? Buffer.alloc(0);
    const head = body.subarray(0, 700).toString("latin1");
    const n = log.uploads.length;
    log.uploads.push({ role: /name="role"\r\n\r\n(\w+)/.exec(head)?.[1] ?? "?", autoCrop: /name="auto_crop"\r\n\r\n(\w+)/.exec(head)?.[1] ?? "?", body, head });
    const res = respond(n);
    log.maxInflight = Math.max(log.maxInflight, ++log.inflight);
    if (res.delayMs) await new Promise((x) => setTimeout(x, res.delayMs));
    log.inflight--;
    return r.fulfill({
      json: { file_id: `f${n + 1}`, job_id: "job1", role: log.uploads[n].role, filename: "x", quality: res.quality, preview_url: res.preview_url ?? null },
    });
  });
  await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+$/, (r) => {
    if (r.request().method() !== "DELETE") return r.fallback();
    const fid = /files\/([^/?]+)$/.exec(new URL(r.request().url()).pathname)![1];
    log.deleted.push(fid);
    return r.fulfill({ json: { deleted_file_id: fid, job_id: "job1", status: "pending", sheet_count: 0, has_reference: false, has_blank_card: false } });
  });
  return log;
}

const toUpload = async (page: Page) => {
  await page.goto("/");
  await page.getByRole("tab", { name: /上传素材/ }).click();
};

/** width/height of the first JPEG found inside a (multipart) buffer, via its SOF marker. */
function jpegSize(buf: Buffer): { w: number; h: number } | null {
  let i = buf.indexOf(Buffer.from([0xff, 0xd8, 0xff]));
  if (i < 0) return null;
  i += 2;
  while (i + 9 < buf.length) {
    if (buf[i] !== 0xff) return null;
    const m = buf[i + 1];
    const len = buf.readUInt16BE(i + 2);
    if ((m >= 0xc0 && m <= 0xc3) || (m >= 0xc5 && m <= 0xc7) || (m >= 0xc9 && m <= 0xcb)) return { h: buf.readUInt16BE(i + 5), w: buf.readUInt16BE(i + 7) };
    i += 2 + len;
  }
  return null;
}

test.describe("upload: closed boundary, auto-crop preview, progress, pre-shrink", () => {
  test("detected_quad_norm renders a closed boundary aligned to the photo; hidden in 素材对象 view", async ({ page }) => {
    const errors = watchErrors(page);
    const quad = [
      [0.1, 0.15],
      [0.9, 0.1],
      [0.92, 0.88],
      [0.08, 0.9],
    ];
    const log = await mockUpload(page, () => ({ quality: quality({ detected_quad_norm: quad }) }));
    await toUpload(page);
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");

    const cb = page.getByTestId("upl-closed-boundary");
    await expect(cb).toBeVisible();
    await expect(cb).toContainText("边界已闭合");
    await expect(cb.locator(".upl-cb__pin")).toHaveCount(4);
    await expect(page.getByTestId("upl-closed-boundary-poly")).toHaveAttribute("points", "0.1,0.15 0.9,0.1 0.92,0.88 0.08,0.9");

    // closed polygon, pixel-aligned to the letterboxed (square) photo inside the 4:3 screen
    const screen = (await page.locator(".upl-vf__screen").boundingBox())!;
    const layer = (await page.getByTestId("upl-closed-boundary-layer").boundingBox())!;
    expect(Math.abs(layer.width - layer.height)).toBeLessThan(2);
    expect(Math.abs(layer.x + layer.width / 2 - (screen.x + screen.width / 2))).toBeLessThan(2);
    expect(layer.x - screen.x).toBeGreaterThan(20);

    // auto_crop=true; this 2.4 MB PNG is over the 1.2 MiB cap → pre-shrunk to a JPEG before upload
    expect(log.uploads[0].autoCrop).toBe("true");
    expect(log.uploads[0].head).toContain('filename="color_atlas_0.jpg"');

    // not shown in the objects view
    await page.route(/\/api\/v1\/jobs\/[^/]+\/files\/[^/]+\/objects(\?.*)?$/, (r) => r.fulfill({ json: { job_id: "job1", file_id: "f1", image_w: 2048, image_h: 2048, engine: "mock", objects: [] } }));
    await page.getByTestId("upl-vf-objects").click();
    await expect(page.getByTestId("upl-closed-boundary")).toHaveCount(0);
    await page.getByTestId("upl-vf-objects").click();
    await expect(page.getByTestId("upl-closed-boundary")).toBeVisible();
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("auto-cropped upload: preview_url replaces the preview, badge shows, crop editor starts from the original; crop re-upload uses auto_crop=false", async ({ page }) => {
    const errors = watchErrors(page);
    const png = readFileSync(SQUARE_PNG);
    await page.route("**/preview/f1.png", (r) => r.fulfill({ status: 200, contentType: "image/png", body: png }));
    const log = await mockUpload(page, (n) =>
      n === 0
        ? { quality: quality({ auto_cropped: true, detected_quad_norm: [[0, 0], [1, 0], [1, 1], [0, 1]] }), preview_url: "/api/v1/jobs/job1/preview/f1.png" }
        : { quality: quality() },
    );
    await toUpload(page);
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    const tray = page.getByTestId("upl-tray-sheet-1");
    await expect(tray).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-autocrop-sheet-1")).toHaveText("已自动裁切");
    await expect(page.locator(".upl-vf__img")).toHaveAttribute("src", /\/preview\/f1\.png$/);
    await expect(tray.locator(".upl-tray__thumb img")).toHaveAttribute("src", /\/preview\/f1\.png$/);
    expect(log.uploads[0].autoCrop).toBe("true");

    // the editor starts from the ORIGINAL local photo, not the auto-cropped preview
    await page.getByTestId("upl-crop-open-sheet-1").click();
    await expect(page.locator(".upl-crop__img")).toHaveAttribute("src", /^blob:/);
    await page.getByTestId("upl-crop-apply").click();
    await expect(page.getByTestId("upl-crop-modal")).toHaveCount(0);
    await expect.poll(() => log.uploads.length, { timeout: 30_000 }).toBe(2);
    expect(log.uploads[1].autoCrop).toBe("false");
    expect(log.uploads[1].head).toContain("color_atlas_0_crop.jpg");
    expect(log.deleted).toEqual(["f1"]);
    await expect(tray).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-autocrop-sheet-1")).toHaveCount(0); // the straightened crop is not "auto-cropped"
    await expect(page.locator(".upl-vf__img")).toHaveAttribute("src", /^blob:/);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("uploading tray: real XHR upload → \"上传 N%\" then \"质检与自动裁切边界中…\" until the report arrives", async ({ page }) => {
    const errors = watchErrors(page);
    // Playwright-fulfilled routes never emit XHR upload events, so forward the upload to a real local HTTP server
    // that reads the whole body and then thinks for 1.8 s (≈ backend QC + auto-crop).
    let received = 0;
    const server: Server = createServer((req, res) => {
      const cors = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" };
      if (req.method === "OPTIONS") {
        res.writeHead(204, cors).end();
        return;
      }
      req.on("data", (c: Buffer) => (received += c.length));
      req.on("end", () =>
        setTimeout(() => {
          res.writeHead(200, { ...cors, "Content-Type": "application/json" });
          res.end(JSON.stringify({ file_id: "f1", job_id: "job1", role: "sheet", filename: "x", quality: quality(), preview_url: null }));
        }, 1800),
      );
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const port = (server.address() as AddressInfo).port;
    try {
      const big = Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"), Buffer.alloc(1_300_000, 9)]); // undecodable → sent as-is
      await mockUpload(page);
      await page.route(/\/api\/v1\/jobs\/[^/]+\/upload$/, (r) => r.continue({ url: `http://127.0.0.1:${port}${new URL(r.request().url()).pathname}` }));
      await toUpload(page);
      await page.getByTestId("upl-file-input").setInputFiles([{ name: "big.png", mimeType: "image/png", buffer: big }]);
      const busy = page.getByTestId("upl-upload-progress");
      await expect(busy).toBeVisible();
      await expect(page.getByTestId("upl-vf-uploading")).toBeVisible();
      await expect(busy).toContainText(/上传 \d+%|质检与自动裁切边界中/);
      await expect(busy).toContainText("质检与自动裁切边界中…", { timeout: 15_000 }); // bytes are out, backend is working
      await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed", { timeout: 15_000 });
      await expect(page.getByTestId("upl-upload-progress")).toHaveCount(0);
      expect(received).toBeGreaterThan(1_300_000);
    } finally {
      await new Promise<void>((r) => server.close(() => r()));
    }
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("fastImagePrep: a 3000×2000 photo is pre-shrunk to ≤1600 px JPEG (q.88) before upload", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockUpload(page);
    await toUpload(page);
    const b64 = await page.evaluate(async () => {
      const c = document.createElement("canvas");
      c.width = 3000;
      c.height = 2000;
      const x = c.getContext("2d")!;
      const g = x.createLinearGradient(0, 0, 3000, 2000);
      g.addColorStop(0, "#d94f33");
      g.addColorStop(1, "#2d5a4c");
      x.fillStyle = g;
      x.fillRect(0, 0, 3000, 2000);
      const blob: Blob = await new Promise((r) => c.toBlob((b) => r(b!), "image/jpeg", 0.85));
      const buf = new Uint8Array(await blob.arrayBuffer());
      let s = "";
      for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      return btoa(s);
    });
    const original = Buffer.from(b64, "base64");
    expect(jpegSize(original)).toEqual({ w: 3000, h: 2000 });
    await page.getByTestId("upl-file-input").setInputFiles([{ name: "phone.jpg", mimeType: "image/jpeg", buffer: original }]);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    const sent = jpegSize(log.uploads[0].body);
    expect(sent, "uploaded body contains a JPEG").not.toBeNull();
    expect(Math.max(sent!.w, sent!.h)).toBe(1600);
    expect(sent!.w / sent!.h).toBeCloseTo(1.5, 1); // aspect preserved
    expect(log.uploads[0].head).toContain('filename="phone.jpg"');
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("offline demo mode still works: fake QC carries a closed boundary and no auto-crop badge", async ({ page }) => {
    const errors = watchErrors(page);
    await toUpload(page);
    await page.getByTestId("upl-file-input").setInputFiles(SQUARE_PNG);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await expect(page.getByTestId("upl-closed-boundary")).toBeVisible();
    await expect(page.getByTestId("upl-closed-boundary-poly")).toHaveAttribute("points", "0.03,0.03 0.97,0.03 0.97,0.97 0.03,0.97");
    await expect(page.getByTestId("upl-autocrop-sheet-1")).toHaveCount(0);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  /** A phone-style photo: olive desk, cream paper (15–85 % × 10–90 %) with a few coloured stickers. */
  const paperPhoto = (page: Page, opts: { blank?: boolean } = {}) =>
    page.evaluate(async (o) => {
      const c = document.createElement("canvas");
      c.width = 1200;
      c.height = 900;
      const x = c.getContext("2d")!;
      x.fillStyle = o.blank ? "#7a7a6a" : "#3b3d2a";
      x.fillRect(0, 0, 1200, 900);
      if (!o.blank) {
        x.fillStyle = "#faf6ee";
        x.fillRect(180, 90, 840, 720);
        ["#d94f33", "#2d5a4c", "#e8a87c", "#7fb3d5"].forEach((col, i) => {
          x.fillStyle = col;
          x.fillRect(260 + i * 190, 200 + (i % 2) * 260, 130, 150);
        });
      }
      const blob: Blob = await new Promise((r) => c.toBlob((b) => r(b!), "image/jpeg", 0.9));
      const buf = new Uint8Array(await blob.arrayBuffer());
      let str = "";
      for (let i = 0; i < buf.length; i += 0x8000) str += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      return btoa(str);
    }, opts);

  test("instant local pre-QC: numbers + closed boundary show BEFORE the backend answers, then the backend takes over", async ({ page }) => {
    const errors = watchErrors(page);
    const serverQuad = [
      [0.2, 0.2],
      [0.8, 0.2],
      [0.8, 0.8],
      [0.2, 0.8],
    ];
    const log = await mockUpload(page, () => ({ quality: quality({ width: 1200, height: 900, detected_quad_norm: serverQuad }), delayMs: 2500 }));
    await toUpload(page);
    const photo = Buffer.from(await paperPhoto(page), "base64");
    await page.getByTestId("upl-file-input").setInputFiles([{ name: "desk.jpg", mimeType: "image/jpeg", buffer: photo }]);
    const tray = page.getByTestId("upl-tray-sheet-1");
    await expect(tray).toHaveAttribute("data-status", "uploading"); // still syncing …
    await expect(page.getByTestId("upl-local-qc")).toBeVisible(); // … but local numbers are already there
    await expect(page.getByTestId("upl-upload-progress")).toContainText("本地瞬检通过");
    await expect(page.getByTestId("upl-local-qc")).toContainText("1200×900");
    await expect(page.getByTestId("upl-vf-uploading")).toContainText("本地瞬检通过");
    // local entity boundary ≈ the cream paper rectangle (0.15,0.10)–(0.85,0.90)
    const poly = page.getByTestId("upl-closed-boundary-poly");
    await expect(poly).toBeVisible();
    const pts = (await poly.getAttribute("points"))!.split(" ").map((p) => p.split(",").map(Number));
    expect(pts).toHaveLength(4);
    expect(Math.abs(pts[0][0] - 0.15)).toBeLessThan(0.04);
    expect(Math.abs(pts[0][1] - 0.1)).toBeLessThan(0.04);
    expect(Math.abs(pts[2][0] - 0.85)).toBeLessThan(0.04);
    expect(Math.abs(pts[2][1] - 0.9)).toBeLessThan(0.04);
    // the slot is NOT passed yet → Start stays blocked until the backend returns
    await expect(page.getByTestId("upl-next-1")).toBeDisabled();
    // authoritative backend QC lands → polygon switches to the backend quad, local block disappears
    await expect(tray).toHaveAttribute("data-status", "passed", { timeout: 15_000 });
    await expect(poly).toHaveAttribute("points", "0.2,0.2 0.8,0.2 0.8,0.8 0.2,0.8");
    await expect(page.getByTestId("upl-local-qc")).toHaveCount(0);
    await expect(page.getByTestId("upl-next-1")).toBeEnabled();
    expect(log.uploads).toHaveLength(1);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("several sheets dropped together upload in PARALLEL over one job", async ({ page }) => {
    const errors = watchErrors(page);
    const log = await mockUpload(page, () => ({ quality: quality(), delayMs: 900 }));
    await toUpload(page);
    const photo = Buffer.from(await paperPhoto(page), "base64");
    const chooser = page.waitForEvent("filechooser");
    await page.getByRole("button", { name: "选择照片" }).first().click(); // multi-select picker for sheets
    await (await chooser).setFiles(["a.jpg", "b.jpg", "c.jpg"].map((name) => ({ name, mimeType: "image/jpeg", buffer: photo })));
    for (const n of [1, 2, 3]) await expect(page.getByTestId(`upl-tray-sheet-${n}`)).toHaveAttribute("data-status", "uploading");
    for (const n of [1, 2, 3]) await expect(page.getByTestId(`upl-tray-sheet-${n}`)).toHaveAttribute("data-status", "passed", { timeout: 20_000 });
    expect(log.jobs).toBe(1); // createJob() once
    expect(log.uploads).toHaveLength(3);
    expect(log.maxInflight, "uploads overlapped").toBeGreaterThanOrEqual(2);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("裁剪对齐 pre-seeds the 4 handles from the detected quad (and falls back to the full frame)", async ({ page }) => {
    const errors = watchErrors(page);
    const quad = [
      [0.1, 0.12],
      [0.9, 0.1],
      [0.88, 0.9],
      [0.08, 0.86],
    ];
    await mockUpload(page, (n) => ({ quality: quality({ width: 1200, height: 900, detected_quad_norm: n === 0 ? quad : [[0, 0], [1, 0], [1, 1], [0, 1]] }) }));
    await toUpload(page);
    const paper = Buffer.from(await paperPhoto(page), "base64");
    await page.getByTestId("upl-file-input").setInputFiles([{ name: "desk.jpg", mimeType: "image/jpeg", buffer: paper }]);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await page.getByTestId("upl-crop-open-sheet-1").click();
    const modal = page.getByTestId("upl-crop-modal");
    await expect(modal).toHaveAttribute("data-seeded", "true");
    await expect(modal.getByRole("button", { name: "左上角点" })).toHaveAttribute("style", /left: 10%; top: 12%/);
    await expect(modal.getByRole("button", { name: "右下角点" })).toHaveAttribute("style", /left: 88%; top: 90%/);
    await modal.getByRole("button", { name: "取消" }).click();

    // a flat grey frame (nothing to detect locally) + a full-frame backend quad → nothing to seed → full frame
    const blank = Buffer.from(await paperPhoto(page, { blank: true }), "base64");
    await page.getByTestId("upl-delete-sheet-1").click();
    await page.getByTestId("upl-file-input").setInputFiles([{ name: "flat.jpg", mimeType: "image/jpeg", buffer: blank }]);
    await expect(page.getByTestId("upl-tray-sheet-1")).toHaveAttribute("data-status", "passed");
    await page.getByTestId("upl-crop-open-sheet-1").click();
    await expect(page.getByTestId("upl-crop-modal")).toHaveAttribute("data-seeded", "false");
    await expect(page.getByTestId("upl-crop-modal").getByRole("button", { name: "左上角点" })).toHaveAttribute("style", /left: 0%; top: 0%/);
    expect(errors, errors.join("\n")).toEqual([]);
  });
});
