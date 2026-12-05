/**
 * Renders neural-pipeline bundles (data/bundles/<id>/…, produced by scripts/run_real_diorama_gpu.py) in the WebGL
 * studio through `?bundle=` and screenshots the 4 states as JPEG (<1 MB each). Bundle files are served from disk by a
 * Playwright route, so no backend is needed. Bundles that are not on disk are skipped.
 */
import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const SHOT_DIR = process.env.E2E_SHOT_DIR ?? "test-results/shots";
mkdirSync(SHOT_DIR, { recursive: true });
const here = dirname(fileURLToPath(import.meta.url));
const BUNDLE_ROOT = resolve(here, "../../data/bundles");
const IDS = (process.env.E2E_BUNDLES ?? "real-infeelme-manor,sim-kyoto-bookshop,sim-paris-patisserie,sim-attic-atelier").split(",");
const MIME: Record<string, string> = { ".json": "application/json", ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg" };

const stage = (page: Page) => page.locator('.viewport[data-variant="editor"]');
async function settled(page: Page) {
  const s = stage(page);
  await expect(s).toHaveAttribute("data-ready", "1");
  await page.evaluate(() => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => r())))));
  await page.waitForTimeout(200);
  await expect(s).toHaveAttribute("data-settled", "1", { timeout: 90_000 });
  await page.waitForTimeout(200);
}
const num = (page: Page, attr: string) => async () => Number(await stage(page).getAttribute(attr));

for (const id of IDS) {
  const dir = join(BUNDLE_ROOT, id);
  test.describe(`bundle ${id}`, () => {
    test.skip(!existsSync(join(dir, "manifest.json")), `data/bundles/${id}/manifest.json not built yet`);

    test("4 states render (2D / 3D / layer focus / sticker focus)", async ({ page }) => {
      test.setTimeout(300_000);
      const errors: string[] = [];
      page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
      page.on("pageerror", (e) => errors.push(e.message));
      await page.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({ status: 200, contentType: "text/css", body: "" }));
      await page.route("**/api/**", (r) => r.fulfill({ status: 200, contentType: "text/html", body: "<html></html>" }));
      await page.route((u) => u.pathname.startsWith(`/bundles/${id}/`), (r) => {
        const file = join(dir, new URL(r.request().url()).pathname.slice(`/bundles/${id}/`.length));
        if (!existsSync(file)) return r.fulfill({ status: 404, body: "" });
        return r.fulfill({ status: 200, contentType: MIME[extname(file)] ?? "application/octet-stream", body: readFileSync(file) });
      });
      const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
      const shot = async (name: string) => {
        const path = join(SHOT_DIR, `${id}_${name}.jpg`);
        await page.screenshot({ path, type: "jpeg", quality: 84 });
        expect(statSync(path).size, `${name} < 250 KB`).toBeLessThan(250_000);
      };

      await page.goto(`/?bundle=/bundles/${id}/manifest.json`);
      const s = stage(page);
      await settled(page);
      await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
      expect(await num(page, "data-draw-calls")()).toBeLessThanOrEqual(20);
      await shot("1_2D_FLAT");

      await page.keyboard.press("3");
      await expect(s).toHaveAttribute("data-family", "3D");
      await expect.poll(num(page, "data-fov"), { timeout: 60_000 }).toBeCloseTo(35, 0);
      await settled(page);
      await shot("2_3D_EXPLODED");

      // layer picks keep the camera family now → return to the flat family first (2D_LAYER_FOCUS shot)
      await page.keyboard.press("2");
      await expect(s).toHaveAttribute("data-family", "2D");
      await expect.poll(num(page, "data-fov"), { timeout: 60_000 }).toBeCloseTo(6, 0);
      await settled(page);
      const layers = page.getByRole("option");
      const nLayers = await layers.count();
      await layers.nth(Math.min(2, nLayers - 1)).click();
      await expect(s).toHaveAttribute("data-mode", "2D_LAYER_FOCUS");
      await expect(s).toHaveAttribute("data-family", "2D");
      await expect.poll(num(page, "data-fov"), { timeout: 60_000 }).toBeCloseTo(6, 0);
      await settled(page);
      await shot("3_2D_LAYER_FOCUS");

      await page.keyboard.press("Escape");
      await expect(s).toHaveAttribute("data-mode", "2D_FLAT");
      await settled(page);
      // click the biggest few non-base stickers until one has opaque pixels under its centre
      const cands = [...manifest.stickers]
        .filter((st: { layer_id: number }) => st.layer_id > 0)
        .sort((a: { atlas_rect: { pixel_w: number }; transform: { scale: number } }, b: { atlas_rect: { pixel_w: number }; transform: { scale: number } }) => b.atlas_rect.pixel_w * b.transform.scale - a.atlas_rect.pixel_w * a.transform.scale)
        .slice(0, 14);
      let focused = false;
      for (const st of cands) {
        const pt = await page.evaluate((i) => (window as unknown as { __papercraft: { projectSticker: (n: number) => { x: number; y: number } | null } }).__papercraft.projectSticker(i), st.id);
        if (!pt) continue;
        await page.mouse.click(pt.x, pt.y);
        await page.waitForTimeout(400);
        if ((await s.getAttribute("data-mode")) === "STICKER_FOCUS") {
          focused = true;
          break;
        }
      }
      expect(focused, "some sticker is pickable via alphaPicker").toBe(true);
      await expect.poll(num(page, "data-distance"), { timeout: 60_000 }).toBeLessThan(10_000_000);
      await settled(page);
      await shot("4_STICKER_FOCUS");

      expect(errors, errors.join("\n")).toEqual([]);
    });
  });
}
