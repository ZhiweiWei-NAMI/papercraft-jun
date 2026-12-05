/** stickerShader — per-layer batched ShaderMaterial reading sRGB color + R8 SDF atlas with constant-px `fwidth(sdf)` outlines. */
import * as THREE from "three";

export const RING_PX = 2.5, RING_SEP_PX = 1, DIECUT_PX = 1.75, SDF_CONTOUR = 128 / 255;
export const DIM_OPACITY = 0.5, DIM_SATURATION = 0.3, DIM_PAPER_MIX = 0.55;
export const FOCUS_RING_STICKER_HEX = "#D94F33", FOCUS_RING_LAYER_HEX = "#2457D6";
export const PAPER_HEX = "#FAF6EE", GROUND_HEX = "#E8DECA", SHADOW_HEX = "#4A3426";

const vertexShader = /* glsl */ `
  attribute vec2 aCorner; attribute vec3 aSize; attribute vec4 aMisc; attribute vec4 aDyn; attribute vec2 aFlag;
  uniform float uTime, uShadowAmt; uniform vec2 uShadowOffset;
  varying vec2 vUv; varying float vRing, vHover, vGlow, vShadow;
  const float TAU = 6.28318530718;
  vec2 rot(vec2 p, float a) { float c = cos(a), s = sin(a); return vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
  void main() {
    vUv = uv; vRing = aFlag.x; vHover = aFlag.y; vShadow = aMisc.y; vGlow = 0.0;
    float w = aSize.x, h = aSize.y, idle = aMisc.x, t = uTime + aMisc.z;
    vec2 pivot = vec2(0.0, -0.35 * h);
    vec2 p = pivot + (aCorner * vec2(w, h) - pivot) * aDyn.xy * aDyn.w;
    p.y += aDyn.z * h;
    if (idle > 0.5 && idle < 1.5) { vec2 b = vec2(0.0, -0.5 * h); p = b + rot(p - b, sin(t * TAU / 3.6) * 0.02443); }
    else if (idle > 1.5 && idle < 2.5) { p.y += 0.022 * h * (0.5 - 0.5 * cos(t * TAU / 2.8)); }
    else if (idle > 2.5 && idle < 3.5) { float k = 0.5 - 0.5 * cos(t * TAU / 2.4); p.y = p.y * (1.0 + 0.025 * k) + 0.008 * h * k; }
    else if (idle > 3.5) { vGlow = 0.5 - 0.5 * cos(t * TAU / 3.2); }
    vec3 world = vec3(position.xy + rot(p, aSize.z), position.z);
    if (vShadow > 0.5) world.xy += uShadowOffset * uShadowAmt;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  precision highp float;
  uniform sampler2D uColorMap, uSdfMap;
  uniform float uOpacity, uSaturation, uDiecut, uDpr, uTime, uShadowAmt, uRingPx, uSepPx, uDiecutPx, uDimPaper, uDepthMix;
  uniform vec3 uFocusColor, uLayerColor, uDiecutColor, uPaperColor, uGroundColor, uShadowColor;
  varying vec2 vUv; varying float vRing, vHover, vGlow, vShadow;
  const float TAU = 6.28318530718, CONTOUR = ${SDF_CONTOUR.toFixed(6)};
  float hash21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float band(float d, float d0, float d1) { return clamp(d - d0 + 0.5, 0.0, 1.0) * clamp(d1 - d + 0.5, 0.0, 1.0); }
  void main() {
    float sdf = texture2D(uSdfMap, vUv).r;
    float dOut = (CONTOUR - sdf) / max(fwidth(sdf), 1.0e-4);
    if (vShadow > 0.5) {
      float a = smoothstep(0.14, 0.58, sdf) * 0.24 * uShadowAmt * uOpacity;
      if (a < 0.003) discard;
      gl_FragColor = vec4(uShadowColor, 1.0);
      #include <colorspace_fragment>
      gl_FragColor = vec4(gl_FragColor.rgb * a, a);
      return;
    }
    vec4 tex = texture2D(uColorMap, vUv);
    float a = tex.a;
    vec3 col = a > 0.002 ? min(tex.rgb / a, vec3(1.0)) : vec3(0.0);
    col *= (1.0 + (hash21(floor(vUv * 1536.0)) - 0.5) * 0.036) * (1.0 + 0.045 * vHover + 0.09 * vGlow);
    col = mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, uSaturation);
    col = mix(mix(col, uPaperColor, uDimPaper), uGroundColor, uDepthMix);
    vec4 P = vec4(col * a, a);
    float haloW = uDiecutPx * uDpr, halo = uDiecut * band(dOut, -1.0, haloW);
    P += vec4(uDiecutColor * halo, halo) * (1.0 - P.a);
    if (vRing > 0.5) {
      float sepW = uSepPx * uDpr, start = uDiecut > 0.5 ? haloW : sepW;
      float sep = uDiecut > 0.5 ? 0.0 : band(dOut, -0.5, sepW);
      P += vec4(uPaperColor * sep, sep) * (1.0 - P.a);
      float ra = band(dOut, start - 0.5, start + uRingPx * uDpr) * (0.82 + 0.18 * sin(uTime * TAU / 2.2));
      P = vec4((vRing > 1.5 ? uFocusColor : uLayerColor) * ra, ra) + P * (1.0 - ra);
    }
    P *= uOpacity;
    if (P.a < 0.003) discard;
    gl_FragColor = vec4(P.rgb / P.a, 1.0);
    #include <colorspace_fragment>
    gl_FragColor = vec4(gl_FragColor.rgb * P.a, P.a);
  }
`;

export interface StickerMaterialOptions { colorMap: THREE.Texture; sdfMap: THREE.Texture; layerColorHex: string; dpr: number; }
type FloatUniforms = "uOpacity" | "uSaturation" | "uDiecut" | "uDpr" | "uTime" | "uShadowAmt" | "uRingPx" | "uSepPx" | "uDiecutPx" | "uDimPaper" | "uDepthMix";
type ColorUniforms = "uFocusColor" | "uLayerColor" | "uDiecutColor" | "uPaperColor" | "uGroundColor" | "uShadowColor";
export type StickerMaterial = THREE.ShaderMaterial & {
  uniforms: Record<FloatUniforms, THREE.IUniform<number>> & Record<ColorUniforms, THREE.IUniform<THREE.Color>> & {
    uColorMap: THREE.IUniform<THREE.Texture>; uSdfMap: THREE.IUniform<THREE.Texture>; uShadowOffset: THREE.IUniform<THREE.Vector2>;
  };
};

let linearPremultSrgbLut: Uint8Array | null = null;
function getLinearPremultSrgbLut(): Uint8Array {
  if (linearPremultSrgbLut) return linearPremultSrgbLut;
  const lut = new Uint8Array(256 * 256), lin = new Float32Array(256);
  for (let c = 0; c < 256; c++) { const x = c / 255; lin[c] = x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); }
  for (let a = 1; a < 256; a++) {
    const af = a / 255, row = a << 8;
    for (let c = 0; c < 256; c++) {
      const p = lin[c] * af;
      const s = p <= 0.0031308 ? 12.92 * p : 1.055 * Math.pow(p, 1 / 2.4) - 0.055;
      lut[row | c] = Math.min(255, Math.max(0, Math.round(s * 255)));
    }
  }
  return (linearPremultSrgbLut = lut);
}

function premultiplyImageLinearInSrgb(image: unknown): ImageData | null {
  if (!image || typeof document === "undefined") return null;
  let imgData: ImageData;
  if (typeof ImageData !== "undefined" && image instanceof ImageData) {
    imgData = new ImageData(new Uint8ClampedArray(image.data), image.width, image.height);
  } else {
    const isHtml = typeof HTMLImageElement !== "undefined" && image instanceof HTMLImageElement;
    const w = isHtml ? image.naturalWidth || image.width : (image as { width?: number }).width ?? 0;
    const h = isHtml ? image.naturalHeight || image.height : (image as { height?: number }).height ?? 0;
    if (w <= 0 || h <= 0) return null;
    const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    try { ctx.drawImage(image as CanvasImageSource, 0, 0, w, h); imgData = ctx.getImageData(0, 0, w, h); }
    catch { return null; }
    finally { canvas.width = canvas.height = 0; }
  }
  const lut = getLinearPremultSrgbLut(), d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    const a = d[i + 3];
    if (a === 255) continue;
    if (a === 0) { d[i] = d[i + 1] = d[i + 2] = 0; continue; }
    const row = a << 8;
    d[i] = lut[row | d[i]]; d[i + 1] = lut[row | d[i + 1]]; d[i + 2] = lut[row | d[i + 2]];
  }
  return imgData;
}

export function configureColorTexture(tex: THREE.Texture, anisotropy: number): void {
  tex.colorSpace = THREE.SRGBColorSpace;
  if (tex.userData.__linearPremultiplied || ("isCompressedTexture" in tex && (tex as { isCompressedTexture?: boolean }).isCompressedTexture)) {
    tex.premultiplyAlpha = false;
  } else {
    const converted = premultiplyImageLinearInSrgb(tex.image);
    if (converted) { tex.image = converted; tex.userData.__linearPremultiplied = true; tex.premultiplyAlpha = false; }
    else tex.premultiplyAlpha = true;
  }
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = anisotropy;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
}

export function configureSdfTexture(tex: THREE.Texture): void {
  tex.colorSpace = THREE.NoColorSpace;
  tex.generateMipmaps = false;
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
}

export function createStickerMaterial(o: StickerMaterialOptions): StickerMaterial {
  return new THREE.ShaderMaterial({
    vertexShader, fragmentShader,
    uniforms: {
      uColorMap: { value: o.colorMap }, uSdfMap: { value: o.sdfMap }, uOpacity: { value: 1 }, uSaturation: { value: 1 },
      uDiecut: { value: 0 }, uDpr: { value: o.dpr }, uTime: { value: 0 }, uShadowAmt: { value: 0 },
      uShadowOffset: { value: new THREE.Vector2(6, -10) },
      uFocusColor: { value: new THREE.Color(FOCUS_RING_STICKER_HEX) },
      uLayerColor: { value: new THREE.Color(o.layerColorHex || FOCUS_RING_LAYER_HEX) },
      uDiecutColor: { value: new THREE.Color(PAPER_HEX) }, uPaperColor: { value: new THREE.Color(PAPER_HEX) },
      uGroundColor: { value: new THREE.Color(GROUND_HEX) }, uShadowColor: { value: new THREE.Color(SHADOW_HEX) },
      uRingPx: { value: RING_PX }, uSepPx: { value: RING_SEP_PX }, uDiecutPx: { value: DIECUT_PX }, uDimPaper: { value: 0 }, uDepthMix: { value: 0 },
    },
    transparent: true, premultipliedAlpha: true, depthTest: false, toneMapped: false, depthWrite: false, side: THREE.DoubleSide,
  }) as StickerMaterial;
}
