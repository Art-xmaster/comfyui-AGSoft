// ==============================================================================
// AGSoft_Inpaint.js
// ==============================================================================
// JS extension for 🖼️✂️AGSoft Inpaint Crop, 🖼️↔️AGSoft Outpaint,
// 🖼️🧵AGSoft Inpaint Stitch.
// JS-расширение для 🖼️✂️AGSoft Inpaint Crop, 🖼️↔️AGSoft Outpaint,
// 🖼️🧵AGSoft Inpaint Stitch.
//
// ⚡ The server publishes the UNORIENTED frame plus angle/flip, so orientation is
//   applied exactly once here: resetting the angle to 0 straightens the preview
//   at once instead of keeping a stale rotated picture.
//   Сервер отдаёт НЕориентированный кадр плюс угол/отражение, поэтому ориентация
//   применяется ровно один раз: сброс угла в 0 сразу выпрямляет превью.
// ⚡ Rotation handle above the picture: 1 degree, Shift = 15, right angles are
//   magnetic (Alt off). Strokes remember their orientation and are re-projected,
//   so a painted mask turns WITH the picture instead of stretching.
//   Ручка поворота над картинкой: 1 градус, Shift = 15, прямые углы намагничены
//   (Alt выключает). Штрихи помнят ориентацию и перепроецируются, поэтому маска
//   поворачивается ВМЕСТЕ с картинкой, а не растягивается.
// ⚡ Grabbing a canvas handle first freezes the visible geometry into the margins
//   and only then releases the ratio / typed size: the frame no longer jumps.
//   Захват ручки холста сначала фиксирует видимую геометрию в отступах и только
//   потом снимает пропорцию / заданный размер: рамка больше не прыгает.
// ⚡ The mask preview is normalised into ALPHA and re-projected to the current
//   orientation, so the highlight marks the mask and not the whole rectangle.
//   Превью маски нормализуется в ALPHA и перепроецируется в текущую ориентацию,
//   поэтому подсветка отмечает маску, а не весь прямоугольник.
// ⚡ Help "?" in both renderers, native upload row, thumbnail picker, node-wide
//   drop, a panel that never overflows the node, one multiple_of grid.
//   Справка «?» в обоих рендерерах, нативный ряд загрузки, окно эскизов, дроп на
//   всю ноду, панель без выезда за ноду, единая сетка multiple_of.
//
// Author: AGSoft
// Date: 25.12.2026
// ==============================================================================
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Inpaint] JS extension loaded v12.25r7 (zoom to cursor + Space/button view pan)");

const CROP_CLASS = "AGSoft_Inpaint_Crop";
const OUTPAINT_CLASS = "AGSoft_Outpaint";
const STITCH_CLASS = "AGSoft_Inpaint_Stitch";
const PAD = 7;
const BAR_H = 26;
const CHIP_H = 20;
const PAL_H = 18;
const GAP = 5;
const STATUS_H = 18;
const SIZE_H = 16;
const MIN_STAGE_H = 96;
const MIN_PANEL_H = PAD * 2 + BAR_H + GAP + MIN_STAGE_H + GAP + STATUS_H + SIZE_H;
const VUE_MIN_H = PAD * 2 + BAR_H + GAP + 44 + GAP + STATUS_H + SIZE_H;
const BOTTOM_GAP = 18;
const MIN_NODE_W = 340;
const INITIAL_EXTRA = 300;
const MAX_EXTRA = 1600;
const MAX_CANVAS_SIDE = 4096;
const MAX_CANVAS_TARGET = 16384;
const MAX_MODEL_SIDE = 8192;
const PREVIEW_WORK = 1400;
const PAINT_RES = 1600;
const BRUSH_PASSES = 12;
const HANDLE_T = 13;
const MIN_RECT = 12;
const MAX_MARGIN = 4096;
const Y_OFF = -9999;
const TAU = Math.PI * 2;
const ROT_OFF = 26;
const ROT_MAGNET = 2;
const ROT_SHIFT = 15;
const ROT_POS = 0.25;
const ROT_GAP = 30;
const ROT_BAND = 34;
const ROT_HIT = 10;
const VIEW_KEEP = 48;
const PAN_STEP = 40;
const RESTORE_TICKS = [0, 60, 180, 420];
const RESTORE_LOCK_MS = 1200;
const PATH_DEBOUNCE_MS = 450;
const DROP_GUARD_MS = 600;
const PICKER_GUARD_MS = 400;
const CLICK_GUARD_MS = 220;
const SEARCH_DEBOUNCE_MS = 120;
const HEADER_RETRY_MS = 1500;
const THUMB_GAP = 8;
const THUMB_OVERSCAN = 2;
const COMBO_ZONE = 30;
const IMAGE_EXT_RE = /\.(png|jpe?g|jfif|webp|gif|bmp|tiff?|ico|avif)$/i;
const MARGIN_WIDGETS = ["extend_left", "extend_right", "extend_top", "extend_bottom"];
const CANVAS_WIDGETS = ["canvas_width", "canvas_height"];
const STEP_SKIP = ["angle_degrees"];
const UPLOAD_LABEL = "choose file to upload";
const TITLE_SEL = [
    "[data-testid='node-title']", ".lg-node-title", ".node-title",
    ".lg-node-name", ".node-name", "[class*='node-title']",
];
const RATIOS = {
    "1:1": [1, 1], "3:2": [3, 2], "2:3": [2, 3], "4:3": [4, 3], "3:4": [3, 4],
    "16:9": [16, 9], "9:16": [9, 16], "21:9": [21, 9], "9:21": [9, 21],
};
const RATIO_CHIPS = ["off", "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "9:21"];
const SNAP_CHIPS = [
    ["center", "по центру", "Place the picture in the middle of the canvas.\n---\n"
        + "Поставить картинку в середину холста."],
    ["left", "к левому краю", "Remove the left margin.\n---\nУбрать левое поле."],
    ["right", "к правому краю", "Remove the right margin.\n---\nУбрать правое поле."],
    ["top", "к верхнему краю", "Remove the top margin.\n---\nУбрать верхнее поле."],
    ["bottom", "к нижнему краю", "Remove the bottom margin.\n---\nУбрать нижнее поле."],
    ["fit W", "по ширине", "Collapse both side margins.\n---\nУбрать поля слева и справа."],
    ["fit H", "по высоте", "Collapse the top and bottom margins.\n---\nУбрать поля сверху и снизу."],
];
const ANCHOR_CHIPS = [
    ["center", "⊙", "Anchor: middle.\n---\nЯкорь: середина."],
    ["left", "←", "Anchor: left edge.\n---\nЯкорь: левый край."],
    ["right", "→", "Anchor: right edge.\n---\nЯкорь: правый край."],
    ["top", "↑", "Anchor: top edge.\n---\nЯкорь: верхний край."],
    ["bottom", "↓", "Anchor: bottom edge.\n---\nЯкорь: нижний край."],
    ["top-left", "↖", "Anchor: top-left corner.\n---\nЯкорь: левый верхний угол."],
    ["top-right", "↗", "Anchor: top-right corner.\n---\nЯкорь: правый верхний угол."],
    ["bottom-left", "↙", "Anchor: bottom-left corner.\n---\nЯкорь: левый нижний угол."],
    ["bottom-right", "↘", "Anchor: bottom-right corner.\n---\nЯкорь: правый нижний угол."],
];
const PALETTE = [
    "#000000", "#141414", "#2b2b2b", "#404040", "#606060", "#808080",
    "#a0a0a0", "#c0c0c0", "#e0e0e0", "#ffffff", "#f5e6c8", "#8b5a2b",
    "#800000", "#ff0000", "#ff7f00", "#ffd700", "#ffff00", "#808000",
    "#00ff00", "#008000", "#00ffff", "#008080", "#0000ff", "#000080",
    "#8a2be2", "#ff00ff",
];
const CURSORS = {
    nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
    n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
    move: "move", rotate: "grab",
};

const livePanels = new Set();
const controllers = new Set();
const drag = {
    st: null, kind: "", sx: 0, sy: 0, rect: null, pan: null, box: null, target: "", rot: null,
    spx: 0, spy: 0, hold: null,
};
let globalBound = false;
let stylesDone = false;
let tickTimer = 0;
let tickPhase = 0;
let helpEl = null;
let helpData = null;
let helpLang = "both";
let fileInput = null;
let strokeLayer = null;
let thumbDialog = null;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Inpaint] " + label + " skipped:", e);
        return null;
    }
}

const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);
const iround = (v) => Math.floor(Number(v) + 0.5);
const alignUp = (v, m) => (m > 1 ? Math.max(m, Math.ceil(v / m) * m) : Math.max(1, Math.round(v)));
const alignDown = (v, m) => (m > 1 ? Math.max(1, Math.floor(v / m) * m) : Math.max(1, Math.round(v)));
const alignNear = (v, m) => (m > 1 ? Math.max(m, iround(v / m) * m) : Math.max(1, Math.round(v)));
const snapTo = (v, m) => (m > 1 ? Math.round(v / m) * m : Math.round(v));
const angNorm = (a) => ((num(a, 0) % 360) + 360) % 360;

function angGap(a, b) {
    const d = Math.abs(angNorm(a) - angNorm(b)) % 360;
    return d > 180 ? 360 - d : d;
}

// Right angles must stay exact: cos(90) is 6e-17 in JS, not 0.
// Прямые углы обязаны быть точными: cos(90) в JS это 6e-17, а не 0.
function trigSnap(t) {
    if (Math.abs(t) < 1e-9) return 0;
    if (Math.abs(Math.abs(t) - 1) < 1e-9) return t < 0 ? -1 : 1;
    return t;
}

function flipSign(f) {
    return [f === "horizontal" ? -1 : 1, f === "vertical" ? -1 : 1];
}

function samePoint(a, b) {
    if (!a && !b) return true;
    if (!a || !b) return false;
    return Math.abs(a.x - b.x) < 0.4 && Math.abs(a.y - b.y) < 0.4;
}

function normHex(text) {
    let s = String(text || "").trim().replace(/^#/, "").toLowerCase();
    if (s.length === 3) s = s.split("").map((c) => c + c).join("");
    return /^[0-9a-f]{6}$/.test(s) ? "#" + s : null;
}

// Emoji and separators differ between the LiteGraph title and the Vue header,
// so titles are compared as letters and digits only.
// Эмодзи и разделители в заголовке LiteGraph и Vue различаются, поэтому
// названия сравниваются только по буквам и цифрам.
function titleKey(text) {
    return String(text || "").replace(/[^\p{L}\p{N}]+/gu, "").toLowerCase();
}

// Screen px -> element content px, so graph zoom never offsets the handles.
// Экранные px -> контентные px, поэтому масштаб графа не смещает ручки.
function localXY(el, clientX, clientY) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    const kx = (el.clientWidth || r.width) / r.width;
    const ky = (el.clientHeight || r.height) / r.height;
    return { x: (clientX - r.left) * kx, y: (clientY - r.top) * ky };
}

// Forward / inverse of the canvas orientation transform (rotate then flip).
// Прямое / обратное преобразование ориентации канваса (поворот, затем отражение).
function orientPoint(x, y, rw, rh, ow, oh, a, f) {
    const r = angNorm(a) * Math.PI / 180;
    const c = trigSnap(Math.cos(r)), s = trigSnap(Math.sin(r));
    const [fx, fy] = flipSign(f);
    const u = x - rw / 2, v = y - rh / 2;
    return { x: ow / 2 + fx * (u * c + v * s), y: oh / 2 + fy * (-u * s + v * c) };
}

function unorientPoint(x, y, ow, oh, rw, rh, a, f) {
    const r = angNorm(a) * Math.PI / 180;
    const c = trigSnap(Math.cos(r)), s = trigSnap(Math.sin(r));
    const [fx, fy] = flipSign(f);
    const U = fx * (x - ow / 2), V = fy * (y - oh / 2);
    return { x: rw / 2 + (U * c - V * s), y: rh / 2 + (U * s + V * c) };
}

// Mirrors of the Python planners: one formula, two editors, no drift.
// Зеркала планировщиков Python: одна формула, два редактора, без расхождений.
function splitAnchor(total, anchor, axis) {
    const t = Math.max(0, Math.round(num(total, 0)));
    const a = String(anchor || "center");
    if (axis === "x") {
        if (a.includes("left")) return [0, t];
        if (a.includes("right")) return [t, 0];
    } else {
        if (a.includes("top")) return [0, t];
        if (a.includes("bottom")) return [t, 0];
    }
    const half = Math.floor(t / 2);
    return [half, t - half];
}

function ratioPad(cw, ch, fitRatio) {
    let ax = 0, ay = 0;
    const ratio = RATIOS[fitRatio];
    if (ratio && cw > 0 && ch > 0) {
        const target = ratio[0] / ratio[1];
        const current = cw / ch;
        if (current < target) {
            const add = Math.max(0, iround(ch * target) - cw);
            ax = Math.floor(add / 2);
            cw += add;
        } else if (current > target) {
            const add = Math.max(0, iround(cw / target) - ch);
            ay = Math.floor(add / 2);
            ch += add;
        }
    }
    return { cw, ch, ax, ay };
}

function modelSize(aw, ah, mult, v, square) {
    let mw = aw, mh = ah;
    const um = String(v.upscale_mode || "disabled");
    const tw = num(v.target_width, 1024), th = num(v.target_height, 1024);
    if (um === "to_size") { mw = tw; mh = th; }
    else if (um === "scale_by") {
        mw = iround(aw * num(v.scale_factor, 1.5));
        mh = iround(ah * num(v.scale_factor, 1.5));
    } else if (um === "fit_to_width") {
        mw = tw; mh = iround(ah * tw / Math.max(1, aw));
    } else if (um === "fit_to_height") {
        mw = iround(aw * th / Math.max(1, ah)); mh = th;
    } else if (um === "megapixels") {
        const s = Math.sqrt(Math.max(0.01, num(v.megapixels, 1)) * 1e6 / Math.max(1, aw * ah));
        mw = iround(aw * s); mh = iround(ah * s);
    }
    mw = alignNear(mw, mult); mh = alignNear(mh, mult);
    if (square) { mw = Math.max(mw, mh); mh = mw; }
    return [Math.max(1, Math.min(mw, MAX_MODEL_SIDE)), Math.max(1, Math.min(mh, MAX_MODEL_SIDE))];
}

function resolveAngle(v) {
    const preset = String(v.rotation_preset || "none");
    if (preset !== "none") return num(preset, 0);
    return num(v.angle_degrees, 0);
}

function rotationFactors(angle) {
    const rad = angNorm(angle) * Math.PI / 180;
    return { cos: trigSnap(Math.abs(Math.cos(rad))), sin: trigSnap(Math.abs(Math.sin(rad))) };
}

function rotateDims(w, h, angle) {
    const a = angNorm(angle);
    if (!a) return { w: Math.max(1, w), h: Math.max(1, h) };
    if (a === 90 || a === 270) return { w: Math.max(1, h), h: Math.max(1, w) };
    if (a === 180) return { w: Math.max(1, w), h: Math.max(1, h) };
    const f = rotationFactors(a);
    return {
        w: Math.max(1, Math.ceil(w * f.cos + h * f.sin - 1e-9)),
        h: Math.max(1, Math.ceil(w * f.sin + h * f.cos - 1e-9)),
    };
}

function injectStyles() {
    if (stylesDone) return;
    stylesDone = true;
    const st = document.createElement("style");
    st.textContent = `
.agi-panel{box-sizing:border-box;width:100%;min-height:0;padding:${PAD}px;display:flex;
 flex-direction:column;gap:${GAP}px;overflow:hidden;background:#1b1b1b;border-radius:6px;
 font:12px/1.3 system-ui,sans-serif;color:#ccc;user-select:none;-webkit-user-select:none;}
.agi-panel *{box-sizing:border-box;}
.agi-hdr-help{flex:0 0 auto;width:18px;height:18px;margin:0 4px;padding:0;cursor:pointer;
 border-radius:5px;border:1px solid #4a7fb5;background:#31506e;color:#e8f2ff;
 font:700 11px/1 system-ui,sans-serif;display:inline-flex;align-items:center;justify-content:center;}
.agi-hdr-help:hover{background:#3b6287;border-color:#7fd4ff;color:#fff;}
.agi-bar{flex:0 0 ${BAR_H}px;height:${BAR_H}px;display:flex;gap:4px;align-items:stretch;
 min-width:0;overflow:hidden;}
.agi-bar.agi-paint{display:none;}
.agi-panel.agi-painting .agi-bar.agi-paint{display:flex;}
.agi-chips{flex:0 0 ${CHIP_H}px;height:${CHIP_H}px;display:none;gap:3px;align-items:stretch;
 min-width:0;overflow:hidden;}
.agi-panel.agi-canvas-on .agi-chips{display:flex;}
.agi-anchors{flex:0 0 ${CHIP_H}px;height:${CHIP_H}px;display:none;gap:3px;align-items:stretch;
 min-width:0;overflow:hidden;}
.agi-panel.agi-anchor-on .agi-anchors{display:flex;}
.agi-pal{flex:0 0 ${PAL_H}px;height:${PAL_H}px;display:none;gap:2px;align-items:stretch;
 min-width:0;overflow:hidden;}
.agi-panel.agi-pal-on .agi-pal{display:flex;}
.agi-chip{flex:1 1 auto;min-width:0;border:1px solid #3d444c;border-radius:4px;background:#2c3138;
 color:#c8d2da;font:600 9px system-ui,sans-serif;cursor:pointer;padding:0 2px;white-space:nowrap;
 overflow:hidden;text-overflow:ellipsis;transition:background .12s,border-color .12s;}
.agi-chip:hover{background:#3a424c;border-color:#5a646e;}
.agi-chip.agi-on{background:#31506e;border-color:#4a7fb5;color:#fff;}
.agi-chip.agi-glyph{font:600 12px system-ui,sans-serif;}
.agi-sw{flex:1 1 auto;min-width:6px;border:1px solid #2a2f36;border-radius:3px;cursor:pointer;
 padding:0;transition:transform .1s,border-color .1s;}
.agi-sw:hover{transform:translateY(-1px);border-color:#8fa3ad;}
.agi-sw.agi-on{border-color:#7fd4ff;box-shadow:0 0 0 1px #7fd4ff inset;}
.agi-btn{flex:1 1 auto;min-width:0;border:1px solid #444;border-radius:5px;background:#3a3a3a;color:#eee;
 font:600 11px system-ui,sans-serif;cursor:pointer;padding:0 4px;white-space:nowrap;overflow:hidden;
 text-overflow:ellipsis;transition:background .12s,border-color .12s;}
.agi-btn:hover{background:#4a4a4a;border-color:#666;}
.agi-btn:active{transform:translateY(1px);}
.agi-btn.agi-icon{flex:0 0 24px;font-size:12px;padding:0;}
.agi-btn.agi-help{flex:0 0 24px;background:#2f4a5e;border-color:#3f6a94;font-weight:700;}
.agi-btn.agi-help:hover{background:#3b6287;}
.agi-btn.agi-go{background:#2f6b2f;border-color:#3f8a3f;display:none;}
.agi-panel.agi-waiting .agi-btn.agi-go{display:block;}
.agi-btn.agi-on{background:#31506e;border-color:#4a7fb5;color:#fff;}
.agi-btn.agi-dim{opacity:.4;}
.agi-spoiler{flex:0 0 20px;display:flex;align-items:center;justify-content:center;cursor:pointer;
 border:1px solid #444;border-radius:5px;background:#333;}
.agi-spoiler i{width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;
 border-top:7px solid #cfcfcf;display:block;transition:transform .15s;}
.agi-panel.agi-collapsed .agi-spoiler i{transform:rotate(-90deg);}
.agi-track{position:relative;flex:1 1 40px;min-width:26px;height:${BAR_H}px;cursor:pointer;
 touch-action:none;outline:none;}
.agi-track .agi-rail{position:absolute;left:4px;right:4px;top:50%;height:4px;margin-top:-1px;
 border-radius:2px;background:#2b3a42;pointer-events:none;}
.agi-track .agi-fill{position:absolute;left:4px;top:50%;height:4px;margin-top:-1px;width:0;
 border-radius:2px;background:linear-gradient(90deg,#3d6b7d,#7fd4ff);pointer-events:none;}
.agi-track .agi-thumb{position:absolute;top:50%;left:4px;width:10px;height:10px;margin:-4px 0 0 -5px;
 border-radius:50%;background:#7fd4ff;pointer-events:none;}
.agi-track:focus-visible .agi-thumb{box-shadow:0 0 0 2px rgba(127,212,255,.45);}
.agi-track .agi-cap{position:absolute;left:0;right:0;top:1px;text-align:center;font:600 9px system-ui;
 color:#8fa3ad;pointer-events:none;overflow:hidden;white-space:nowrap;}
.agi-stage{position:relative;flex:1 1 auto;min-height:0;background:#141414;border:1px solid #333;
 border-radius:6px;overflow:hidden;touch-action:none;cursor:crosshair;}
.agi-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;
 background:#141414;pointer-events:none;}
.agi-empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
 text-align:center;padding:12px;color:#9a9a9a;font-size:11px;white-space:pre-line;pointer-events:none;}
.agi-drop{position:absolute;inset:0;display:none;align-items:center;justify-content:center;
 background:rgba(70,130,180,.28);border:2px dashed #7fd4ff;border-radius:6px;color:#fff;
 font-weight:600;pointer-events:none;}
.agi-panel.agi-dragover .agi-drop{display:flex;}
.agi-panel.agi-waiting .agi-stage{border-color:#d9a441;}
.agi-panel.agi-painting .agi-stage{border-color:#7fd4ff;}
.agi-panel.agi-dirty .agi-stage{border-color:#ffd166;}
.agi-status{flex:0 0 ${STATUS_H}px;height:${STATUS_H}px;line-height:${STATUS_H}px;text-align:center;
 color:#bbb;font-size:11px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;pointer-events:none;}
.agi-size{flex:0 0 ${SIZE_H}px;height:${SIZE_H}px;line-height:${SIZE_H}px;text-align:center;color:#8f8f8f;
 font-size:10px;font-variant-numeric:tabular-nums;overflow:hidden;white-space:nowrap;
 text-overflow:ellipsis;pointer-events:none;}
.agi-panel.agi-collapsed .agi-stage,.agi-panel.agi-collapsed .agi-size,
.agi-panel.agi-collapsed .agi-chips,.agi-panel.agi-collapsed .agi-anchors,
.agi-panel.agi-collapsed .agi-pal,.agi-panel.agi-collapsed .agi-bar.agi-paint{display:none;}
.agi-help{position:fixed;inset:0;z-index:10000;display:none;align-items:center;justify-content:center;
 background:rgba(0,0,0,.55);font:13px/1.5 system-ui,sans-serif;}
.agi-help.agi-open{display:flex;}
.agi-help-box{width:min(880px,92vw);max-height:86vh;display:flex;flex-direction:column;background:#1d2026;
 border:1px solid #3a4048;border-radius:10px;color:#dcdcdc;box-shadow:0 18px 60px rgba(0,0,0,.6);}
.agi-help-top{display:flex;align-items:center;gap:8px;padding:12px 14px;border-bottom:1px solid #333a42;}
.agi-help-title{flex:1 1 auto;font:700 15px system-ui,sans-serif;}
.agi-help-lang{flex:0 0 auto;display:flex;gap:4px;}
.agi-help-lang button{border:1px solid #444;background:#2c3138;color:#ddd;border-radius:5px;
 padding:3px 9px;cursor:pointer;font:600 11px system-ui;}
.agi-help-lang button.agi-on{background:#31506e;border-color:#4a7fb5;}
.agi-help-body{overflow-y:auto;padding:6px 16px 16px;scrollbar-width:thin;scrollbar-color:#3d6b7d #1d2026;}
.agi-help-body::-webkit-scrollbar{width:10px;}
.agi-help-body::-webkit-scrollbar-track{background:#1d2026;}
.agi-help-body::-webkit-scrollbar-thumb{background:#3d6b7d;border-radius:5px;}
.agi-help-body::-webkit-scrollbar-thumb:hover{background:#7fd4ff;}
.agi-help-body h3{margin:16px 0 6px;font:700 13px system-ui;color:#7fd4ff;}
.agi-help-body p{margin:0 0 8px;}
.agi-help-body p.agi-ru{color:#b9c4cc;}
.agi-th{position:fixed;inset:0;z-index:10001;display:flex;align-items:center;justify-content:center;
 background:rgba(0,0,0,.62);font:12px/1.4 system-ui,sans-serif;color:#ccc;}
.agi-th-box{display:flex;flex-direction:column;gap:10px;width:min(1100px,94vw);height:min(780px,90vh);
 padding:12px;box-sizing:border-box;border-radius:10px;background:#1b1b1b;border:1px solid #3a4048;
 box-shadow:0 18px 60px rgba(0,0,0,.6);}
.agi-th-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.agi-th-foot{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.agi-th-title{font:700 13px system-ui,sans-serif;color:#e6ebf5;}
.agi-th-grow{flex:1 1 auto;}
.agi-th-note{margin-left:auto;font:11px system-ui,sans-serif;color:#8fa3ad;}
.agi-th-field{height:28px;padding:0 8px;box-sizing:border-box;border-radius:5px;color:#dfe6f2;
 background:#141414;border:1px solid #3d444c;font:12px system-ui,sans-serif;outline:none;}
.agi-th-field:focus{border-color:#4a7fb5;}
.agi-th-search{width:190px;}
.agi-th-size{width:120px;padding:0;accent-color:#7fd4ff;background:transparent;border:none;}
.agi-th-tab{height:28px;padding:0 14px;cursor:pointer;border-radius:5px;font:600 12px system-ui,sans-serif;
 color:#c8d2da;background:#2c3138;border:1px solid #3d444c;}
.agi-th-tab:hover{background:#3a424c;border-color:#5a646e;}
.agi-th-tab.agi-on{color:#fff;background:#31506e;border-color:#4a7fb5;}
.agi-th-icon{flex:0 0 28px;height:28px;padding:0;cursor:pointer;border-radius:5px;font:13px system-ui;
 color:#eee;background:#3a3a3a;border:1px solid #444;}
.agi-th-icon:hover{background:#4a4a4a;border-color:#7fd4ff;color:#7fd4ff;}
.agi-th-view{position:relative;flex:1 1 auto;min-height:0;overflow:auto;border-radius:8px;
 background:#101215;border:1px solid #2a2f36;contain:strict;scrollbar-width:thin;
 scrollbar-color:#3d6b7d #101215;}
.agi-th-view::-webkit-scrollbar{width:10px;height:10px;}
.agi-th-view::-webkit-scrollbar-track{background:#101215;}
.agi-th-view::-webkit-scrollbar-thumb{background:#3d6b7d;border-radius:5px;border:2px solid #101215;}
.agi-th-view::-webkit-scrollbar-thumb:hover{background:#7fd4ff;}
.agi-th-sizer{position:relative;width:100%;}
.agi-th-card{position:absolute;box-sizing:border-box;overflow:hidden;cursor:pointer;border-radius:7px;
 background:#15151b;border:1px solid #2a2f36;}
.agi-th-card img{display:block;width:100%;height:100%;object-fit:contain;background:#0b0b0f;}
.agi-th-card:hover{border-color:#7fd4ff;}
.agi-th-card.agi-sel{border-color:#7fd4ff;box-shadow:inset 0 0 0 2px #7fd4ff;}
.agi-th-card.agi-cur{border-color:#ffd166;box-shadow:inset 0 0 0 2px #ffd166;}
.agi-th-name{position:absolute;left:0;right:0;bottom:0;padding:3px 5px;font:10px/1.2 system-ui,sans-serif;
 color:#dfe6f2;background:linear-gradient(transparent,rgba(0,0,0,.82));white-space:nowrap;overflow:hidden;
 text-overflow:ellipsis;pointer-events:none;}
.agi-th-empty{position:absolute;left:0;right:0;top:20px;text-align:center;font:12px system-ui,sans-serif;
 color:#8fa3ad;pointer-events:none;}
`;
    document.head.appendChild(st);
}

function getFileInput(onPick) {
    if (!fileInput) {
        fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = "image/png,image/jpeg,image/webp,image/bmp,image/tiff,image/gif";
        fileInput.style.display = "none";
        document.body.appendChild(fileInput);
        fileInput.onchange = (ev) => {
            const list = ev.target.files;
            const copy = list && list.length ? Array.from(list) : [];
            const cb = fileInput._pick;
            fileInput.value = "";
            if (copy.length && cb) cb(copy[0]);
        };
    }
    fileInput._pick = onPick;
    return fileInput;
}

async function loadHelp() {
    if (helpData) return helpData;
    try {
        const r = await fetch(api.apiURL("/agsoft/inpaint/help"));
        if (r.ok) helpData = await r.json();
    } catch (e) {
        console.warn("[AGSoft Inpaint] help fetch failed:", e);
    }
    if (!helpData) {
        const offline = {
            h: "Справка недоступна",
            en: "The guide is served by the node itself; restart ComfyUI and reload the page.",
            ru: "Руководство отдаёт сама нода; перезапустите ComfyUI и обновите страницу.",
        };
        helpData = {
            crop: { title: "AGSoft Inpaint Crop", sections: [offline] },
            outpaint: { title: "AGSoft Outpaint", sections: [offline] },
            stitch: { title: "AGSoft Inpaint Stitch", sections: [offline] },
        };
    }
    return helpData;
}

function renderHelp(kind) {
    const data = helpData && helpData[kind];
    if (!helpEl || !data) return;
    helpEl.querySelector(".agi-help-title").textContent = data.title || "AGSoft Inpaint";
    const body = helpEl.querySelector(".agi-help-body");
    body.textContent = "";
    for (const sec of data.sections || []) {
        const h = document.createElement("h3");
        h.textContent = sec.h || "";
        body.appendChild(h);
        if (helpLang !== "ru") {
            const p = document.createElement("p");
            p.textContent = sec.en || "";
            body.appendChild(p);
        }
        if (helpLang !== "en") {
            const p = document.createElement("p");
            p.className = "agi-ru";
            p.textContent = sec.ru || "";
            body.appendChild(p);
        }
    }
    for (const b of helpEl.querySelectorAll(".agi-help-lang button")) {
        b.classList.toggle("agi-on", b.dataset.lang === helpLang);
    }
}

async function openHelp(kind) {
    if (!helpEl) {
        helpEl = document.createElement("div");
        helpEl.className = "agi-help";
        const box = document.createElement("div");
        box.className = "agi-help-box";
        const top = document.createElement("div");
        top.className = "agi-help-top";
        const title = document.createElement("div");
        title.className = "agi-help-title";
        const lang = document.createElement("div");
        lang.className = "agi-help-lang";
        for (const code of ["en", "ru", "both"]) {
            const b = document.createElement("button");
            b.type = "button";
            b.dataset.lang = code;
            b.textContent = code === "both" ? "EN+RU" : code.toUpperCase();
            b.addEventListener("click", () => {
                helpLang = code;
                renderHelp(helpEl.dataset.kind || "crop");
            });
            lang.appendChild(b);
        }
        const close = document.createElement("button");
        close.type = "button";
        close.className = "agi-btn agi-icon";
        close.textContent = "✕";
        close.title = "Close the guide.\n---\nЗакрыть руководство.";
        close.addEventListener("click", closeHelp);
        top.append(title, lang, close);
        const body = document.createElement("div");
        body.className = "agi-help-body";
        box.append(top, body);
        helpEl.appendChild(box);
        helpEl.addEventListener("pointerdown", (e) => {
            if (e.target === helpEl) closeHelp();
            e.stopPropagation();
        });
        document.body.appendChild(helpEl);
    }
    helpEl.dataset.kind = kind;
    helpEl.classList.add("agi-open");
    await loadHelp();
    renderHelp(kind);
}

function closeHelp() {
    if (helpEl) helpEl.classList.remove("agi-open");
}

// ==============================================================================
// HEADER HELP / СПРАВКА В ЗАГОЛОВКЕ
// ==============================================================================
// Nodes 2.0 renders the node as DOM and never calls onDrawForeground, so the
// painted badge cannot appear there: a real button is injected next to the title.
// Nodes 2.0 рисует ноду как DOM и не зовёт onDrawForeground, поэтому нарисованный
// бейдж там невозможен: рядом с названием вставляется настоящая кнопка.
function dropHeaderHelp(st) {
    if (!st || !st.headerBtn) return;
    safe(() => st.headerBtn.remove(), "header help remove");
    st.headerBtn = null;
}

function scanTitle(root, panel, want, depth) {
    if (!root || depth > 7 || !want) return null;
    for (const child of root.children) {
        if (child === panel || child.contains(panel)) continue;
        if (child.classList && child.classList.contains("agi-panel")) continue;
        const raw = child.tagName === "INPUT" ? child.value : child.textContent;
        const key = titleKey(raw);
        if (child.children.length === 0 && key.length >= 6
            && (key === want || want.includes(key) || key.includes(want))) {
            return child;
        }
        const deeper = scanTitle(child, panel, want, depth + 1);
        if (deeper) return deeper;
    }
    return null;
}

function headerTitleLeaf(st) {
    const panel = st.panel;
    if (!panel || !panel.isConnected) return null;
    const want = titleKey(st.node.title);
    let card = panel.parentElement;
    for (let hop = 0; hop < 10 && card && card !== document.body; hop++) {
        // Stop before a container that holds another node: injecting there would
        // put the button into a foreign header.
        // Стоп перед контейнером с другой нодой: иначе кнопка уедет в чужой заголовок.
        const panels = card.querySelectorAll(".agi-panel");
        if (panels.length !== 1 || panels[0] !== panel) return null;
        for (const sel of TITLE_SEL) {
            const found = safe(() => card.querySelector(sel), "title selector");
            if (found && !found.contains(panel) && !panel.contains(found)) return found;
        }
        const leaf = scanTitle(card, panel, want, 0);
        if (leaf) return leaf;
        card = card.parentElement;
    }
    return null;
}

function syncHeaderHelp(st) {
    if (!st.isVueMode()) {
        dropHeaderHelp(st);
        return;
    }
    if (st.headerBtn && st.headerBtn.isConnected) return;
    dropHeaderHelp(st);
    const now = Date.now();
    if (now - num(st.headerTryAt, 0) < HEADER_RETRY_MS) return;
    st.headerTryAt = now;
    const leaf = headerTitleLeaf(st);
    if (!leaf || !leaf.parentElement) return;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "agi-hdr-help";
    b.textContent = "?";
    b.title = "Open the full guide (EN + RU).\n---\nОткрыть подробное руководство (EN + RU).";
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        openHelp(st.kind);
    });
    leaf.insertAdjacentElement("afterend", b);
    st.headerBtn = b;
}

function insideRect(r, x, y) {
    return !!r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}

function values(node) {
    const out = {};
    for (const w of node.widgets || []) out[w.name] = w.value;
    return out;
}

function setWidget(node, name, value) {
    const w = (node.widgets || []).find((x) => x.name === name);
    if (!w || w.value === value) return false;
    w.value = value;
    if (typeof w.callback === "function") safe(() => w.callback(value), "widget callback");
    return true;
}

function linkedNames(node) {
    const set = new Set();
    for (const inp of node.inputs || []) {
        if (inp && inp.link != null) set.add(inp.name);
    }
    return set;
}

// The core upload row created by image_upload must survive auto-hiding.
// Нативный ряд загрузки от image_upload должен переживать авто-скрытие.
function isUploadButton(w) {
    if (!w || w.type !== "button") return false;
    const label = `${w.name || ""} ${w.label || ""}`.toLowerCase();
    return label.includes("upload");
}

function zeroSize() {
    return [0, -4];
}

function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__agi_cs")) {
            w.__agi_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = zeroSize;
    } else if (Object.prototype.hasOwnProperty.call(w, "__agi_cs")) {
        if (w.__agi_cs) w.computeSize = w.__agi_cs;
        else delete w.computeSize;
        delete w.__agi_cs;
    }
}

function setHidden(w, hidden) {
    safe(() => { w.hidden = hidden; }, "hidden flag");
    safe(() => { if (w.options) w.options.hidden = hidden; }, "options flag");
    safe(() => {
        if (hidden) w.y = Y_OFF;
        else if (w.y === Y_OFF) w.y = 0;
    }, "hit map");
    safe(() => applySize(w, hidden), "size");
}

function splitAnnotated(name) {
    let type = "input";
    let value = String(name || "");
    const m = value.match(/^(.*)\s\[(input|output|temp)\]$/i);
    if (m) {
        value = m[1];
        type = m[2].toLowerCase();
    }
    const clean = value.replace(/\\/g, "/");
    const index = clean.lastIndexOf("/");
    return {
        filename: index >= 0 ? clean.slice(index + 1) : clean,
        subfolder: index >= 0 ? clean.slice(0, index) : "",
        type,
    };
}

function viewUrl(name, stamp) {
    const ref = splitAnnotated(name);
    const query = "filename=" + encodeURIComponent(ref.filename)
        + "&subfolder=" + encodeURIComponent(ref.subfolder);
    return api.apiURL("/view?" + query + "&type=" + ref.type + "&rand=" + (stamp || Date.now()));
}

function thumbUrl(item, px, kind) {
    const query = "filename=" + encodeURIComponent(item.name)
        + "&subfolder=" + encodeURIComponent(item.subfolder || "");
    return api.apiURL("/agsoft/inpaint/thumb?" + query + "&type=" + kind
        + "&size=" + px + "&v=" + item.mtime);
}

function fullName(item) {
    return item.subfolder ? item.subfolder + "/" + item.name : item.name;
}

function upstreamImage(node) {
    const graph = app.graph;
    if (!graph) return null;
    let cur = node;
    for (let hop = 0; hop < 6; hop++) {
        const inp = (cur.inputs || []).find((i) => i.name === "image" || i.name === "images");
        if (!inp || inp.link == null) return null;
        const link = graph.links[inp.link];
        if (!link) return null;
        const src = graph.getNodeById(link.origin_id);
        if (!src) return null;
        const iw = (src.widgets || []).find((w) => w.name === "image");
        if (iw && iw.value) {
            const ref = splitAnnotated(iw.value);
            const url = "/view?filename=" + encodeURIComponent(ref.filename) + "&type=" + ref.type
                + (ref.subfolder ? "&subfolder=" + encodeURIComponent(ref.subfolder) : "");
            return { url: api.apiURL(url), loader: src, widget: iw };
        }
        if (src.imgs && src.imgs.length && src.imgs[0].src) {
            return { url: src.imgs[0].src, loader: null, widget: null };
        }
        cur = src;
    }
    return null;
}

async function uploadFile(file) {
    const fd = new FormData();
    fd.append("image", file);
    fd.append("overwrite", "false");
    const r = await fetch(api.apiURL("/upload/image"), { method: "POST", body: fd });
    if (!r.ok) throw new Error("http " + r.status);
    return await r.json();
}

// The node's own picker: the file lands in image_name and custom_path steps aside,
// so the Python priority (tensor > path > combo) resolves to the chosen picture.
// Свой выбор ноды: файл попадает в image_name, custom_path уступает, поэтому
// приоритет Python (тензор > путь > комбо) даёт выбранную картинку.
function selectSourceImage(node, name, size) {
    const st = node._agi;
    if (!st || !name) return;
    st.lastImageName = String(name);
    const w = (node.widgets || []).find((x) => x.name === "image_name");
    if (w) {
        const vals = w.options && w.options.values;
        if (Array.isArray(vals) && !vals.includes(name)) vals.push(name);
        w.value = name;
        if (typeof w.callback === "function") safe(() => w.callback(name), "combo callback");
    }
    setWidget(node, "custom_path", "");
    st.vals = values(node);
    st.stamp = 0;
    st.lastSrcKey = "";
    st.pathSeq = (st.pathSeq || 0) + 1;
    st.loadImage(viewUrl(name, Date.now()), num(size && size.w, 0), num(size && size.h, 0));
    st.updateInfo();
}

function setCustomPath(node, path) {
    const st = node._agi;
    if (!st) return;
    setWidget(node, "custom_path", String(path || ""));
    st.vals = values(node);
    st.stamp = 0;
    st.lastSrcKey = "";
    st.updateInfo();
    st.schedulePath();
}

async function importServerFile(node, ref) {
    const st = node._agi;
    if (!st) return;
    st.flash("📥 Импорт в input...");
    try {
        const r = await fetch(api.apiURL("/agsoft/inpaint/import"), {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                filename: ref.filename,
                subfolder: ref.subfolder || "",
                type: ref.type || "input",
            }),
        });
        if (!r.ok) {
            st.flash("❌ Импорт не удался");
            return;
        }
        const d = await r.json();
        selectSourceImage(node, d.image, { w: num(d.width, 0), h: num(d.height, 0) });
        st.flash("✅ " + d.image);
    } catch (e) {
        console.warn("[AGSoft Inpaint] import failed:", e);
        st.flash("❌ Импорт не удался");
    }
}

async function uploadToNode(node, file) {
    const st = node._agi;
    if (!st || !file) return;
    if (file.type && !file.type.startsWith("image/")) {
        st.flash("❌ Только изображения");
        return;
    }
    const src = upstreamImage(node);
    st.flash("📤 Загрузка...");
    try {
        const data = await uploadFile(file);
        if (!data || !data.name) throw new Error("no name");
        const name = data.subfolder ? data.subfolder + "/" + data.name : data.name;
        if (src && src.loader && src.widget) {
            const vals = src.widget.options && src.widget.options.values;
            if (Array.isArray(vals) && !vals.includes(name)) vals.push(name);
            src.widget.value = name;
            if (typeof src.widget.callback === "function") src.widget.callback(name);
            src.loader.setDirtyCanvas(true, true);
            st.loadImage(viewUrl(name, Date.now()), 0, 0);
        } else {
            selectSourceImage(node, name, null);
        }
        st.flash("✅ Загружено");
    } catch (e) {
        console.warn("[AGSoft Inpaint] upload failed:", e);
        st.flash("❌ Загрузка не удалась");
    }
}

function parseViewRef(text) {
    let url = null;
    try {
        url = new URL(String(text), window.location.origin);
    } catch (e) {
        return null;
    }
    if (!/\/view\/?$/.test(url.pathname)) return null;
    const filename = url.searchParams.get("filename") || "";
    if (!filename) return null;
    return {
        filename,
        subfolder: url.searchParams.get("subfolder") || "",
        type: url.searchParams.get("type") || "input",
    };
}

function fileUrlToPath(text) {
    let value = decodeURIComponent(String(text).replace(/^file:\/\/+/i, ""));
    if (/^\/[a-zA-Z]:/.test(value)) value = value.slice(1);
    return value;
}

function looksLikePath(text) {
    const value = String(text || "").trim();
    if (!IMAGE_EXT_RE.test(value)) return false;
    return /^[a-zA-Z]:[\\/]/.test(value) || value.startsWith("/") || value.startsWith("\\\\");
}

// Data is read synchronously: dataTransfer is empty once the event is gone.
// Данные читаются синхронно: после события dataTransfer уже пуст.
function readTransfer(transfer) {
    const data = { files: [], texts: [] };
    if (!transfer) return data;
    for (const file of Array.from(transfer.files || [])) data.files.push(file);
    for (const type of Array.from(transfer.types || [])) {
        if (type === "Files") continue;
        let value = "";
        try {
            value = transfer.getData(type);
        } catch (e) {
            value = "";
        }
        if (value) data.texts.push(value);
    }
    return data;
}

function pickLink(texts) {
    for (const block of texts) {
        for (const rawLine of String(block).split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line || line.startsWith("#")) continue;
            const html = line.match(/src\s*=\s*["']([^"']+)["']/i);
            const candidate = html ? html[1] : line.split("\t")[0];
            if (parseViewRef(candidate)) return candidate;
            if (/^(file|https?):/i.test(candidate)) return candidate;
            if (looksLikePath(candidate)) return candidate;
            if (IMAGE_EXT_RE.test(candidate)) return candidate;
        }
    }
    return "";
}

async function applyLink(node, link) {
    const st = node._agi;
    const ref = parseViewRef(link);
    if (ref) {
        await importServerFile(node, ref);
        return;
    }
    if (/^file:/i.test(link)) {
        setCustomPath(node, fileUrlToPath(link));
        return;
    }
    if (looksLikePath(link)) {
        setCustomPath(node, link.trim());
        return;
    }
    if (/^https?:/i.test(link)) {
        try {
            const r = await fetch(link);
            if (!r.ok) throw new Error("http " + r.status);
            const blob = await r.blob();
            const tail = link.split("?")[0].split("/").pop() || "image.png";
            await uploadToNode(node, new File([blob], tail, { type: blob.type }));
        } catch (e) {
            console.warn("[AGSoft Inpaint] link fetch failed:", e);
            if (st) st.flash("❌ Ссылка недоступна");
        }
        return;
    }
    if (IMAGE_EXT_RE.test(link.trim())) {
        await importServerFile(node, { filename: link.trim(), subfolder: "", type: "input" });
        return;
    }
    if (st) st.flash("❌ Неподдерживаемый объект");
}

async function applyTransfer(node, data) {
    const st = node._agi;
    if (!st) return;
    const now = Date.now();
    if (now - num(st.lastDropAt, 0) < DROP_GUARD_MS) return;
    st.lastDropAt = now;
    // The link wins over files: the browser synthesizes a re-encoded copy.
    // Ссылка важнее файлов: браузер подкладывает пережатую копию.
    const link = pickLink(data.texts);
    if (link) {
        await applyLink(node, link);
        return;
    }
    if (data.files.length) {
        await uploadToNode(node, data.files[0]);
        return;
    }
    st.flash("❌ Нечего загружать");
}

// ==============================================================================
// THUMBNAIL PICKER / ОКНО ЭСКИЗОВ
// ==============================================================================
function closeThumbs() {
    if (!thumbDialog) return;
    const d = thumbDialog;
    thumbDialog = null;
    document.removeEventListener("keydown", d.onKey, true);
    if (d.observer) safe(() => d.observer.disconnect(), "picker observer");
    if (d.raf) cancelAnimationFrame(d.raf);
    if (d.searchTimer) clearTimeout(d.searchTimer);
    d.cards.clear();
    d.overlay.remove();
}

function createThumbCard(d, index) {
    const item = d.view[index];
    const full = fullName(item);
    const card = document.createElement("div");
    card.className = "agi-th-card";
    if (full === d.current) card.classList.add("agi-sel");
    if (index === d.cursor) card.classList.add("agi-cur");
    card.title = full;
    card.style.left = ((index % d.cols) * d.rowH) + "px";
    card.style.top = (Math.floor(index / d.cols) * d.rowH) + "px";
    card.style.width = d.cell + "px";
    card.style.height = d.cell + "px";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = item.name;
    img.src = thumbUrl(item, d.px, d.kind);
    img.onerror = () => img.remove();
    const name = document.createElement("div");
    name.className = "agi-th-name";
    name.textContent = item.name;
    card.append(img, name);
    card.onclick = () => pickThumbIndex(index);
    return card;
}

function renderThumbWindow() {
    const d = thumbDialog;
    if (!d) return;
    if (!d.view.length) {
        for (const card of d.cards.values()) card.remove();
        d.cards.clear();
        return;
    }
    const rows = Math.ceil(d.view.length / d.cols);
    const top = d.viewport.scrollTop;
    const height = d.viewport.clientHeight;
    const first = Math.max(0, Math.floor(top / d.rowH) - THUMB_OVERSCAN);
    const last = Math.min(rows, Math.ceil((top + height) / d.rowH) + THUMB_OVERSCAN);
    const needed = new Set();
    for (let row = first; row < last; row++) {
        for (let col = 0; col < d.cols; col++) {
            const index = row * d.cols + col;
            if (index >= d.view.length) break;
            needed.add(index);
        }
    }
    for (const [index, card] of d.cards) {
        if (needed.has(index)) continue;
        card.remove();
        d.cards.delete(index);
    }
    for (const index of needed) {
        if (d.cards.has(index)) continue;
        const card = createThumbCard(d, index);
        d.sizer.appendChild(card);
        d.cards.set(index, card);
    }
    for (const [index, card] of d.cards) {
        card.classList.toggle("agi-cur", index === d.cursor);
    }
}

function layoutThumbs() {
    const d = thumbDialog;
    if (!d) return;
    const wanted = num(d.size.value, 140);
    const width = Math.max(d.viewport.clientWidth, wanted);
    const cols = Math.max(1, Math.floor((width + THUMB_GAP) / (wanted + THUMB_GAP)));
    d.cols = cols;
    d.cell = Math.max(48, Math.floor((width - THUMB_GAP * (cols - 1)) / cols));
    d.rowH = d.cell + THUMB_GAP;
    // Three fixed thumbnail sizes maximize cache hits on the server.
    // Три фиксированных размера эскизов дают максимум попаданий в кэш сервера.
    d.px = d.cell <= 130 ? 128 : (d.cell <= 260 ? 256 : 384);
    const rows = Math.ceil(d.view.length / cols);
    d.sizer.style.height = Math.max(0, rows * d.rowH - THUMB_GAP) + "px";
    d.empty.style.display = d.view.length ? "none" : "block";
    for (const card of d.cards.values()) card.remove();
    d.cards.clear();
    renderThumbWindow();
}

function scrollThumbIntoView(index) {
    const d = thumbDialog;
    if (!d) return;
    const top = Math.floor(index / d.cols) * d.rowH;
    const viewTop = d.viewport.scrollTop;
    const viewBottom = viewTop + d.viewport.clientHeight;
    if (top < viewTop) d.viewport.scrollTop = top;
    else if (top + d.cell > viewBottom) d.viewport.scrollTop = top + d.cell - d.viewport.clientHeight;
    renderThumbWindow();
}

function centerThumbOn(index) {
    const d = thumbDialog;
    if (!d) return;
    const row = Math.floor(index / d.cols);
    d.viewport.scrollTop = Math.max(0, row * d.rowH - (d.viewport.clientHeight - d.cell) / 2);
    renderThumbWindow();
}

function moveThumbCursor(delta) {
    const d = thumbDialog;
    if (!d || !d.view.length) return;
    const next = clamp(d.cursor + delta, 0, d.view.length - 1);
    if (next === d.cursor) return;
    d.cursor = next;
    scrollThumbIntoView(next);
}

function pickThumbIndex(index) {
    const d = thumbDialog;
    if (!d) return;
    const item = d.view[index];
    if (!item) return;
    const node = d.node;
    const kind = d.kind;
    closeThumbs();
    if (kind === "output") {
        // An output file is copied into input: that is how it becomes a source.
        // Файл из output копируется в input: только так он станет источником.
        importServerFile(node, { filename: item.name, subfolder: item.subfolder, type: "output" });
        return;
    }
    selectSourceImage(node, fullName(item), null);
}

function filterThumbs() {
    const d = thumbDialog;
    if (!d) return;
    const term = d.search.value.trim().toLowerCase();
    const folder = d.folder.value;
    d.current = d.kind === "input" ? String(values(d.node).image_name || "") : "";
    d.view = d.files.filter((item) => {
        if (folder !== "*" && item.subfolder !== folder) return false;
        if (!term) return true;
        return fullName(item).toLowerCase().includes(term);
    });
    d.count.textContent = d.view.length + " / " + d.files.length;
    const index = d.current ? d.view.findIndex((item) => fullName(item) === d.current) : -1;
    d.cursor = index >= 0 ? index : 0;
    d.viewport.scrollTop = 0;
    layoutThumbs();
    if (index >= 0) centerThumbOn(index);
}

async function loadThumbs(force) {
    const d = thumbDialog;
    if (!d) return;
    d.count.textContent = "…";
    try {
        const query = "type=" + d.kind + "&force=" + (force ? 1 : 0);
        const r = await fetch(api.apiURL("/agsoft/inpaint/thumbs?" + query));
        if (!r.ok) throw new Error("http " + r.status);
        const data = await r.json();
        if (thumbDialog !== d) return;
        d.files = Array.isArray(data.files) ? data.files : [];
        const folders = Array.isArray(data.folders) ? data.folders : [];
        const selected = d.folder.value || "*";
        d.folder.replaceChildren();
        const all = document.createElement("option");
        all.value = "*";
        all.textContent = "all folders / все папки";
        d.folder.appendChild(all);
        for (const name of folders) {
            const option = document.createElement("option");
            option.value = name;
            option.textContent = name;
            d.folder.appendChild(option);
        }
        d.folder.value = folders.includes(selected) ? selected : "*";
        filterThumbs();
    } catch (e) {
        console.warn("[AGSoft Inpaint] thumbnails failed:", e);
        if (thumbDialog === d) d.count.textContent = "error / ошибка";
    }
}

function setPickerKind(kind) {
    const d = thumbDialog;
    if (!d || d.kind === kind) return;
    d.kind = kind;
    d.files = [];
    d.view = [];
    d.cursor = 0;
    d.folder.value = "*";
    d.inputTab.classList.toggle("agi-on", kind === "input");
    d.outputTab.classList.toggle("agi-on", kind === "output");
    d.title.textContent = kind === "output"
        ? "🖼 Output thumbnails / Эскизы output"
        : "🖼 Input thumbnails / Эскизы input";
    d.note.textContent = kind === "output"
        ? "output → copy into input / output → копия в input"
        : "arrows + Enter / стрелки + Enter";
    loadThumbs(false);
}

function pickerKeyDown(e) {
    const d = thumbDialog;
    if (!d) return;
    if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeThumbs();
        return;
    }
    const inSearch = document.activeElement === d.search;
    if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        pickThumbIndex(d.cursor);
        return;
    }
    // Inside the search field left/right move the text caret.
    // В поле поиска стрелки влево/вправо двигают каретку текста.
    if (inSearch && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
    const deltas = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -d.cols, ArrowDown: d.cols };
    const delta = deltas[e.key];
    if (delta === undefined) return;
    e.preventDefault();
    e.stopPropagation();
    moveThumbCursor(delta);
}

function openThumbs(node) {
    if (thumbDialog && thumbDialog.node === node
        && Date.now() - thumbDialog.openedAt < PICKER_GUARD_MS) return true;
    closeThumbs();
    try {
        const overlay = document.createElement("div");
        overlay.className = "agi-th";
        const box = document.createElement("div");
        box.className = "agi-th-box";
        const head = document.createElement("div");
        head.className = "agi-th-head";
        const foot = document.createElement("div");
        foot.className = "agi-th-foot";

        const title = document.createElement("div");
        title.className = "agi-th-title agi-th-grow";
        title.textContent = "🖼 Input thumbnails / Эскизы input";
        const count = document.createElement("div");
        count.className = "agi-th-title";
        count.textContent = "…";
        const search = document.createElement("input");
        search.className = "agi-th-field agi-th-search";
        search.type = "text";
        search.placeholder = "search / поиск";
        const folder = document.createElement("select");
        folder.className = "agi-th-field";
        const size = document.createElement("input");
        size.className = "agi-th-field agi-th-size";
        size.type = "range";
        size.min = "90";
        size.max = "260";
        size.step = "10";
        size.value = "140";
        size.title = "Thumbnail size / Размер эскизов";
        const refresh = document.createElement("button");
        refresh.type = "button";
        refresh.className = "agi-th-icon";
        refresh.textContent = "⟳";
        refresh.title = "Refresh / Обновить";
        const close = document.createElement("button");
        close.type = "button";
        close.className = "agi-th-icon";
        close.textContent = "✕";
        close.title = "Close / Закрыть";

        const inputTab = document.createElement("button");
        inputTab.type = "button";
        inputTab.className = "agi-th-tab agi-on";
        inputTab.textContent = "📥 input";
        inputTab.title = "Input folder / Папка input";
        const outputTab = document.createElement("button");
        outputTab.type = "button";
        outputTab.className = "agi-th-tab";
        outputTab.textContent = "📤 output";
        outputTab.title = "Output folder / Папка output";
        const note = document.createElement("div");
        note.className = "agi-th-note";
        note.textContent = "arrows + Enter / стрелки + Enter";

        const viewport = document.createElement("div");
        viewport.className = "agi-th-view";
        const sizer = document.createElement("div");
        sizer.className = "agi-th-sizer";
        const empty = document.createElement("div");
        empty.className = "agi-th-empty";
        empty.textContent = "no images / нет изображений";
        empty.style.display = "none";
        viewport.append(sizer, empty);

        head.append(title, count, search, folder, size, refresh, close);
        foot.append(inputTab, outputTab, note);
        box.append(head, viewport, foot);
        overlay.appendChild(box);

        document.addEventListener("keydown", pickerKeyDown, true);
        overlay.addEventListener("pointerdown", (e) => {
            e.stopPropagation();
            if (e.target === overlay) closeThumbs();
        });

        thumbDialog = {
            node, overlay, viewport, sizer, empty, search, folder, size, count, title, note,
            inputTab, outputTab, onKey: pickerKeyDown,
            kind: "input", files: [], view: [], cards: new Map(),
            cols: 1, cell: 140, rowH: 148, px: 256, current: "", cursor: 0,
            raf: 0, searchTimer: null, observer: null, openedAt: Date.now(),
        };
        const d = thumbDialog;
        viewport.addEventListener("scroll", () => {
            if (d.raf) return;
            d.raf = requestAnimationFrame(() => {
                d.raf = 0;
                renderThumbWindow();
            });
        });
        search.oninput = () => {
            if (d.searchTimer) clearTimeout(d.searchTimer);
            d.searchTimer = setTimeout(() => {
                d.searchTimer = null;
                filterThumbs();
            }, SEARCH_DEBOUNCE_MS);
        };
        folder.onchange = () => filterThumbs();
        size.oninput = () => layoutThumbs();
        refresh.onclick = () => loadThumbs(true);
        close.onclick = () => closeThumbs();
        inputTab.onclick = () => setPickerKind("input");
        outputTab.onclick = () => setPickerKind("output");

        document.body.appendChild(overlay);
        if (typeof ResizeObserver === "function") {
            d.observer = new ResizeObserver(() => safe(layoutThumbs, "picker layout"));
            d.observer.observe(viewport);
        }
        search.focus();
        layoutThumbs();
        loadThumbs(false);
        return true;
    } catch (e) {
        console.warn("[AGSoft Inpaint] picker failed:", e);
        closeThumbs();
        return false;
    }
}

// ==============================================================================
// BRUSH / КИСТЬ
// ==============================================================================
// Overlapping soft stamps saturate and kill SOFT. One path per stroke, drawn as
// concentric passes whose alphas solve a quadratic cumulative profile.
// Наложение мягких отпечатков забивает спад. Один путь на штрих концентрическими
// проходами с альфами под квадратичный суммарный профиль.
function strokeProfile(soft) {
    const core = clamp(1 - num(soft, 0.35), 0, 1);
    const passes = [];
    let prev = 0;
    for (let i = 1; i <= BRUSH_PASSES; i++) {
        const t = i / BRUSH_PASSES;
        const target = t * t;
        const alpha = (target - prev) / Math.max(1e-6, 1 - prev);
        passes.push({ k: core + (1 - core) * (1 - t), a: clamp(alpha, 0, 1) });
        prev = target;
    }
    return passes;
}

function paintStroke(g, stroke, w, h) {
    const pts = (stroke.p || []).map((p) => [p[0] * w, p[1] * h]);
    if (!pts.length) return;
    const radius = Math.max(0.7, num(stroke.r, 0.03) * w);
    g.lineCap = "round";
    g.lineJoin = "round";
    g.strokeStyle = "#ffffff";
    g.fillStyle = "#ffffff";
    for (const pass of strokeProfile(stroke.s)) {
        const rad = Math.max(0.35, radius * pass.k);
        g.globalAlpha = pass.a;
        if (pts.length === 1) {
            g.beginPath();
            g.arc(pts[0][0], pts[0][1], rad, 0, TAU);
            g.fill();
        } else {
            g.lineWidth = rad * 2;
            g.beginPath();
            g.moveTo(pts[0][0], pts[0][1]);
            for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
            g.stroke();
        }
    }
    g.globalAlpha = 1;
}

function compositeStroke(target, stroke, w, h) {
    if (!strokeLayer) strokeLayer = document.createElement("canvas");
    if (strokeLayer.width !== w) strokeLayer.width = w;
    if (strokeLayer.height !== h) strokeLayer.height = h;
    const g = strokeLayer.getContext("2d");
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = 1;
    g.clearRect(0, 0, w, h);
    paintStroke(g, stroke, w, h);
    const tg = target.getContext("2d");
    tg.setTransform(1, 0, 0, 1, 0, 0);
    tg.globalAlpha = 1;
    tg.globalCompositeOperation = stroke.m < 0 ? "destination-out" : "source-over";
    tg.drawImage(strokeLayer, 0, 0);
    tg.globalCompositeOperation = "source-over";
}

// ==============================================================================
// GLOBAL INPUT / ГЛОБАЛЬНЫЙ ВВОД
// ==============================================================================
function bindGlobal() {
    if (globalBound) return;
    globalBound = true;
    document.addEventListener("pointermove", (e) => {
        const active = drag.st;
        for (const st of livePanels) {
            const r = st.stageRect();
            st.hover = insideRect(r, e.clientX, e.clientY);
            if (st.kind === "stitch") continue;
            const next = st.hover ? localXY(st.stage, e.clientX, e.clientY) : null;
            const moved = !samePoint(st.cursor, next);
            st.cursor = next;
            if (st === active) continue;
            if (st.painting) {
                if (moved) safe(() => st.draw(), "brush cursor");
            } else if (st.hover) {
                safe(() => st.hoverCursor(e.clientX, e.clientY), "hover cursor");
            } else {
                st.stage.style.cursor = "";
            }
        }
        if (!active) return;
        e.preventDefault();
        e.stopPropagation();
        safe(() => active.dragMove(e), "dragMove");
        if (active.painting) safe(() => active.draw(), "brush cursor drag");
    }, true);
    const endDrag = (e) => {
        if (!drag.st) return;
        const st = drag.st;
        const kind = drag.kind;
        drag.st = null;
        drag.kind = "";
        drag.target = "";
        drag.rot = null;
        safe(() => st.dragEnd(kind, e), "dragEnd");
    };
    document.addEventListener("pointerup", endDrag, true);
    document.addEventListener("pointercancel", endDrag, true);
    document.addEventListener("wheel", (e) => {
        if (thumbDialog) return;
        for (const st of livePanels) {
            if (insideRect(st.stageRect(), e.clientX, e.clientY)) {
                e.preventDefault();
                e.stopPropagation();
                e.stopImmediatePropagation();
                safe(() => st.wheel(e), "wheel");
                return;
            }
        }
    }, { capture: true, passive: false });
    document.addEventListener("keydown", (e) => {
        if (thumbDialog) return;
        if (helpEl && helpEl.classList.contains("agi-open")) {
            if (e.key === "Escape") {
                e.preventDefault();
                closeHelp();
            }
            return;
        }
        const tag = (e.target && e.target.tagName) || "";
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        // Space is a momentary pan modifier: it must not reach the graph canvas.
        // Space — временный модификатор перемещения: он не должен уходить в граф.
        if (e.code === "Space" || e.key === " ") {
            let taken = false;
            for (const st of livePanels) {
                if (!st.hover || st.kind === "stitch") continue;
                st.spaceDown = true;
                st.setCursorStyle();
                st.updateInfo();
                taken = true;
            }
            if (taken) {
                e.preventDefault();
                e.stopPropagation();
                return;
            }
        }
        for (const st of livePanels) {
            if (st.hover && st.key(e)) {
                e.preventDefault();
                e.stopPropagation();
                return;
            }
        }
    }, true);
    const releaseSpace = () => {
        for (const st of livePanels) {
            if (!st.spaceDown) continue;
            st.spaceDown = false;
            st.setCursorStyle();
            st.updateInfo();
        }
    };
    document.addEventListener("keyup", (e) => {
        if (e.code === "Space" || e.key === " ") releaseSpace();
    }, true);
    window.addEventListener("blur", releaseSpace);
    document.addEventListener("dragover", onCanvasDragOver, true);
    document.addEventListener("dragleave", onCanvasDragLeave, true);
    document.addEventListener("drop", onCanvasDrop, true);
}

function isOurNode(node) {
    return !!node && !!node._agi
        && (node.comfyClass === CROP_CLASS || node.comfyClass === OUTPAINT_CLASS);
}

function nodeAtPointer(e) {
    const canvas = app.canvas;
    if (!canvas || !app.graph || typeof canvas.convertEventToCanvasOffset !== "function") return null;
    const off = canvas.convertEventToCanvasOffset(e);
    const nodes = app.graph._nodes || [];
    for (let i = nodes.length - 1; i >= 0; i--) {
        const node = nodes[i];
        if (!isOurNode(node)) continue;
        if (off[0] >= node.pos[0] && off[0] <= node.pos[0] + node.size[0]
            && off[1] >= node.pos[1] && off[1] <= node.pos[1] + node.size[1]) return node;
    }
    return null;
}

function clearDropHover(except) {
    const nodes = (app.graph && app.graph._nodes) || [];
    for (const node of nodes) {
        if (!isOurNode(node) || node === except || !node._agi.dropHover) continue;
        node._agi.dropHover = false;
        node.setDirtyCanvas(true, false);
    }
}

function isGraphEvent(e) {
    return !!(app.canvas && app.canvas.canvas && e.target === app.canvas.canvas);
}

function onCanvasDragOver(e) {
    if (thumbDialog || !isGraphEvent(e)) return;
    const node = nodeAtPointer(e);
    clearDropHover(node);
    if (!node) return;
    e.preventDefault();
    e.stopPropagation();
    if (!node._agi.dropHover) {
        node._agi.dropHover = true;
        node.setDirtyCanvas(true, false);
    }
}

function onCanvasDragLeave(e) {
    if (!isGraphEvent(e)) return;
    clearDropHover(null);
}

function onCanvasDrop(e) {
    if (thumbDialog || !isGraphEvent(e)) return;
    const node = nodeAtPointer(e);
    clearDropHover(null);
    if (!node) return;
    const data = readTransfer(e.dataTransfer);
    e.preventDefault();
    e.stopPropagation();
    e.stopImmediatePropagation();
    applyTransfer(node, data);
}

function tick() {
    tickPhase = (tickPhase + 1) % 2;
    for (const st of controllers) {
        safe(() => st.applyVisibility(), "visibility");
        safe(() => st.applySteps(), "steps");
        safe(() => st.checkSignature(), "signature");
        safe(() => st.guardSize(), "size guard");
        safe(() => st.applyLayout(), "layout");
        safe(() => syncHeaderHelp(st), "header help");
        if (tickPhase === 0) safe(() => st.poll(), "poll");
    }
}

function startTick() {
    if (tickTimer) return;
    tickTimer = window.setInterval(() => safe(tick, "tick"), 500);
}

// ==============================================================================
// NODE PANEL / ПАНЕЛЬ НОДЫ
// ==============================================================================
function attach(node, kind) {
    const st = {
        node, kind, hover: false, waiting: false, dragOver: false, dropHover: false, flashMsg: null,
        img: null, rawImg: null, rawW: 0, rawH: 0, orientCanvas: null, orientKey: "",
        maskImg: null, before: null, after: null, cursor: null,
        imgW: 0, imgH: 0, maskBox: null, maskSrc: "none", boxKey: "",
        serverOrient: { a: 0, f: "none" }, strokeOrient: null,
        alphaCanvas: null, alphaKey: "", mA: null, mB: null,
        rect: { x: 0, y: 0, w: 0, h: 0 }, marquee: null,
        view: { zoom: 1, px: 0, py: 0 }, disp: null, wipe: 0.5,
        overlay: kind !== "outpaint", collapsed: false, ready: false, stamp: 0,
        painting: false, erase: false, brush: 0.035, soft: 0.35, strokes: [],
        panMode: false, spaceDown: false, panBtn: null,
        maskCanvas: null, maskDirty: true, maskVersion: 0, stroke: null,
        tintCanvas: null, tintKey: "", dirtyPaint: false, sentSig: "",
        vals: values(node), lastSig: "", lastSrcKey: "", loadSeq: 0, pathSeq: 0, pathTimer: null,
        lastImageName: String(values(node).image_name || ""),
        lastDropAt: 0, layoutBusy: false,
        uploadBtn: null, headerBtn: null, headerTryAt: 0,
        panelH: MIN_PANEL_H, baseHeight: 0,
        lastClassicDraw: 0, timers: [], ro: null, dw: null,
        ratioChips: [], snapChips: [], anchorChips: [], swatches: [],
    };
    node._agi = st;
    node.properties = node.properties || {};

    const panel = document.createElement("div");
    panel.className = "agi-panel";
    st.panel = panel;

    const mkRow = (cls) => {
        const b = document.createElement("div");
        b.className = cls;
        return b;
    };
    const mkBtn = (row, label, cls, title) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "agi-btn" + (cls ? " " + cls : "");
        b.textContent = label;
        b.title = title;
        row.appendChild(b);
        return b;
    };

    function mkTrack(parent, cap, get, set, title, fmt) {
        const t = document.createElement("div");
        t.className = "agi-track";
        t.tabIndex = 0;
        t.title = title;
        t.setAttribute("role", "slider");
        const rail = document.createElement("div");
        rail.className = "agi-rail";
        const fill = document.createElement("div");
        fill.className = "agi-fill";
        const thumb = document.createElement("div");
        thumb.className = "agi-thumb";
        const label = document.createElement("div");
        label.className = "agi-cap";
        label.textContent = cap;
        t.append(rail, fill, thumb, label);
        parent.appendChild(t);
        const track = { el: t, fill, thumb, get, set, label, cap, fmt };
        t.addEventListener("pointerdown", (e) => {
            e.preventDefault();
            e.stopPropagation();
            drag.st = st;
            drag.kind = "slider";
            st.sliderTrack = track;
            st.sliderMove(e.clientX);
        });
        t.addEventListener("keydown", (e) => {
            const step = e.shiftKey ? 0.1 : 0.02;
            if (e.key === "ArrowLeft") { set(clamp(get() - step, 0, 1)); e.preventDefault(); }
            if (e.key === "ArrowRight") { set(clamp(get() + step, 0, 1)); e.preventDefault(); }
            st.syncTracks();
            st.draw();
        });
        return track;
    }

    const bar = mkRow("agi-bar");
    const spoiler = document.createElement("div");
    spoiler.className = "agi-spoiler";
    spoiler.title = "Collapse / expand the panel.\n---\nСвернуть / развернуть панель.";
    spoiler.appendChild(document.createElement("i"));
    bar.appendChild(spoiler);

    let bPaint = null, bThumbs = null, bUp = null, bFit = null, bFrame = null;
    let bReset = null, bMask = null, bPause = null, bGo = null, bWipe = null;
    let bErase = null, bUndo = null, bClear = null;
    let trackSize = null, trackSoft = null;
    const paintBar = mkRow("agi-bar agi-paint");
    const ratioRow = mkRow("agi-chips");
    const snapRow = mkRow("agi-chips");
    const anchorRow = mkRow("agi-anchors");
    const palRow = mkRow("agi-pal");

    const HIGHLIGHT_TIP = "Highlight the mask INSIDE the picture (M). The new canvas margins are never "
        + "covered; while the brush is active the highlight turns on by itself."
        + (kind === "outpaint" ? " Off by default here." : " On by default here.")
        + "\n---\nПодсветка маски ВНУТРИ картинки (M). Новые поля холста не закрываются; на время "
        + "работы кисти подсветка включается сама."
        + (kind === "outpaint" ? " Здесь по умолчанию выключена." : " Здесь по умолчанию включена.");

    const ROT_TIP = "Wheel: zoom to cursor · Space+drag or ✋: move the view · double click: reset\n---\n"
        + "Колесо: зум к курсору · Space+драг или ✋: двигать вид · двойной клик: сброс";

    if (kind !== "stitch") {
        bPaint = mkBtn(bar, "🖌", "agi-icon",
            "Paint the mask (B). Left button paints, right button or Alt erases. "
            + "Press Queue to apply.\n---\n"
            + "Рисовать маску (B). Левая кнопка рисует, правая или Alt стирает. "
            + "Нажмите Queue, чтобы применить.");
        bThumbs = mkBtn(bar, "🖼", "agi-icon",
            "Thumbnail picker: input / output, search, subfolders.\n---\n"
            + "Окно эскизов: input / output, поиск, подпапки.");
        bUp = mkBtn(bar, "📁", "agi-icon",
            "Load an image into this node's picker, or into a connected Load Image.\n---\n"
            + "Загрузить изображение в выбор этой ноды или в подключённый Load Image.");
        if (kind === "crop") {
            bFit = mkBtn(bar, "⤢", "agi-icon",
                "Region mode: build the frame from the mask bounds (F).\n---\n"
                + "Режим обрезки: построить рамку по границам маски (F).");
            bFrame = mkBtn(bar, "⛶", "agi-icon",
                "Region mode: build the frame from the current cut-out (G).\n---\n"
                + "Режим обрезки: построить рамку по текущему кадру обрезки (G).");
            bReset = mkBtn(bar, "↺", "agi-icon",
                "Reset rotation, flip and the frame (R).\n---\n"
                + "Сбросить поворот, отражение и рамку (R).");
        } else {
            bFit = mkBtn(bar, "⤢", "agi-icon",
                "Fit the canvas to the picture: clear all margins and typed sizes (F).\n---\n"
                + "Подогнать холст под картинку: убрать все поля и заданные размеры (F).");
        }
        bMask = mkBtn(bar, "◐", "agi-icon", HIGHLIGHT_TIP);
        st.panBtn = mkBtn(bar, "✋", "agi-icon",
            "Move the view: drag with the left button, wheel zooms to the cursor, "
            + "double click resets. Space+drag does the same without this button.\n---\n"
            + "Двигать вид: тяните левой кнопкой, колесо — зум к курсору, двойной клик — сброс. "
            + "Space+драг делает то же самое без этой кнопки.");
        st.panBtn.addEventListener("click", () => {
            st.panMode = !st.panMode;
            st.setCursorStyle();
            st.updateInfo();
        });
        if (kind === "crop") {
            bPause = mkBtn(bar, "⏸", "agi-icon",
                "Stop again on the next run.\n---\nСнова остановиться на следующем запуске.");
            bGo = mkBtn(bar, "▶", "agi-go agi-icon",
                "Continue the graph.\n---\nПродолжить выполнение графа.");
        }

        bErase = mkBtn(paintBar, "🖌", "agi-icon", "Brush / eraser.\n---\nКисть / ластик.");
        trackSize = mkTrack(paintBar, "SIZE", () => st.brush / 0.2, (v) => {
            st.brush = clamp(v * 0.2, 0.002, 0.2);
        }, "Brush size: [ and ], or wheel with Alt.\n---\nРазмер кисти: [ и ], либо колесо с Alt.",
            (p) => "SIZE " + (p * 20).toFixed(1) + "%");
        trackSoft = mkTrack(paintBar, "SOFT", () => st.soft, (v) => {
            st.soft = clamp(v, 0, 1);
        }, "Edge softness: 0% hard edge, 100% airbrush.\n---\n"
            + "Мягкость края: 0% — жёсткий край, 100% — аэрограф.",
            (p) => "SOFT " + Math.round(p * 100) + "%");
        bUndo = mkBtn(paintBar, "↶", "agi-icon",
            "Undo the last stroke (Ctrl+Z).\n---\nОтменить последний штрих (Ctrl+Z).");
        bClear = mkBtn(paintBar, "🗑", "agi-icon",
            "Clear the painted mask.\n---\nОчистить нарисованную маску.");

        for (const name of RATIO_CHIPS) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "agi-chip";
            b.textContent = name;
            b.title = "Pad the canvas to this aspect ratio.\n---\n"
                + "Дополнить холст до этого соотношения сторон.";
            b.addEventListener("click", () => {
                setWidget(node, "fit_ratio", name);
                st.vals = values(node);
                st.flash(name === "off" ? "Пропорции отключены" : "Пропорции: " + name);
                st.updateInfo();
                st.draw();
            });
            ratioRow.appendChild(b);
            st.ratioChips.push([name, b]);
        }
        for (const [name, ru, title] of SNAP_CHIPS) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "agi-chip";
            b.textContent = name;
            b.title = title;
            b.addEventListener("click", () => st.snap(name, ru));
            snapRow.appendChild(b);
            st.snapChips.push([name, b]);
        }
        if (kind === "outpaint") {
            for (const [name, glyph, title] of ANCHOR_CHIPS) {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "agi-chip agi-glyph";
                b.textContent = glyph;
                b.title = title;
                b.addEventListener("click", () => st.setAnchor(name));
                anchorRow.appendChild(b);
                st.anchorChips.push([name, b]);
            }
        }
        for (const hex of PALETTE) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "agi-sw";
            b.style.background = hex;
            b.title = hex + "\n---\nЦвет заливки новых полей.";
            b.addEventListener("click", () => {
                setWidget(node, "fill_mode", "color");
                setWidget(node, "fill_color", hex);
                st.vals = values(node);
                st.flash("Заливка " + hex);
                st.updateInfo();
                st.draw();
            });
            palRow.appendChild(b);
            st.swatches.push([hex, b]);
        }
    } else {
        bWipe = mkBtn(bar, "◧", "agi-icon",
            "Reset the comparison divider.\n---\nСбросить разделитель сравнения.");
    }
    const bHelp = mkBtn(bar, "?", "agi-help",
        "Open the full guide (EN + RU).\n---\nОткрыть подробное руководство (EN + RU).");

    st.tracks = [trackSize, trackSoft].filter(Boolean);
    st.syncTracks = () => {
        for (const t of st.tracks) {
            const p = clamp(t.get(), 0, 1);
            const span = Math.max(1, (t.el.clientWidth || 40) - 8);
            t.fill.style.width = (p * span).toFixed(1) + "px";
            t.thumb.style.left = (4 + p * span).toFixed(1) + "px";
            t.el.setAttribute("aria-valuenow", String(Math.round(p * 100)));
            if (t.label) t.label.textContent = t.fmt ? t.fmt(p) : t.cap;
        }
    };
    st.sliderMove = (clientX) => {
        const t = st.sliderTrack;
        if (!t) return;
        const p = localXY(t.el, clientX, 0);
        if (!p) return;
        const span = Math.max(1, (t.el.clientWidth || 40) - 8);
        t.set(clamp((p.x - 4) / span, 0, 1));
        st.syncTracks();
        st.draw();
    };

    const stage = document.createElement("div");
    stage.className = "agi-stage";
    if (kind !== "stitch") stage.title = ROT_TIP;
    st.stage = stage;
    const cv = document.createElement("canvas");
    const empty = document.createElement("div");
    empty.className = "agi-empty";
    const drop = document.createElement("div");
    drop.className = "agi-drop";
    drop.textContent = "📥 ОТПУСТИТЕ ФАЙЛ";
    stage.append(cv, empty, drop);
    const status = document.createElement("div");
    status.className = "agi-status";
    const sizeLine = document.createElement("div");
    sizeLine.className = "agi-size";
    panel.append(bar, paintBar, ratioRow, snapRow, anchorRow, palRow, stage, status, sizeLine);
    st.status = status;
    st.sizeLine = sizeLine;
    st.empty = empty;
    const ctx = cv.getContext("2d");

    panel.addEventListener("pointerdown", (e) => e.stopPropagation());
    panel.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (st.painting) return;
        const canvas = app.canvas;
        if (!canvas || typeof canvas.processContextMenu !== "function") return;
        const offset = canvas.convertEventToCanvasOffset
            ? canvas.convertEventToCanvasOffset(e)
            : [e.clientX, e.clientY];
        canvas.processContextMenu(node, e, offset);
    });

    st.stageRect = () => (st.collapsed ? null : stage.getBoundingClientRect());
    st.local = (clientX, clientY) => localXY(stage, clientX, clientY);
    st.grid = () => Math.max(1, parseInt(st.vals.multiple_of, 10) || 8);
    st.isCanvas = () => kind === "outpaint" || String(st.vals.crop_scope || "region") === "canvas";
    st.canvasActive = () => st.isCanvas() && (kind === "outpaint" || !!st.vals.outpaint);
    st.angleNow = () => angNorm(resolveAngle(st.vals));
    st.flipNow = () => String(st.vals.flip_mode || "none");
    st.orientNow = () => ({ a: st.angleNow(), f: st.flipNow(), ow: st.imgW, oh: st.imgH });

    st.isVueMode = () => {
        if (st.lastClassicDraw > 0 && Date.now() - st.lastClassicDraw < 1500) return false;
        if (app.ui && app.ui.settings && typeof app.ui.settings.getSettingValue === "function") {
            try {
                const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
                if (typeof v === "boolean") return v;
            } catch (e) {
                console.debug("[AGSoft Inpaint] vue setting unavailable:", e);
            }
        }
        return !!(panel.parentElement && panel.closest("[data-testid], .lg-node, .graph-node"));
    };

    const origCompute = node.computeSize;
    const origComputeSize = origCompute
        ? function (...args) { return origCompute.apply(node, args); }
        : null;

    st.measureBase = () => {
        const saved = st.panelH;
        st.panelH = MIN_PANEL_H;
        const s = origComputeSize ? origComputeSize() : [node.size[0], node.size[1]];
        st.panelH = saved;
        st.baseHeight = Math.max(MIN_PANEL_H + 40, Number(s && s[1]) || 0);
        return st.baseHeight;
    };

    node.computeSize = function (...args) {
        const saved = st.panelH;
        st.panelH = MIN_PANEL_H;
        const s = origComputeSize ? origComputeSize.apply(this, args) : [this.size[0], this.size[1]];
        st.panelH = saved;
        if (Array.isArray(s)) {
            s[0] = Math.max(Number(s[0]) || 0, MIN_NODE_W);
            s[1] = Math.max(Number(s[1]) || 0, MIN_PANEL_H + 40);
        }
        return s;
    };

    st.syncVueBox = () => {
        let el = panel.parentElement;
        while (el && el !== document.body && el.children.length === 1) {
            el.style.display = "flex";
            el.style.flexDirection = "column";
            el.style.flex = "1 1 auto";
            el.style.height = "100%";
            el.style.minHeight = "0";
            el = el.parentElement;
        }
        if (el && el !== document.body) {
            el.style.flex = "1 1 auto";
            el.style.minHeight = "0";
        }
        panel.style.height = "100%";
        panel.style.minHeight = VUE_MIN_H + "px";
        panel.style.flex = "1 1 auto";
    };

    // The panel must never push its status lines outside the node: when the space
    // left is below the minimum, the node grows by the deficit instead.
    // Панель не выталкивает строки статуса за ноду: если места меньше минимума,
    // нода дорастает на недостающую величину.
    st.applyLayout = () => {
        if (node.flags && node.flags.collapsed) return;
        if (st.isVueMode()) {
            st.syncVueBox();
            st.syncTracks();
            return;
        }
        if (!st.baseHeight) st.measureBase();
        const top = (st.dw && typeof st.dw.last_y === "number" && st.dw.last_y > 0)
            ? st.dw.last_y
            : Math.max(0, st.baseHeight - MIN_PANEL_H);
        const floor = st.collapsed ? BAR_H + PAD * 2 : MIN_PANEL_H;
        let avail = Math.round(node.size[1] - top - BOTTOM_GAP);
        if (avail < floor && !st.layoutBusy) {
            const need = Math.round(top + floor + BOTTOM_GAP);
            if (need > node.size[1] + 1) {
                st.layoutBusy = true;
                safe(() => node.setSize([node.size[0], need]), "layout grow");
                st.layoutBusy = false;
                avail = floor;
            }
        }
        avail = clamp(avail, floor, MIN_PANEL_H + MAX_EXTRA);
        panel.style.minHeight = floor + "px";
        if (Math.abs(avail - st.panelH) > 1) {
            st.panelH = avail;
            panel.style.height = avail + "px";
            st.resizeCanvas();
            st.persistSize();
        }
        st.syncTracks();
    };

    st.persistSize = () => {
        node.properties.agsoft_node_size = [node.size[0], node.size[1]];
        node.properties.agsoft_panel_h = st.panelH;
    };

    st.guardSize = () => {
        if (st.isVueMode() || !st.baseHeight) return;
        const limit = st.baseHeight + MAX_EXTRA;
        if (node.size[1] > limit + 4) node.setSize([node.size[0], limit]);
    };

    st.ensureMinHeight = () => {
        if (st.isVueMode()) return;
        const base = st.measureBase();
        if (node.size[1] < base) node.setSize([node.size[0], base]);
        st.applyLayout();
    };

    st.initSize = (extra) => {
        if (st.isVueMode()) {
            st.syncVueBox();
            return;
        }
        const base = st.measureBase();
        const want = clamp(Math.max(node.size[1], base + extra), base, base + MAX_EXTRA);
        node.setSize([Math.max(node.size[0], MIN_NODE_W), want]);
        st.applyLayout();
        st.persistSize();
        node.setDirtyCanvas(true, true);
    };

    st.resizeCanvas = () => {
        const w = Math.max(1, stage.clientWidth || 300);
        const h = Math.max(1, stage.clientHeight || MIN_STAGE_H);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        let bw = Math.max(1, Math.round(w * dpr));
        let bh = Math.max(1, Math.round(h * dpr));
        const cap = Math.min(1, MAX_CANVAS_SIDE / Math.max(bw, bh));
        bw = Math.max(1, Math.round(bw * cap));
        bh = Math.max(1, Math.round(bh * cap));
        if (cv.width !== bw || cv.height !== bh) {
            cv.width = bw;
            cv.height = bh;
        }
        st.draw();
    };

    st.setImageSize = (w, h) => {
        const nw = Math.max(0, Math.round(num(w, 0)));
        const nh = Math.max(0, Math.round(num(h, 0)));
        if (!nw || !nh || (nw === st.imgW && nh === st.imgH)) return;
        st.imgW = nw;
        st.imgH = nh;
        st.boxKey = "";
        if (st.rect.w > 0) {
            const rw = clamp(st.rect.w, MIN_RECT, nw);
            const rh = clamp(st.rect.h, MIN_RECT, nh);
            st.rect = {
                x: clamp(st.rect.x, 0, nw - rw), y: clamp(st.rect.y, 0, nh - rh),
                w: rw, h: rh,
            };
            st.pushCoords();
        }
    };

    // Strokes are authored in one oriented space; when it changes they are moved
    // through the raw frame into the new space, so the mask turns with the photo.
    // Штрихи рисуются в одном ориентированном пространстве; при его смене они
    // переносятся через сырой кадр в новое, поэтому маска крутится вместе с фото.
    st.reprojectStrokes = () => {
        const cur = st.orientNow();
        if (!st.strokes.length) {
            st.strokeOrient = cur;
            return;
        }
        const so = st.strokeOrient;
        if (!so) {
            st.strokeOrient = cur;
            return;
        }
        if (so.a === cur.a && so.f === cur.f && so.ow === cur.ow && so.oh === cur.oh) return;
        const rw = st.rawW, rh = st.rawH;
        if (!rw || !rh || !so.ow || !so.oh || !cur.ow || !cur.oh) {
            st.strokeOrient = cur;
            return;
        }
        for (const s of st.strokes) {
            s.p = (s.p || []).map((p) => {
                const raw = unorientPoint(p[0] * so.ow, p[1] * so.oh,
                    so.ow, so.oh, rw, rh, so.a, so.f);
                const o = orientPoint(raw.x, raw.y, rw, rh, cur.ow, cur.oh, cur.a, cur.f);
                return [o.x / cur.ow, o.y / cur.oh];
            });
            s.r = num(s.r, 0.03) * so.ow / Math.max(1, cur.ow);
        }
        st.strokeOrient = cur;
        node.properties.agsoft_strokes = st.strokes;
        node.properties.agsoft_stroke_orient = cur;
        st.maskDirty = true;
        st.dirtyPaint = true;
        st.exportPaint();
    };

    // Oriented working canvas: the server now sends the RAW frame, so the rotation
    // is applied exactly once and an angle of 0 always shows a straight picture.
    // Ориентированный рабочий холст: сервер теперь отдаёт СЫРОЙ кадр, поэтому
    // поворот применяется ровно один раз, а угол 0 всегда даёт ровную картинку.
    st.applyOrientation = () => {
        const im = st.rawImg;
        if (!im || !st.rawW || !st.rawH) {
            st.img = null;
            st.orientKey = "";
            st.updateInfo();
            st.draw();
            return;
        }
        const a = st.angleNow();
        const flip = st.flipNow();
        const dims = rotateDims(st.rawW, st.rawH, a);
        st.orientKey = a + "|" + flip + "|" + st.rawW + "x" + st.rawH;
        const work = Math.min(1, PREVIEW_WORK / Math.max(dims.w, dims.h));
        const cw = Math.max(1, Math.round(dims.w * work));
        const ch = Math.max(1, Math.round(dims.h * work));
        if (!st.orientCanvas) st.orientCanvas = document.createElement("canvas");
        const c = st.orientCanvas;
        if (c.width !== cw) c.width = cw;
        if (c.height !== ch) c.height = ch;
        const g = c.getContext("2d");
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.clearRect(0, 0, cw, ch);
        g.imageSmoothingEnabled = a % 90 !== 0;
        g.imageSmoothingQuality = "high";
        const [fx, fy] = flipSign(flip);
        const sw = st.rawW * work;
        const sh = st.rawH * work;
        g.save();
        g.translate(cw / 2, ch / 2);
        g.scale(fx, fy);
        g.rotate(-a * Math.PI / 180);
        g.drawImage(im, -sw / 2, -sh / 2, sw, sh);
        g.restore();
        st.img = c;
        st.setImageSize(dims.w, dims.h);
        st.reprojectStrokes();
        st.maskDirty = true;
        st.boxKey = "";
        st.tintKey = "";
        st.alphaKey = "";
        st.refreshMaskBox(true);
        st.updateInfo();
        st.applyLayout();
        st.resizeCanvas();
    };

    st.maskRaster = () => {
        if (!st.imgW || !st.imgH) return null;
        const scale = Math.min(1, PAINT_RES / Math.max(st.imgW, st.imgH));
        const w = Math.max(1, Math.round(st.imgW * scale));
        const h = Math.max(1, Math.round(st.imgH * scale));
        if (!st.maskCanvas) st.maskCanvas = document.createElement("canvas");
        const c = st.maskCanvas;
        if (!st.maskDirty && c.width === w && c.height === h) return c;
        if (c.width !== w) c.width = w;
        if (c.height !== h) c.height = h;
        const g = c.getContext("2d");
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.globalCompositeOperation = "source-over";
        g.globalAlpha = 1;
        g.clearRect(0, 0, w, h);
        for (const s of st.strokes) compositeStroke(c, s, w, h);
        st.maskDirty = false;
        st.maskVersion++;
        return c;
    };

    st.pool = (name, w, h) => {
        if (!st[name]) st[name] = document.createElement("canvas");
        const c = st[name];
        if (c.width !== w) c.width = w;
        if (c.height !== h) c.height = h;
        const g = c.getContext("2d", { willReadFrequently: true });
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.globalCompositeOperation = "source-over";
        g.globalAlpha = 1;
        g.clearRect(0, 0, w, h);
        return [c, g];
    };

    // One mask layer in ALPHA: painted strokes already are, the server PNG carries
    // the value in RED and is re-projected when its orientation differs.
    // Один слой маски в ALPHA: штрихи уже такие, серверный PNG держит значение в
    // RED и перепроецируется, если его ориентация отличается.
    st.maskLayer = () => {
        if (st.strokes.length) return st.maskRaster();
        // Only a socket mask may stand in for absent strokes. A server PNG marked
        // "painted" is the brush artifact of the PREVIOUS run, so falling back to
        // it would redraw the mask the user has just cleared.
        // Заменять отсутствующие штрихи может только маска входа. Серверный PNG с
        // пометкой painted — артефакт кисти ПРОШЛОГО прогона, поэтому откат к нему
        // рисовал бы маску, которую пользователь только что очистил.
        if (st.maskSrc !== "input") return null;
        const src = st.maskImg;
        if (!src || !st.imgW || !st.imgH) return null;
        const so = st.serverOrient;
        const a = st.angleNow(), f = st.flipNow();
        const key = [src.src, so.a, so.f, a, f, st.rawW, st.rawH, st.imgW, st.imgH].join("|");
        if (st.alphaKey === key && st.alphaCanvas) return st.alphaCanvas;
        const mw = src.naturalWidth, mh = src.naturalHeight;
        if (!mw || !mh) return null;
        let work = src;
        let ww = mw, wh = mh;
        if ((so.a !== a || so.f !== f) && st.rawW && st.rawH) {
            const k = Math.min(1, PREVIEW_WORK / Math.max(st.rawW, st.rawH));
            const rw = Math.max(1, Math.round(st.rawW * k));
            const rh = Math.max(1, Math.round(st.rawH * k));
            const [cA, gA] = st.pool("mA", rw, rh);
            const [sfx, sfy] = flipSign(so.f);
            gA.imageSmoothingEnabled = so.a % 90 !== 0;
            gA.save();
            gA.translate(rw / 2, rh / 2);
            gA.rotate(so.a * Math.PI / 180);
            gA.scale(sfx, sfy);
            gA.drawImage(src, -mw / 2, -mh / 2, mw, mh);
            gA.restore();
            const k2 = Math.min(1, PREVIEW_WORK / Math.max(st.imgW, st.imgH));
            const ow = Math.max(1, Math.round(st.imgW * k2));
            const oh = Math.max(1, Math.round(st.imgH * k2));
            const [cB, gB] = st.pool("mB", ow, oh);
            const [fx, fy] = flipSign(f);
            gB.imageSmoothingEnabled = a % 90 !== 0;
            gB.save();
            gB.translate(ow / 2, oh / 2);
            gB.scale(fx, fy);
            gB.rotate(-a * Math.PI / 180);
            gB.drawImage(cA, -rw / 2, -rh / 2, rw, rh);
            gB.restore();
            work = cB;
            ww = ow;
            wh = oh;
        }
        if (!st.alphaCanvas) st.alphaCanvas = document.createElement("canvas");
        const out = st.alphaCanvas;
        if (out.width !== ww) out.width = ww;
        if (out.height !== wh) out.height = wh;
        const g = out.getContext("2d", { willReadFrequently: true });
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.globalCompositeOperation = "source-over";
        g.clearRect(0, 0, ww, wh);
        g.drawImage(work, 0, 0, ww, wh);
        const data = g.getImageData(0, 0, ww, wh);
        const px = data.data;
        for (let i = 0; i < px.length; i += 4) {
            const v = px[i];
            px[i] = 255;
            px[i + 1] = 255;
            px[i + 2] = 255;
            px[i + 3] = v;
        }
        g.putImageData(data, 0, 0);
        st.alphaKey = key;
        return out;
    };

    st.refreshMaskBox = (force) => {
        if (!st.imgW || !st.imgH) return;
        const usePaint = st.strokes.length > 0;
        const src = st.maskLayer();
        if (!src) {
            st.maskBox = null;
            return;
        }
        const key = usePaint ? ("p" + st.maskVersion) : ("a" + st.alphaKey);
        if (!force && key === st.boxKey) return;
        st.boxKey = key;
        const w = src.width || src.naturalWidth;
        const h = src.height || src.naturalHeight;
        const probe = document.createElement("canvas");
        probe.width = w;
        probe.height = h;
        const g = probe.getContext("2d", { willReadFrequently: true });
        g.drawImage(src, 0, 0);
        const data = g.getImageData(0, 0, w, h).data;
        let minX = w, minY = h, maxX = -1, maxY = -1;
        for (let y = 0; y < h; y += 2) {
            const row = y * w;
            for (let x = 0; x < w; x += 2) {
                if (data[(row + x) * 4 + 3] > 8) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }
        if (maxX < 0) {
            st.maskBox = null;
            return;
        }
        const kx = st.imgW / w, ky = st.imgH / h;
        st.maskBox = [
            clamp(Math.floor(minY * ky), 0, st.imgH),
            clamp(Math.floor(minX * kx), 0, st.imgW),
            clamp(Math.ceil((maxY + 2) * ky), 0, st.imgH),
            clamp(Math.ceil((maxX + 2) * kx), 0, st.imgW),
        ];
    };

    st.margins = () => {
        const v = st.vals;
        const m = st.grid();
        const on = kind === "outpaint" || !!v.outpaint;
        const q = (x) => (on ? clamp(snapTo(num(x, 0), m), 0, MAX_MARGIN) : 0);
        let el = q(v.extend_left), er = q(v.extend_right);
        let et = q(v.extend_top), eb = q(v.extend_bottom);
        if (kind === "outpaint") {
            const cwv = Math.round(num(v.canvas_width, 0));
            const chv = Math.round(num(v.canvas_height, 0));
            const anchor = String(v.anchor || "center");
            if (cwv > 0) {
                const want = Math.max(st.imgW, Math.min(cwv, MAX_CANVAS_TARGET));
                const s = splitAnchor(want - st.imgW, anchor, "x");
                el = s[0];
                er = s[1];
            }
            if (chv > 0) {
                const want = Math.max(st.imgH, Math.min(chv, MAX_CANVAS_TARGET));
                const s = splitAnchor(want - st.imgH, anchor, "y");
                et = s[0];
                eb = s[1];
            }
        }
        return { el, er, et, eb };
    };

    st.plan = () => {
        const v = st.vals;
        const W = st.imgW, H = st.imgH;
        if (!W || !H) return null;
        const mult = st.grid();
        const m = st.margins();
        const rp = ratioPad(W + m.el + m.er, H + m.et + m.eb,
            (kind === "outpaint" || v.outpaint) ? v.fit_ratio : "off");
        const cw = rp.cw, ch = rp.ch;
        const ox = m.el + rp.ax, oy = m.et + rp.ay;
        const canvasScope = st.isCanvas();
        let aw, ah, nx, ny;
        if (canvasScope) {
            aw = Math.min(alignDown(cw, mult), cw);
            ah = Math.min(alignDown(ch, mult), ch);
            nx = Math.floor((cw - aw) / 2);
            ny = Math.floor((ch - ah) / 2);
        } else {
            const mode = String(v.region_mode || "mask");
            let base = null;
            if (mode === "frame") {
                base = st.rect.w > 0
                    ? [st.rect.y, st.rect.x, st.rect.y + st.rect.h, st.rect.x + st.rect.w]
                    : [0, 0, H, W];
            } else {
                base = st.maskBox;
            }
            let y1, x1, y2, x2;
            if (!base) {
                y1 = oy; x1 = ox; y2 = oy + H; x2 = ox + W;
            } else {
                const pad = num(v.padding, 0);
                const cf = num(v.context_expand, 1);
                const gw = iround((base[3] - base[1]) * (cf - 1) / 2);
                const gh = iround((base[2] - base[0]) * (cf - 1) / 2);
                y1 = base[0] - pad - gh + oy;
                x1 = base[1] - pad - gw + ox;
                y2 = base[2] + pad + gh + oy;
                x2 = base[3] + pad + gw + ox;
            }
            const extendedNow = !!(m.el || m.er || m.et || m.eb || rp.ax || rp.ay);
            if (v.stay_in_image && !extendedNow) {
                y1 = Math.max(oy, y1); x1 = Math.max(ox, x1);
                y2 = Math.min(oy + H, y2); x2 = Math.min(ox + W, x2);
            }
            y1 = Math.max(0, y1); x1 = Math.max(0, x1);
            y2 = Math.min(ch, y2); x2 = Math.min(cw, x2);
            const square = !!v.force_square;
            aw = alignUp(Math.max(1, x2 - x1), mult);
            ah = alignUp(Math.max(1, y2 - y1), mult);
            if (square) { aw = Math.max(aw, ah); ah = aw; }
            const lw = mult > 1 ? Math.max(mult, Math.floor(cw / mult) * mult) : cw;
            const lh = mult > 1 ? Math.max(mult, Math.floor(ch / mult) * mult) : ch;
            aw = Math.min(aw, lw); ah = Math.min(ah, lh);
            if (square) { aw = Math.min(aw, ah); ah = aw; }
            const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
            nx = clamp(iround(cx - aw / 2), 0, Math.max(0, cw - aw));
            ny = clamp(iround(cy - ah / 2), 0, Math.max(0, ch - ah));
        }
        const squareModel = !canvasScope && !!v.force_square;
        const ms = modelSize(aw, ah, mult, v, squareModel);
        return {
            cw, ch, ox, oy, box: [ny, nx, ny + ah, nx + aw], aw, ah, mw: ms[0], mh: ms[1],
            extended: !!(m.el || m.er || m.et || m.eb || rp.ax || rp.ay),
            canvasScope, mult,
            grow: [ox, cw - W - ox, oy, ch - H - oy],
        };
    };

    // The canvas always contains the whole picture: margins may only grow from 0,
    // so a handle can shrink a margin to zero but never crop into the image.
    // Холст всегда содержит всю картинку: поля растут только от 0, поэтому ручка
    // может сжать поле до нуля, но не залезть внутрь изображения.
    st.setMargins = (el, er, et, eb) => {
        const m = st.grid();
        const q = (v) => clamp(snapTo(v, m), 0, MAX_MARGIN);
        setWidget(node, "extend_left", q(el));
        setWidget(node, "extend_right", q(er));
        setWidget(node, "extend_top", q(et));
        setWidget(node, "extend_bottom", q(eb));
        if (kind === "outpaint") {
            setWidget(node, "canvas_width", 0);
            setWidget(node, "canvas_height", 0);
        }
        st.vals = values(node);
        st.updateInfo();
        st.draw();
    };

    // Freeze what the user already sees into the margins BEFORE releasing the
    // ratio / typed size, otherwise the canvas collapses and the frame jumps.
    // Фиксируем уже видимое в отступах ДО снятия пропорции / заданного размера,
    // иначе холст схлопывается и рамка прыгает.
    st.freezeGeometry = () => {
        const p = st.plan();
        if (!p) return null;
        const m = st.grid();
        const g = p.grow;
        const el = clamp(snapTo(g[0], m), 0, MAX_MARGIN);
        const er = clamp(snapTo(g[1], m), 0, MAX_MARGIN);
        const et = clamp(snapTo(g[2], m), 0, MAX_MARGIN);
        const eb = clamp(snapTo(g[3], m), 0, MAX_MARGIN);
        st.setMargins(el, er, et, eb);
        if (String(st.vals.fit_ratio || "off") !== "off") {
            setWidget(node, "fit_ratio", "off");
        }
        st.vals = values(node);
        return { el, er, et, eb };
    };

    st.snap = (name, ru) => {
        const box = st.freezeGeometry() || st.margins();
        const tx = box.el + box.er;
        const ty = box.et + box.eb;
        if (name === "center") st.setMargins(tx / 2, tx / 2, ty / 2, ty / 2);
        else if (name === "left") st.setMargins(0, tx, box.et, box.eb);
        else if (name === "right") st.setMargins(tx, 0, box.et, box.eb);
        else if (name === "top") st.setMargins(box.el, box.er, 0, ty);
        else if (name === "bottom") st.setMargins(box.el, box.er, ty, 0);
        else if (name === "fit W") st.setMargins(0, 0, box.et, box.eb);
        else if (name === "fit H") st.setMargins(box.el, box.er, 0, 0);
        st.flash("Привязка: " + (ru || name));
    };

    // An anchor only acts on a typed size; with sizes at 0 the chip seeds them
    // from the frozen canvas, so the ratio cannot pad a second time.
    // Якорь действует только на заданный размер; при нулях кнопка заполняет размеры
    // зафиксированным холстом, поэтому пропорция не добивает второй раз.
    st.setAnchor = (name) => {
        const hadW = num(st.vals.canvas_width, 0) > 0;
        const hadH = num(st.vals.canvas_height, 0) > 0;
        if (!hadW && !hadH) {
            const p0 = st.plan();
            st.freezeGeometry();
            setWidget(node, "anchor", name);
            if (p0) {
                setWidget(node, "canvas_width", p0.cw);
                setWidget(node, "canvas_height", p0.ch);
            }
        } else {
            setWidget(node, "anchor", name);
        }
        st.vals = values(node);
        const chip = ANCHOR_CHIPS.find((a) => a[0] === name);
        st.flash("Якорь: " + (chip
            ? String(chip[2]).split("---")[1].trim().replace("Якорь: ", "")
            : name));
        st.updateInfo();
        st.draw();
    };

    st.fitCanvas = () => {
        st.setMargins(0, 0, 0, 0);
        setWidget(node, "fit_ratio", "off");
        st.vals = values(node);
        st.updateInfo();
        st.draw();
        st.flash("Холст равен картинке");
    };

    st.setRotation = (a, note) => {
        setWidget(node, "rotation_preset", "none");
        setWidget(node, "angle_degrees", Math.round(angNorm(a)));
        st.vals = values(node);
        st.applyOrientation();
        if (note) st.flash(note);
    };

    st.tinted = (src, key) => {
        const w = src.width || src.naturalWidth;
        const h = src.height || src.naturalHeight;
        if (!st.tintCanvas) st.tintCanvas = document.createElement("canvas");
        const c = st.tintCanvas;
        if (st.tintKey === key && c.width === w && c.height === h) return c;
        if (c.width !== w) c.width = w;
        if (c.height !== h) c.height = h;
        const g = c.getContext("2d");
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.globalCompositeOperation = "source-over";
        g.clearRect(0, 0, w, h);
        g.drawImage(src, 0, 0);
        g.globalCompositeOperation = "source-in";
        g.fillStyle = "rgba(255,45,45,0.5)";
        g.fillRect(0, 0, w, h);
        g.globalCompositeOperation = "source-over";
        st.tintKey = key;
        return c;
    };

    st.setCursorStyle = () => {
        if (st.panMode || st.spaceDown) {
            stage.style.cursor = (drag.st === st && drag.kind === "pan") ? "grabbing" : "grab";
            return;
        }
        stage.style.cursor = (st.painting && st.cursor && st.disp) ? "none"
            : (st.painting ? "crosshair" : "");
    };

    st.hoverCursor = (clientX, clientY) => {
        if (st.panMode || st.spaceDown || st.painting) {
            st.setCursorStyle();
            return;
        }
        const hit = st.hitTest(clientX, clientY);
        stage.style.cursor = hit ? (CURSORS[hit.kind] || "crosshair") : "crosshair";
    };

    st.badge = (text, x, y, tone) => {
        ctx.font = "bold 11px system-ui";
        const w = ctx.measureText(text).width + 10;
        ctx.fillStyle = "rgba(10,14,18,0.78)";
        ctx.fillRect(x - w / 2, y - 9, w, 18);
        ctx.strokeStyle = tone;
        ctx.lineWidth = 1;
        ctx.strokeRect(x - w / 2, y - 9, w, 18);
        ctx.fillStyle = tone;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, x, y + 0.5);
        ctx.textAlign = "start";
        ctx.textBaseline = "alphabetic";
    };

    // The knob belongs to the frame being edited: canvas, cyan frame or picture.
    // Ручка принадлежит редактируемой рамке: холст, голубая рамка или картинка.
    st.rotRect = () => {
        const d = st.disp;
        if (!d || !d.plan) return null;
        const p = d.plan;
        if (p.canvasScope && st.canvasActive()) {
            return { x: d.dx, y: d.dy, w: p.cw * d.scale, h: p.ch * d.scale };
        }
        if (String(st.vals.region_mode || "mask") === "frame" && st.rect.w > 0) {
            return {
                x: d.dx + (st.rect.x + p.ox) * d.scale,
                y: d.dy + (st.rect.y + p.oy) * d.scale,
                w: st.rect.w * d.scale,
                h: st.rect.h * d.scale,
            };
        }
        return {
            x: d.dx + p.ox * d.scale,
            y: d.dy + p.oy * d.scale,
            w: st.imgW * d.scale,
            h: st.imgH * d.scale,
        };
    };

    // Three quarters across the top edge sits midway between the middle and the
    // corner handle, so the knob covers neither and steals neither hit.
    // Три четверти верхней грани — середина между средним и угловым хэндлом,
    // поэтому ручка их не перекрывает и не перехватывает.
    st.rotHandle = () => {
        const d = st.disp;
        const r = st.rotRect();
        if (!d || !d.plan || !r || !st.imgW || !st.imgH) return null;
        const p = d.plan;
        const cx = d.dx + (p.ox + st.imgW / 2) * d.scale;
        const cy = d.dy + (p.oy + st.imgH / 2) * d.scale;
        const gapMid = r.w * Math.abs(ROT_POS - 0.5);
        const gapEnd = r.w * Math.min(ROT_POS, 1 - ROT_POS);
        let x = r.x + r.w * ROT_POS;
        let off = ROT_OFF;
        // A narrow frame gives no horizontal clearance: lift the knob instead.
        // Узкая рамка не даёт зазора по горизонтали — поднимаем ручку выше.
        if (Math.min(gapMid, gapEnd) < ROT_GAP) {
            x = r.x + Math.min(ROT_GAP, r.w / 2);
            off = ROT_OFF + 22;
        }
        const stageW = Math.max(1, st.stage.clientWidth || 300);
        x = clamp(x, 12, Math.max(12, stageW - 12));
        return { x, y: Math.max(11, r.y - off), cx, cy, topY: r.y };
    };

    st.drawRotHandle = () => {
        const h = st.rotHandle();
        if (!h) return;
        const active = drag.st === st && drag.kind === "rotate";
        ctx.save();
        ctx.strokeStyle = active ? "#ffd166" : "#7fd4ff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(h.x, h.topY);
        ctx.lineTo(h.x, h.y);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(h.x, h.y, 7, 0, TAU);
        ctx.fillStyle = active ? "#ffd166" : "#31506e";
        ctx.fill();
        ctx.strokeStyle = active ? "#ffffff" : "#7fd4ff";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(h.x, h.y, 3.4, -0.4, Math.PI * 1.25);
        ctx.strokeStyle = active ? "#2b2b2b" : "#e8f2ff";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
        if (active) {
            const stageW = Math.max(1, st.stage.clientWidth || 300);
            const text = st.angleNow() + "°";
            ctx.font = "bold 11px system-ui";
            const half = (ctx.measureText(text).width + 10) / 2;
            const left = h.x - half - 14;
            const bx = left - half >= 4 ? left : h.x + half + 14;
            st.badge(text, clamp(bx, half + 4, Math.max(half + 4, stageW - half - 4)),
                h.y, "#ffd166");
        }
    };

    st.draw = () => {
        if (!ctx || !cv.width || !cv.height) return;
        const w = Math.max(1, stage.clientWidth || cv.width);
        const h = Math.max(1, stage.clientHeight || cv.height);
        ctx.setTransform(cv.width / w, 0, 0, cv.height / h, 0, 0);
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "#101215";
        ctx.fillRect(0, 0, w, h);
        st.disp = null;
        if (kind === "stitch") {
            st.drawWipe(w, h);
            st.setCursorStyle();
            return;
        }
        if (st.strokes.length) st.refreshMaskBox(false);
        const plan = st.plan();
        if (!st.img || !plan) {
            st.empty.style.display = "flex";
            st.setCursorStyle();
            return;
        }
        st.empty.style.display = "none";
        // A top band keeps the knob and its badge inside the stage; the bottom
        // reserve keeps the picture clear of the zoom / grid strip.
        // Верхняя полоса держит ручку и бейдж внутри сцены; нижний резерв
        // уводит картинку от строки зума и сетки.
        const topBand = st.painting ? 0 : ROT_BAND;
        const usable = Math.max(24, h - topBand - 22);
        const base = Math.min(w / plan.cw, usable / plan.ch);
        let scale = base * st.view.zoom;
        let dx = (w - plan.cw * scale) / 2 + st.view.px;
        let dy = topBand + (usable - plan.ch * scale) / 2 + st.view.py;
        // While the canvas is dragged the view is frozen, so the frame edge and
        // the picture follow the pointer 1:1 instead of chasing a re-fitting view.
        // Пока холст тянут, вид заморожен: грань и картинка идут за курсором 1:1,
        // а не догоняют пересчитывающийся вид.
        if (drag.st === st && drag.target === "canvas") {
            if (!drag.hold) drag.hold = { scale, dx, dy };
            scale = drag.hold.scale;
            dx = drag.hold.dx;
            dy = drag.hold.dy;
        } else if (!drag.st) {
            drag.hold = null;
        }
        const dw = plan.cw * scale, dh = plan.ch * scale;
        st.disp = { dx, dy, scale, plan, base, band: topBand, usable };
        const fill = normHex(st.vals.fill_color) || "#000000";
        if (plan.extended) {
            ctx.fillStyle = String(st.vals.fill_mode) === "color" ? fill : "#1b2026";
            ctx.fillRect(dx, dy, dw, dh);
        }
        const ix = dx + plan.ox * scale, iy = dy + plan.oy * scale;
        const iw = st.imgW * scale, ih = st.imgH * scale;
        ctx.drawImage(st.img, ix, iy, iw, ih);
        const mode = kind === "outpaint" ? "mask" : String(st.vals.region_mode || "mask");
        const hasMask = st.strokes.length > 0 || st.maskSrc === "input";
        // The highlight only marks the mask INSIDE the picture and never covers the
        // new margins; while the brush is active it is forced on so the stroke shows.
        // Подсветка отмечает только маску ВНУТРИ картинки и не закрывает новые поля;
        // на время работы кисти она включается принудительно, чтобы штрих был виден.
        const showHighlight = st.overlay || (st.painting && st.strokes.length > 0);
        if (showHighlight) {
            if (mode === "frame" && !hasMask && !plan.canvasScope) {
                const r = st.rect.w > 0 ? st.rect : { x: 0, y: 0, w: st.imgW, h: st.imgH };
                ctx.fillStyle = "rgba(255,45,45,0.35)";
                ctx.fillRect(ix + r.x * scale, iy + r.y * scale, r.w * scale, r.h * scale);
            } else {
                const usePaint = st.strokes.length > 0;
                const layer = st.maskLayer();
                if (layer) {
                    const key = usePaint ? ("p" + st.maskVersion) : ("a" + st.alphaKey);
                    const tint = st.tinted(layer, key);
                    if (mode === "frame" && st.rect.w > 0 && !plan.canvasScope) {
                        ctx.save();
                        ctx.beginPath();
                        ctx.rect(ix + st.rect.x * scale, iy + st.rect.y * scale,
                            st.rect.w * scale, st.rect.h * scale);
                        ctx.clip();
                        ctx.drawImage(tint, ix, iy, iw, ih);
                        ctx.restore();
                    } else {
                        ctx.drawImage(tint, ix, iy, iw, ih);
                    }
                }
            }
        }
        if (plan.canvasScope) {
            const g = plan.grow;
            if (g[0] > 0) st.badge("◀ " + g[0], dx + (plan.ox * scale) / 2, dy + dh / 2, "#ff8a8a");
            if (g[1] > 0) {
                st.badge(g[1] + " ▶", dx + (plan.ox + st.imgW) * scale + (g[1] * scale) / 2,
                    dy + dh / 2, "#ff8a8a");
            }
            if (g[2] > 0) st.badge("▲ " + g[2], dx + dw / 2, dy + (plan.oy * scale) / 2, "#ff8a8a");
            if (g[3] > 0) {
                st.badge("▼ " + g[3], dx + dw / 2,
                    dy + (plan.oy + st.imgH) * scale + (g[3] * scale) / 2, "#ff8a8a");
            }
            ctx.strokeStyle = "#4a9eff";
            ctx.lineWidth = 2;
            ctx.strokeRect(dx, dy, dw, dh);
            ctx.strokeStyle = "rgba(255,255,255,0.35)";
            ctx.lineWidth = 1;
            ctx.setLineDash([5, 4]);
            ctx.strokeRect(ix, iy, iw, ih);
            ctx.setLineDash([]);
            for (const p of st.handlePoints(dx, dy, dw, dh)) {
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(p[0] - 4, p[1] - 4, 8, 8);
                ctx.strokeStyle = "#2b6d8f";
                ctx.lineWidth = 1.2;
                ctx.strokeRect(p[0] - 4, p[1] - 4, 8, 8);
            }
            st.badge(plan.cw + " × " + plan.ch, dx + dw / 2, dy + dh - 12, "#7fd4ff");
            if (plan.aw !== plan.cw || plan.ah !== plan.ch) {
                st.badge("кадр " + plan.aw + "×" + plan.ah, dx + dw / 2, dy + 14, "#4ade80");
            }
        } else {
            const b = plan.box;
            const bx = dx + b[1] * scale, by = dy + b[0] * scale;
            const bw = plan.aw * scale, bh = plan.ah * scale;
            ctx.strokeStyle = "#4ade80";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(bx, by, bw, bh);
            ctx.setLineDash([]);
            // The badge reads the ALIGNED size, the same number as the status line.
            // Бейдж читает ВЫРОВНЕННЫЙ размер — то же число, что в строке статуса.
            st.badge("кадр " + plan.aw + "×" + plan.ah, bx + bw / 2, by + 13, "#4ade80");
            if (mode === "frame") {
                const r = st.marquee || (st.rect.w > 0 ? st.rect : null);
                if (r) {
                    const rx = dx + (r.x + plan.ox) * scale;
                    const ry = dy + (r.y + plan.oy) * scale;
                    const rw = r.w * scale, rh = r.h * scale;
                    ctx.strokeStyle = st.marquee ? "#ffd166" : "#7fd4ff";
                    ctx.lineWidth = 2;
                    ctx.setLineDash(st.marquee ? [5, 4] : []);
                    ctx.strokeRect(rx, ry, rw, rh);
                    ctx.setLineDash([]);
                    if (!st.marquee) {
                        for (const p of st.handlePoints(rx, ry, rw, rh)) {
                            ctx.beginPath();
                            ctx.arc(p[0], p[1], 4, 0, TAU);
                            ctx.fillStyle = "#ffffff";
                            ctx.fill();
                            ctx.strokeStyle = "#2b6d8f";
                            ctx.lineWidth = 1.2;
                            ctx.stroke();
                        }
                    }
                }
            }
        }
        if (!st.painting) st.drawRotHandle();
        ctx.fillStyle = "rgba(10,14,18,0.7)";
        ctx.fillRect(4, h - 20, 126, 16);
        ctx.fillStyle = "#8fa3ad";
        ctx.font = "600 10px system-ui";
        const flip = st.flipNow();
        const flipMark = flip === "horizontal" ? " ↔" : (flip === "vertical" ? " ↕" : "");
        ctx.fillText(Math.round(st.view.zoom * 100) + "% · шаг " + plan.mult
            + " · " + st.angleNow() + "°" + flipMark, 10, h - 8);
        if (st.painting && st.cursor) st.drawBrushRing(scale);
        st.setCursorStyle();
    };

    st.drawBrushRing = (scale) => {
        const rr = Math.max(2, st.brush * st.imgW * scale);
        const cx = st.cursor.x, cy = st.cursor.y;
        const tone = st.erase ? "#ff8a8a" : "#7fd4ff";
        ctx.save();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "rgba(0,0,0,0.6)";
        ctx.beginPath();
        ctx.arc(cx, cy, rr, 0, TAU);
        ctx.stroke();
        ctx.lineWidth = 1.4;
        ctx.strokeStyle = tone;
        ctx.beginPath();
        ctx.arc(cx, cy, rr, 0, TAU);
        ctx.stroke();
        const core = rr * clamp(1 - st.soft, 0, 1);
        if (core > 3) {
            ctx.setLineDash([3, 3]);
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(cx, cy, core, 0, TAU);
            ctx.stroke();
            ctx.setLineDash([]);
        }
        ctx.fillStyle = tone;
        ctx.beginPath();
        ctx.arc(cx, cy, 1.7, 0, TAU);
        ctx.fill();
        ctx.restore();
    };

    st.drawWipe = (w, h) => {
        if (!st.before || !st.after) {
            st.empty.style.display = "flex";
            return;
        }
        st.empty.style.display = "none";
        const iw = st.after.naturalWidth, ih = st.after.naturalHeight;
        const scale = Math.min(w / iw, h / ih);
        const dw = iw * scale, dh = ih * scale;
        const dx = (w - dw) / 2, dy = (h - dh) / 2;
        st.disp = { dx, dy, scale, dw, dh };
        ctx.drawImage(st.before, dx, dy, dw, dh);
        const cut = dx + dw * st.wipe;
        ctx.save();
        ctx.beginPath();
        ctx.rect(cut, dy, dx + dw - cut, dh);
        ctx.clip();
        ctx.drawImage(st.after, dx, dy, dw, dh);
        ctx.restore();
        ctx.strokeStyle = "#7fd4ff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cut, dy);
        ctx.lineTo(cut, dy + dh);
        ctx.stroke();
        ctx.fillStyle = "#7fd4ff";
        ctx.beginPath();
        ctx.arc(cut, dy + dh / 2, 7, 0, TAU);
        ctx.fill();
        ctx.fillStyle = "#ddd";
        ctx.font = "bold 10px system-ui";
        ctx.fillText("ДО", dx + 6, dy + 13);
        ctx.fillText("ПОСЛЕ", dx + dw - 48, dy + 13);
    };

    st.handlePoints = (rx, ry, rw, rh) => [
        [rx, ry], [rx + rw / 2, ry], [rx + rw, ry], [rx + rw, ry + rh / 2],
        [rx + rw, ry + rh], [rx + rw / 2, ry + rh], [rx, ry + rh], [rx, ry + rh / 2],
    ];

    st.toImage = (clientX, clientY) => {
        const p = st.local(clientX, clientY);
        const d = st.disp;
        if (!p || !d || !d.plan) return null;
        return {
            x: (p.x - d.dx) / d.scale - d.plan.ox,
            y: (p.y - d.dy) / d.scale - d.plan.oy,
        };
    };

    st.hitTest = (clientX, clientY) => {
        const d = st.disp;
        if (!d || !d.plan) return null;
        const p = st.local(clientX, clientY);
        if (!p) return null;
        const rh = st.rotHandle();
        if (rh && Math.hypot(p.x - rh.x, p.y - rh.y) <= ROT_HIT) {
            return { kind: "rotate", target: "rotate" };
        }
        const names = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
        const probe = (rx, ry, rw, rh2, target) => {
            const pts = st.handlePoints(rx, ry, rw, rh2);
            let best = null, bd = HANDLE_T;
            for (let i = 0; i < pts.length; i++) {
                const dist = Math.hypot(p.x - pts[i][0], p.y - pts[i][1]);
                if (dist <= bd) { bd = dist; best = names[i]; }
            }
            if (best) return { kind: best, target };
            if (p.x >= rx && p.x <= rx + rw && p.y >= ry && p.y <= ry + rh2) {
                return { kind: "move", target };
            }
            return null;
        };
        if (d.plan.canvasScope) {
            if (!st.canvasActive()) return null;
            return probe(d.dx, d.dy, d.plan.cw * d.scale, d.plan.ch * d.scale, "canvas");
        }
        if (String(st.vals.region_mode || "mask") !== "frame") return null;
        if (st.rect.w <= 0) return null;
        return probe(d.dx + (st.rect.x + d.plan.ox) * d.scale,
            d.dy + (st.rect.y + d.plan.oy) * d.scale,
            st.rect.w * d.scale, st.rect.h * d.scale, "frame");
    };

    st.cropToFrame = (b) => {
        const p = st.plan();
        const pad = num(st.vals.padding, 0);
        const cf = Math.max(1, num(st.vals.context_expand, 1));
        const w = Math.max(MIN_RECT, iround(((b[3] - b[1]) - 2 * pad) / cf));
        const h = Math.max(MIN_RECT, iround(((b[2] - b[0]) - 2 * pad) / cf));
        const cx = (b[1] + b[3]) / 2 - p.ox;
        const cy = (b[0] + b[2]) / 2 - p.oy;
        return { x: cx - w / 2, y: cy - h / 2, w, h };
    };

    st.pushCoords = () => {
        const w = (node.widgets || []).find((x) => x.name === "crop_coords");
        if (!w) return;
        w.value = st.rect.w > 0 ? JSON.stringify({
            x: Math.round(st.rect.x), y: Math.round(st.rect.y),
            w: Math.round(st.rect.w), h: Math.round(st.rect.h),
        }) : "[]";
        if (st.waiting) {
            window.clearTimeout(st.liveTimer);
            st.liveTimer = window.setTimeout(() => {
                fetch(api.apiURL("/agsoft/inpaint/coords"), {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ node_id: String(node.id), crop_coords: String(w.value) }),
                }).catch((e) => console.debug("[AGSoft Inpaint] live coords failed:", e));
            }, 100);
        }
    };

    st.setRect = (r) => {
        if (!st.imgW) return;
        const w = clamp(Math.round(r.w), MIN_RECT, st.imgW);
        const h = clamp(Math.round(r.h), MIN_RECT, st.imgH);
        st.rect = {
            x: clamp(Math.round(r.x), 0, st.imgW - w),
            y: clamp(Math.round(r.y), 0, st.imgH - h),
            w, h,
        };
        st.pushCoords();
        st.updateInfo();
        st.draw();
    };

    st.toMaskMode = () => {
        st.rect = { x: 0, y: 0, w: 0, h: 0 };
        setWidget(node, "region_mode", "mask");
        st.pushCoords();
        st.vals = values(node);
        st.updateInfo();
        st.draw();
        st.flash("Режим: mask");
    };

    st.resetAll = () => {
        st.rect = { x: 0, y: 0, w: 0, h: 0 };
        setWidget(node, "region_mode", "mask");
        setWidget(node, "rotation_preset", "none");
        setWidget(node, "angle_degrees", 0);
        setWidget(node, "flip_mode", "none");
        st.vals = values(node);
        st.pushCoords();
        st.applyOrientation();
        st.flash("Сброс: поворот 0°, отражение выкл, режим mask");
    };

    st.fitToMask = () => {
        st.refreshMaskBox(true);
        const b = st.maskBox;
        setWidget(node, "crop_scope", "region");
        setWidget(node, "region_mode", "frame");
        st.vals = values(node);
        if (b) st.setRect({ x: b[1], y: b[0], w: b[3] - b[1], h: b[2] - b[0] });
        else st.setRect({ x: 0, y: 0, w: st.imgW, h: st.imgH });
        st.flash("Рамка построена по маске");
    };

    st.frameFromCrop = () => {
        const p = st.plan();
        if (!p) return;
        const r = st.cropToFrame(p.box);
        setWidget(node, "crop_scope", "region");
        setWidget(node, "region_mode", "frame");
        st.vals = values(node);
        st.setRect(r);
        st.flash("Рамка построена по кадру обрезки");
    };

    st.flash = (msg) => {
        st.flashMsg = msg;
        st.updateInfo();
        window.clearTimeout(st.flashTimer);
        st.flashTimer = window.setTimeout(() => {
            st.flashMsg = null;
            st.updateInfo();
        }, 2600);
    };

    st.exportPaint = () => {
        if (!st.imgW || !st.imgH || String(node.id) === "-1") return;
        let url = "";
        if (st.strokes.length) {
            const raster = st.maskRaster();
            if (raster) url = raster.toDataURL("image/png");
        }
        st.paintSeq = (st.paintSeq || 0) + 1;
        const seq = st.paintSeq;
        fetch(api.apiURL("/agsoft/inpaint/paint"), {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ node_id: String(node.id), data_url: url }),
        }).then((r) => r.json()).then((d) => {
            if (seq !== st.paintSeq) return;
            st.sentSig = String((d && d.paint_sig) || "");
            st.dirtyPaint = false;
            st.updateInfo();
        }).catch((e) => console.warn("[AGSoft Inpaint] paint upload failed:", e));
    };

    st.saveStrokes = () => {
        st.strokeOrient = st.orientNow();
        node.properties.agsoft_strokes = st.strokes;
        node.properties.agsoft_stroke_orient = st.strokeOrient;
        st.maskDirty = true;
        st.boxKey = "";
        st.alphaKey = "";
        st.tintKey = "";
        // An empty stroke list must also drop the painted raster and its box:
        // keeping them let the crop frame and the highlight rebuild themselves
        // from the previous run the instant the brush was cleared.
        // Пустой список штрихов обязан убрать и растр покраски, и его бокс: иначе
        // кадр и подсветка пересобирались из прошлого прогона сразу после очистки.
        if (!st.strokes.length && st.maskSrc !== "input") {
            st.maskSeq = (st.maskSeq || 0) + 1;
            st.maskImg = null;
            st.maskBox = null;
        }
        st.dirtyPaint = true;
        st.refreshMaskBox(true);
        st.exportPaint();
        st.updateInfo();
        st.draw();
    };

    st.beginStroke = (m, erase) => {
        if (!st.strokeOrient) st.strokeOrient = st.orientNow();
        st.stroke = { m: erase ? -1 : 1, r: st.brush, s: st.soft, p: [[m.x / st.imgW, m.y / st.imgH]] };
        st.strokes.push(st.stroke);
        st.maskDirty = true;
        st.draw();
    };

    st.extendStroke = (m) => {
        if (!st.stroke) return;
        const nx = clamp(m.x / st.imgW, 0, 1), ny = clamp(m.y / st.imgH, 0, 1);
        const last = st.stroke.p[st.stroke.p.length - 1];
        const spacing = Math.max(0.0008, st.stroke.r * 0.12);
        if (Math.hypot(nx - last[0], ny - last[1]) < spacing) return;
        st.stroke.p.push([nx, ny]);
        st.maskDirty = true;
    };

    st.updateInfo = () => {
        const mode = kind === "outpaint" ? "mask" : String(st.vals.region_mode || "mask");
        const canvasScope = st.isCanvas();
        let text;
        if (st.flashMsg) text = st.flashMsg;
        else if (st.dragOver || st.dropHover) text = "📥 Отпустите файл для загрузки";
        else if (st.waiting) text = "⏸ Пауза: настройте область и нажмите ▶";
        else if (kind === "stitch" && !st.after) text = "Запустите граф для сравнения «до / после» · ? справка";
        else if (!st.img) text = "🖼 Выберите файл · перетащите на ноду · ? справка";
        else if (drag.st === st && drag.kind === "rotate") text = "↻ Поворот: Shift = 15°, Alt = без магнита";
        else if (st.dirtyPaint) text = "✏ Маска изменена — нажмите Queue";
        else if (st.panMode || st.spaceDown) {
            text = "✋ Двигайте вид · колесо = зум к курсору · двойной клик = сброс";
        }
        else if (st.painting) text = st.erase
            ? "🧽 Ластик · SOFT задаёт мягкость · ↶ отмена"
            : "🖌 Кольцо — это кисть · правая кнопка стирает · ↶ отмена";
        else if (st.canvasActive()) {
            text = "🖱 Грань = размер · внутри = двигать картинку · шаг " + st.grid();
        } else if (canvasScope) text = "🖼 Режим canvas: включите outpaint, чтобы расширить холст";
        else if (mode === "frame") text = "🖱 Голубая рамка · ручка сверху = поворот · ? справка";
        else text = "🖱 Режим mask · ручка сверху = поворот · C — режим холста";
        st.status.textContent = text;
        st.status.title = text;
        st.empty.textContent = kind === "stitch"
            ? "Запустите граф, чтобы увидеть «до / после».\n---\nRun the graph to see before / after."
            : "🖼 Выберите файл в image_name, задайте custom_path\nили перетащите изображение на ноду.\n---\n"
                + "Pick image_name, set custom_path or drop an image onto the node.";
        if (kind === "stitch") {
            st.sizeLine.textContent = st.after
                ? `📐 ${st.after.naturalWidth}×${st.after.naturalHeight} · разделитель ${Math.round(st.wipe * 100)}%`
                : "📐 --×--";
        } else {
            const p = st.plan();
            const src = st.strokes.length ? "кисть" : (st.maskSrc === "input" ? "вход" : "нет");
            const tail = kind === "outpaint"
                ? String(st.vals.anchor || "center")
                : (canvasScope ? "canvas" : "region");
            st.sizeLine.textContent = p
                ? `📐 ${st.imgW}×${st.imgH} → холст ${p.cw}×${p.ch}`
                    + ` → кадр ${p.aw}×${p.ah} → модель ${p.mw}×${p.mh} · шаг ${p.mult} · ${tail} · маска: ${src}`
                : "📐 --×--";
        }
        panel.classList.toggle("agi-waiting", !!st.waiting);
        panel.classList.toggle("agi-dragover", !!(st.dragOver || st.dropHover));
        panel.classList.toggle("agi-collapsed", !!st.collapsed);
        panel.classList.toggle("agi-painting", !!st.painting);
        panel.classList.toggle("agi-dirty", !!st.dirtyPaint);
        panel.classList.toggle("agi-canvas-on", kind !== "stitch" && st.canvasActive());
        panel.classList.toggle("agi-anchor-on", kind === "outpaint");
        const palOn = kind !== "stitch" && st.canvasActive() && String(st.vals.fill_mode) === "color";
        panel.classList.toggle("agi-pal-on", palOn);
        const activeHex = normHex(st.vals.fill_color);
        for (const [hex, b] of st.swatches) b.classList.toggle("agi-on", hex === activeHex);
        for (const [name, b] of st.ratioChips) {
            b.classList.toggle("agi-on", String(st.vals.fit_ratio || "off") === name);
        }
        for (const [name, b] of st.anchorChips) {
            b.classList.toggle("agi-on", String(st.vals.anchor || "center") === name);
        }
        if (bMask) bMask.classList.toggle("agi-on", !!st.overlay);
        if (st.panBtn) st.panBtn.classList.toggle("agi-on", !!st.panMode);
        if (bPaint) bPaint.classList.toggle("agi-on", !!st.painting);
        const frameActive = kind === "crop" && mode === "frame" && !canvasScope;
        if (kind === "crop") {
            if (bFit) bFit.classList.toggle("agi-dim", !frameActive);
            if (bFrame) bFrame.classList.toggle("agi-dim", !frameActive);
        }
        if (bErase) {
            bErase.textContent = st.erase ? "🧽" : "🖌";
            bErase.classList.toggle("agi-on", st.erase);
        }
    };

    // Keep a part of the canvas on screen: panning must never lose the picture.
    // Часть кадра всегда на экране: панорамирование не должно терять картинку.
    st.clampView = (scale) => {
        const d = st.disp;
        if (!d || !d.plan) return;
        const s = Math.max(1e-6, num(scale, d.scale));
        const w = Math.max(1, stage.clientWidth || 1);
        const h = Math.max(1, stage.clientHeight || 1);
        const band = st.painting ? 0 : ROT_BAND;
        const usable = Math.max(24, h - band - 22);
        const dw = d.plan.cw * s, dh = d.plan.ch * s;
        const keepX = Math.min(VIEW_KEEP, w / 3);
        const keepY = Math.min(VIEW_KEEP, usable / 3);
        const limX = Math.max(0, (w + dw) / 2 - keepX);
        const limY = Math.max(0, (usable + dh) / 2 - keepY);
        st.view.px = clamp(st.view.px, -limX, limX);
        st.view.py = clamp(st.view.py, -limY, limY);
    };

    st.wheel = (e) => {
        if (kind === "stitch") return;
        if (st.painting && e.altKey) {
            st.brush = clamp(st.brush * (e.deltaY < 0 ? 1.12 : 1 / 1.12), 0.002, 0.2);
            st.syncTracks();
            st.draw();
            return;
        }
        const d = st.disp;
        if (!d || !d.plan || drag.st === st) return;
        const p = st.local(e.clientX, e.clientY);
        if (!p) return;
        const z0 = st.view.zoom;
        const z1 = clamp(z0 * (e.deltaY < 0 ? 1.12 : 1 / 1.12), 0.2, 12);
        if (z1 === z0) return;
        // Anchor the zoom under the pointer: the spot to paint stays put instead
        // of running away from the mouse as the picture grows.
        // Якорь зума — под курсором: нужное место остаётся на месте, а не убегает
        // от мыши при увеличении картинки.
        const s0 = Math.max(1e-6, d.scale);
        const s1 = Math.max(1e-6, d.base * z1);
        const u = (p.x - d.dx) / s0;
        const v = (p.y - d.dy) / s0;
        const w = Math.max(1, stage.clientWidth || 1);
        st.view.zoom = z1;
        st.view.px = p.x - u * s1 - (w - d.plan.cw * s1) / 2;
        st.view.py = p.y - v * s1 - d.band - (d.usable - d.plan.ch * s1) / 2;
        st.clampView(s1);
        st.draw();
    };

    st.key = (e) => {
        if (kind === "stitch") return false;
        const canvasScope = st.isCanvas();
        const frameMode = kind === "crop" && String(st.vals.region_mode) === "frame"
            && !canvasScope && st.rect.w > 0;
        const unit = canvasScope ? st.grid() : 1;
        const step = (e.shiftKey ? 10 : 1) * unit;
        const arrows = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];
        if ((st.panMode || st.spaceDown) && arrows.includes(e.key)) {
            const s = (e.shiftKey ? 4 : 1) * PAN_STEP;
            if (e.key === "ArrowLeft") st.view.px += s;
            if (e.key === "ArrowRight") st.view.px -= s;
            if (e.key === "ArrowUp") st.view.py += s;
            if (e.key === "ArrowDown") st.view.py -= s;
            st.clampView();
            st.draw();
            return true;
        }
        if (arrows.includes(e.key)) {
            const dx = e.key === "ArrowLeft" ? -step : (e.key === "ArrowRight" ? step : 0);
            const dy = e.key === "ArrowUp" ? -step : (e.key === "ArrowDown" ? step : 0);
            if (st.canvasActive()) {
                const box = st.freezeGeometry() || st.margins();
                st.setMargins(box.el - dx, box.er + dx, box.et - dy, box.eb + dy);
                return true;
            }
            if (frameMode) {
                st.setRect({ ...st.rect, x: st.rect.x + dx, y: st.rect.y + dy });
                return true;
            }
        }
        const k = e.key.toLowerCase();
        if (kind === "crop") {
            if (k === "f" || k === "а") { st.fitToMask(); return true; }
            if (k === "g" || k === "п") { st.frameFromCrop(); return true; }
            if (k === "r" || k === "к") { st.resetAll(); return true; }
            if (k === "c" || k === "с") {
                setWidget(node, "crop_scope", canvasScope ? "region" : "canvas");
                st.vals = values(node);
                st.flash(canvasScope ? "Режим кадра: region" : "Режим кадра: canvas");
                st.updateInfo();
                st.draw();
                return true;
            }
        } else if (k === "f" || k === "а") { st.fitCanvas(); return true; }
        if (k === "b" || k === "и") { st.togglePaint(); return true; }
        if (k === "t" || k === "е") { openThumbs(node); return true; }
        if (k === "h" || k === "р") {
            const cur = st.flipNow();
            const next = cur === "none" ? "horizontal" : (cur === "horizontal" ? "vertical" : "none");
            setWidget(node, "flip_mode", next);
            st.vals = values(node);
            st.applyOrientation();
            st.flash("Отражение: " + next);
            return true;
        }
        if (k === "q" || k === "й") {
            const next = angNorm(st.angleNow() + 90);
            st.setRotation(next, "Поворот: " + next + "°");
            return true;
        }
        if (e.key === ",") { st.setRotation(st.angleNow() - 1); return true; }
        if (e.key === ".") { st.setRotation(st.angleNow() + 1); return true; }
        if (k === "m" || k === "ь") {
            st.overlay = !st.overlay;
            node.properties.agsoft_overlay = st.overlay;
            st.updateInfo();
            st.draw();
            st.flash(st.overlay ? "Подсветка маски включена" : "Подсветка маски выключена");
            return true;
        }
        if (e.key === "[") { st.brush = clamp(st.brush / 1.15, 0.002, 0.2); st.syncTracks(); st.draw(); return true; }
        if (e.key === "]") { st.brush = clamp(st.brush * 1.15, 0.002, 0.2); st.syncTracks(); st.draw(); return true; }
        if (e.key === "-" || e.key === "_") { st.soft = clamp(st.soft - 0.1, 0, 1); st.syncTracks(); st.draw(); return true; }
        if (e.key === "=" || e.key === "+") { st.soft = clamp(st.soft + 0.1, 0, 1); st.syncTracks(); st.draw(); return true; }
        if ((e.ctrlKey || e.metaKey) && k === "z") { st.undo(); return true; }
        if (e.key === "Enter" && st.waiting) { st.resume(); return true; }
        return false;
    };

    st.dragMove = (e) => {
        if (e.buttons === 0) {
            const k = drag.kind;
            drag.st = null;
            drag.kind = "";
            drag.target = "";
            drag.rot = null;
            st.dragEnd(k, e);
            return;
        }
        if (drag.kind === "slider") {
            st.sliderMove(e.clientX);
            return;
        }
        if (drag.kind === "wipe") {
            const d = st.disp;
            const p = st.local(e.clientX, e.clientY);
            if (d && d.dw && p) st.wipe = clamp((p.x - d.dx) / d.dw, 0, 1);
            st.updateInfo();
            st.draw();
            return;
        }
        if (drag.kind === "pan") {
            const p = st.local(e.clientX, e.clientY);
            if (!p) return;
            st.view.px = drag.pan.px + (p.x - drag.sx);
            st.view.py = drag.pan.py + (p.y - drag.sy);
            st.clampView();
            st.draw();
            return;
        }
        if (drag.kind === "rotate") {
            const p = st.local(e.clientX, e.clientY);
            const h = st.rotHandle();
            if (!p || !h || !drag.rot) return;
            const t = Math.atan2(p.y - h.cy, p.x - h.cx);
            const delta = (t - drag.rot.t0) * 180 / Math.PI;
            let a = angNorm(drag.rot.a0 - delta);
            if (e.shiftKey) {
                a = angNorm(Math.round(a / ROT_SHIFT) * ROT_SHIFT);
            } else {
                a = angNorm(Math.round(a));
                if (!e.altKey) {
                    const near = angNorm(Math.round(a / 90) * 90);
                    if (angGap(a, near) <= ROT_MAGNET) a = near;
                }
            }
            if (a !== st.angleNow() || String(st.vals.rotation_preset || "none") !== "none") {
                st.setRotation(a);
            }
            return;
        }
        const m = st.toImage(e.clientX, e.clientY);
        if (!m) return;
        if (drag.kind === "paint") {
            st.extendStroke(m);
            return;
        }
        if (drag.kind === "marquee") {
            const x = Math.min(drag.sx, m.x), y = Math.min(drag.sy, m.y);
            st.marquee = {
                x: clamp(x, 0, st.imgW), y: clamp(y, 0, st.imgH),
                w: clamp(Math.abs(m.x - drag.sx), 1, st.imgW),
                h: clamp(Math.abs(m.y - drag.sy), 1, st.imgH),
            };
            st.draw();
            return;
        }
        const dx = m.x - drag.sx, dy = m.y - drag.sy;
        if (drag.target === "canvas") {
            const b = drag.box;
            const d = st.disp;
            const p = st.local(e.clientX, e.clientY);
            if (!b || !d || !p) return;
            // Screen delta over the held scale: the image origin travels with the
            // margins, so an image-space delta would feed back into itself.
            // Экранная дельта на зафиксированный масштаб: начало координат картинки
            // едет вместе с отступами, и дельта в них замкнулась бы сама на себя.
            const k = Math.max(1e-6, d.scale);
            const cdx = (p.x - drag.spx) / k;
            const cdy = (p.y - drag.spy) / k;
            const dir = drag.kind;
            if (dir === "move") {
                // A move slides the picture inside a fixed canvas: the sum of the
                // opposite margins stays constant, so the canvas never resizes.
                // Перемещение скользит картинкой внутри неизменного холста: сумма
                // противоположных полей постоянна, поэтому холст не меняет размер.
                const g = st.grid();
                const sx = clamp(snapTo(cdx, g), -b.el, b.er);
                const sy = clamp(snapTo(cdy, g), -b.et, b.eb);
                st.setMargins(b.el + sx, b.er - sx, b.et + sy, b.eb - sy);
                return;
            }
            let el = b.el, er = b.er, et = b.et, eb = b.eb;
            if (dir.includes("w")) el = clamp(b.el - cdx, 0, MAX_MARGIN);
            if (dir.includes("e")) er = clamp(b.er + cdx, 0, MAX_MARGIN);
            if (dir.includes("n")) et = clamp(b.et - cdy, 0, MAX_MARGIN);
            if (dir.includes("s")) eb = clamp(b.eb + cdy, 0, MAX_MARGIN);
            st.setMargins(el, er, et, eb);
            return;
        }
        const o = drag.rect;
        if (!o) return;
        let x = o.x, y = o.y, w = o.w, h = o.h;
        if (drag.kind === "move") {
            x = o.x + dx;
            y = o.y + dy;
        } else {
            let L = o.x, T = o.y, R = o.x + o.w, B = o.y + o.h;
            if (drag.kind.includes("e")) R = clamp(o.x + o.w + dx, o.x + MIN_RECT, st.imgW);
            if (drag.kind.includes("w")) L = clamp(o.x + dx, 0, o.x + o.w - MIN_RECT);
            if (drag.kind.includes("s")) B = clamp(o.y + o.h + dy, o.y + MIN_RECT, st.imgH);
            if (drag.kind.includes("n")) T = clamp(o.y + dy, 0, o.y + o.h - MIN_RECT);
            x = L; y = T; w = R - L; h = B - T;
        }
        st.setRect({ x, y, w, h });
    };

    st.dragEnd = (kindName) => {
        if (kindName === "paint") {
            st.stroke = null;
            st.saveStrokes();
            return;
        }
        if (kindName === "rotate") {
            st.flash("Поворот: " + st.angleNow() + "°");
            st.pushCoords();
            st.updateInfo();
            st.draw();
            return;
        }
        if (kindName === "marquee") {
            const q = st.marquee;
            st.marquee = null;
            if (q && q.w >= MIN_RECT && q.h >= MIN_RECT) st.setRect(q);
            else st.draw();
            return;
        }
        st.pushCoords();
        st.updateInfo();
        st.draw();
    };

    stage.addEventListener("pointerdown", (e) => {
        if (kind === "stitch") {
            if (!st.disp) return;
            drag.st = st;
            drag.kind = "wipe";
            st.dragMove(e);
            e.preventDefault();
            return;
        }
        // View pan wins over brush and frame handles: Space or the ✋ mode lets
        // the user reach any edge while staying in the painting workflow.
        // Перемещение вида важнее кисти и ручек: Space или режим ✋ дают добраться
        // до любого края, не выходя из рабочего процесса рисования.
        if (e.button === 1 || (e.button === 0 && (st.spaceDown || st.panMode))) {
            const p = st.local(e.clientX, e.clientY);
            if (!p) return;
            drag.st = st;
            drag.kind = "pan";
            drag.sx = p.x;
            drag.sy = p.y;
            drag.pan = { px: st.view.px, py: st.view.py };
            st.setCursorStyle();
            e.preventDefault();
            return;
        }
        const m = st.toImage(e.clientX, e.clientY);
        if (!m || !st.imgW) return;
        if (st.painting && (e.button === 0 || e.button === 2)) {
            st.cursor = st.local(e.clientX, e.clientY);
            drag.st = st;
            drag.kind = "paint";
            st.beginStroke(m, e.button === 2 || e.altKey || st.erase);
            e.preventDefault();
            return;
        }
        if (e.button !== 0 || !st.disp) return;
        const hit = st.hitTest(e.clientX, e.clientY);
        if (hit && hit.kind === "rotate") {
            const p = st.local(e.clientX, e.clientY);
            const h = st.rotHandle();
            if (!p || !h) return;
            drag.st = st;
            drag.kind = "rotate";
            drag.target = "rotate";
            drag.rot = { a0: st.angleNow(), t0: Math.atan2(p.y - h.cy, p.x - h.cx) };
            stage.style.cursor = "grabbing";
            st.updateInfo();
            st.draw();
            e.preventDefault();
            return;
        }
        if (st.isCanvas()) {
            if (!st.canvasActive()) {
                st.flash("Включите outpaint");
                return;
            }
            if (!hit) return;
            // Freeze the visible geometry first, then release the ratio: the frame
            // keeps its size and the mouse takes over without a jump.
            // Сначала фиксируем видимую геометрию, потом снимаем пропорцию: рамка
            // сохраняет размер, и мышь берёт управление без скачка.
            const frozen = st.freezeGeometry();
            const hadRatio = String(values(node).fit_ratio || "off") !== "off";
            const box = frozen || st.margins();
            const p0 = st.local(e.clientX, e.clientY) || { x: 0, y: 0 };
            drag.st = st;
            drag.kind = hit.kind;
            drag.target = "canvas";
            drag.box = box;
            drag.spx = p0.x;
            drag.spy = p0.y;
            drag.hold = null;
            const m2 = st.toImage(e.clientX, e.clientY) || m;
            drag.sx = m2.x;
            drag.sy = m2.y;
            stage.style.cursor = CURSORS[hit.kind] || "crosshair";
            if (hadRatio) st.flash("Пропорции зафиксированы в отступах");
            else if (hit.kind === "move" && !(box.el || box.er || box.et || box.eb)) {
                st.flash("Холст равен картинке — сначала растяните рамку");
            }
            st.draw();
            e.preventDefault();
            return;
        }        if (String(st.vals.region_mode || "mask") !== "frame") {
            st.flash("Режим mask: C — холст, ⛶ — рамка");
            return;
        }
        drag.st = st;
        drag.target = "frame";
        drag.sx = m.x;
        drag.sy = m.y;
        if (hit) {
            drag.kind = hit.kind;
            drag.rect = { ...st.rect };
            stage.style.cursor = CURSORS[hit.kind] || "crosshair";
        } else {
            drag.kind = "marquee";
            drag.rect = null;
            st.marquee = { x: clamp(m.x, 0, st.imgW), y: clamp(m.y, 0, st.imgH), w: 1, h: 1 };
        }
        e.preventDefault();
    });

    stage.addEventListener("dblclick", () => {
        st.view = { zoom: 1, px: 0, py: 0 };
        st.draw();
    });

    st.resume = () => {
        st.waiting = false;
        st.updateInfo();
        if (st.strokes.length) st.exportPaint();
        st.pushCoords();
        window.setTimeout(() => {
            fetch(api.apiURL("/agsoft/inpaint/resume"), {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ node_id: String(node.id) }),
            }).catch((e) => console.warn("[AGSoft Inpaint] resume failed:", e));
        }, 90);
    };

    st.togglePaint = () => {
        st.painting = !st.painting;
        node.properties.agsoft_painting = st.painting;
        st.updateInfo();
        st.applyLayout();
        st.resizeCanvas();
        st.syncTracks();
    };

    st.undo = () => {
        if (!st.strokes.length) return;
        st.strokes.pop();
        st.saveStrokes();
    };

    if (bGo) bGo.addEventListener("click", () => st.resume());
    if (bFit) bFit.addEventListener("click", () => (kind === "crop" ? st.fitToMask() : st.fitCanvas()));
    if (bFrame) bFrame.addEventListener("click", () => st.frameFromCrop());
    if (bReset) bReset.addEventListener("click", () => st.resetAll());
    if (bPaint) bPaint.addEventListener("click", () => st.togglePaint());
    if (bThumbs) bThumbs.addEventListener("click", () => openThumbs(node));
    if (bErase) bErase.addEventListener("click", () => {
        st.erase = !st.erase;
        st.updateInfo();
        st.draw();
    });
    if (bUndo) bUndo.addEventListener("click", () => st.undo());
    if (bClear) bClear.addEventListener("click", () => {
        st.strokes = [];
        st.stroke = null;
        st.saveStrokes();
        st.flash("Нарисованная маска очищена — нажмите Queue");
    });
    if (bWipe) bWipe.addEventListener("click", () => {
        st.wipe = 0.5;
        st.updateInfo();
        st.draw();
    });
    if (bMask) bMask.addEventListener("click", () => {
        st.overlay = !st.overlay;
        node.properties.agsoft_overlay = st.overlay;
        st.updateInfo();
        st.draw();
        st.flash(st.overlay ? "Подсветка маски включена" : "Подсветка маски выключена");
    });
    if (bPause) bPause.addEventListener("click", () => {
        fetch(api.apiURL("/agsoft/inpaint/rearm"), {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ node_id: String(node.id) }),
        }).then(() => st.flash("⏸ Остановится на следующем запуске"))
            .catch((e) => console.warn("[AGSoft Inpaint] rearm failed:", e));
    });
    bHelp.addEventListener("click", () => openHelp(kind));
    spoiler.addEventListener("click", () => {
        st.collapsed = !st.collapsed;
        node.properties.agsoft_collapsed = st.collapsed;
        st.updateInfo();
        st.panelH = 0;
        st.applyLayout();
        st.resizeCanvas();
        st.persistSize();
        node.setDirtyCanvas(true, true);
    });
    if (bUp) bUp.addEventListener("click", () => {
        getFileInput((file) => uploadToNode(node, file)).click();
    });

    // Every load is RAW now: the server publishes the unoriented frame, so the
    // rotation is applied exactly once in applyOrientation.
    // Все загрузки теперь СЫРЫЕ: сервер публикует неориентированный кадр, поэтому
    // поворот применяется ровно один раз в applyOrientation.
    st.loadImage = (url, realW, realH) => {
        const seq = ++st.loadSeq;
        const im = new Image();
        im.onload = () => {
            if (seq !== st.loadSeq) return;
            st.rawImg = im;
            st.rawW = Math.max(0, Math.round(num(realW, 0))) || im.naturalWidth;
            st.rawH = Math.max(0, Math.round(num(realH, 0))) || im.naturalHeight;
            // node.imgs stays real so MaskEditor and the node menu keep working.
            // node.imgs остаётся настоящим: MaskEditor и меню ноды продолжают работать.
            node.imgs = [im];
            node.imageIndex = 0;
            st.applyOrientation();
        };
        im.onerror = () => {
            if (seq !== st.loadSeq) return;
            console.debug("[AGSoft Inpaint] preview image failed:", url);
            st.rawImg = null;
            st.img = null;
            st.updateInfo();
            st.draw();
        };
        im.src = url;
    };

    st.loadMask = (url) => {
        const seq = st.maskSeq = (st.maskSeq || 0) + 1;
        const im = new Image();
        im.onload = () => {
            // A painted server raster is never a display mask: it belongs to the
            // strokes, which are drawn from their own list anyway.
            // Серверный растр покраски никогда не маска для показа: он принадлежит
            // штрихам, которые и так рисуются из своего списка.
            if (seq !== st.maskSeq || st.maskSrc !== "input") return;
            st.maskImg = im;
            st.tintKey = "";
            st.boxKey = "";
            st.alphaKey = "";
            st.refreshMaskBox(true);
            st.updateInfo();
            st.draw();
        };
        im.onerror = () => {
            if (seq !== st.maskSeq) return;
            st.maskImg = null;
            st.alphaKey = "";
        };
        im.src = url;
    };

    // Source key mirrors the Python src_key, so a previous run cannot swap the
    // preview under a newly chosen source.
    // Ключ источника зеркалит src_key Python, поэтому прошлый прогон не подменит
    // превью под только что выбранным источником.
    st.sourceKey = () => {
        if (linkedNames(node).has("image")) return "tensor";
        const cp = String(st.vals.custom_path || "").trim();
        if (cp) return cp;
        return String(st.vals.image_name || "");
    };

    st.schedulePath = () => {
        window.clearTimeout(st.pathTimer);
        st.pathTimer = window.setTimeout(() => {
            st.pathTimer = null;
            safe(() => st.requestPath(), "path preview");
        }, PATH_DEBOUNCE_MS);
    };

    st.requestPath = async () => {
        const cp = String(st.vals.custom_path || "").trim();
        if (!cp) {
            st.refreshSource();
            return;
        }
        const seq = ++st.pathSeq;
        try {
            const r = await fetch(api.apiURL("/agsoft/inpaint/ensure_preview"), {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ custom_path: cp }),
            });
            if (seq !== st.pathSeq) return;
            if (!r.ok) {
                st.rawImg = null;
                st.img = null;
                st.updateInfo();
                st.draw();
                st.flash("📂 Не найдено или не изображение");
                return;
            }
            const d = await r.json();
            st.loadImage(viewUrl(d.image, Date.now()), num(d.width, 0), num(d.height, 0));
        } catch (e) {
            console.warn("[AGSoft Inpaint] preview request failed:", e);
            if (seq === st.pathSeq) st.flash("❌ Запрос превью не удался");
        }
    };

    st.refreshSource = () => {
        if (linkedNames(node).has("image")) return;
        const cp = String(st.vals.custom_path || "").trim();
        if (cp) {
            st.schedulePath();
            return;
        }
        const name = String(st.vals.image_name || "").trim();
        if (name) {
            st.loadImage(viewUrl(name, Date.now()), 0, 0);
            return;
        }
        st.rawImg = null;
        st.img = null;
        st.updateInfo();
        st.draw();
    };

    st.poll = async () => {
        if (String(node.id) === "-1" || node.id == null) return;
        try {
            const r = await fetch(api.apiURL("/agsoft/inpaint/state?node_id=" + encodeURIComponent(node.id)));
            if (!r.ok) return;
            const data = await r.json();
            if (!data || !data.stamp) return;
            if (data.kind === "crop" || data.kind === "outpaint") {
                if (!!data.waiting !== st.waiting) {
                    st.waiting = !!data.waiting;
                    st.updateInfo();
                }
                if (String(data.source || "") !== st.sourceKey()) return;
                st.maskSrc = String(data.mask_src || "none");
                st.serverOrient = {
                    a: angNorm(num(data.angle, 0)),
                    f: String(data.flip || "none"),
                };
                // Drop the painted raster as soon as the server stops reporting a
                // socket mask, so a cleared brush cannot resurrect it.
                // Убираем растр покраски, как только сервер перестаёт сообщать о
                // маске входа, чтобы очищенная кисть не воскресила его.
                if (st.maskSrc !== "input" && st.maskImg) {
                    st.maskSeq = (st.maskSeq || 0) + 1;
                    st.maskImg = null;
                    st.maskBox = null;
                    st.alphaKey = "";
                    st.boxKey = "";
                    st.tintKey = "";
                    st.refreshMaskBox(true);
                }
                if (data.stamp !== st.stamp) {
                    st.stamp = data.stamp;
                    st.loadImage(api.apiURL(data.image), data.w, data.h);
                    if (st.maskSrc === "input") st.loadMask(api.apiURL(data.mask));
                    if (st.strokes.length && String(data.paint_sig || "") !== st.sentSig) st.exportPaint();
                }
                st.updateInfo();
            } else if (data.kind === "stitch" && data.stamp !== st.stamp) {
                st.stamp = data.stamp;
                const a = new Image();
                a.onload = () => { st.after = a; st.updateInfo(); st.resizeCanvas(); };
                a.src = api.apiURL(data.after);
                const b = new Image();
                b.onload = () => { st.before = b; st.resizeCanvas(); };
                b.src = api.apiURL(data.before);
            }
        } catch (e) {
            console.debug("[AGSoft Inpaint] poll skipped:", e);
        }
    };

    // The margin widgets live on the same grid as the frame handles: legacy step
    // is scaled x10, Vue reads step2, and a stale value is rounded immediately.
    // Виджеты полей живут на той же сетке, что и ручки рамки: legacy step
    // масштабируется ×10, Vue читает step2, устаревшее значение округляется сразу.
    st.applySteps = () => {
        if (kind === "stitch") return;
        const m = st.grid();
        let snapped = false;
        for (const name of MARGIN_WIDGETS.concat(CANVAS_WIDGETS)) {
            const w = (node.widgets || []).find((x) => x.name === name);
            if (!w) continue;
            if (w.options && w.__agi_grid !== m) {
                w.__agi_grid = m;
                w.options.step = m * 10;
                w.options.step2 = m;
            }
            const want = clamp(snapTo(num(w.value, 0), m), 0,
                CANVAS_WIDGETS.includes(name) ? MAX_CANVAS_TARGET : MAX_MARGIN);
            if (want !== w.value) {
                w.value = want;
                if (typeof w.callback === "function") safe(() => w.callback(want), "grid snap");
                snapped = true;
            }
        }
        const aw = (node.widgets || []).find((x) => x.name === "angle_degrees");
        if (aw && aw.options && aw.__agi_angle !== true) {
            aw.__agi_angle = true;
            aw.options.step = 10;
            aw.options.step2 = 1;
        }
        if (snapped) {
            st.vals = values(node);
            st.updateInfo();
            st.draw();
        }
    };

    st.applyVisibility = () => {
        const v = values(node);
        st.vals = v;
        const linked = linkedNames(node);
        const hide = new Set();
        const upscaleGate = () => {
            const um = String(v.upscale_mode || "disabled");
            const all = ["target_width", "target_height", "scale_factor", "megapixels"];
            const keep = {
                disabled: [], to_size: ["target_width", "target_height"],
                scale_by: ["scale_factor"], fit_to_width: ["target_width"],
                fit_to_height: ["target_height"], megapixels: ["megapixels"],
            }[um] || [];
            all.forEach((n) => { if (!keep.includes(n)) hide.add(n); });
            if (String(v.fill_mode) !== "color") hide.add("fill_color");
        };
        if (kind === "crop") {
            hide.add("crop_coords");
            if (!v.outpaint) {
                ["extend_left", "extend_right", "extend_top", "extend_bottom", "fit_ratio",
                    "fill_mode", "fill_color"].forEach((n) => hide.add(n));
            }
            if (String(v.crop_scope || "region") === "canvas") {
                ["padding", "context_expand", "force_square", "stay_in_image"]
                    .forEach((n) => hide.add(n));
            }
            upscaleGate();
        } else if (kind === "outpaint") {
            const hasW = num(v.canvas_width, 0) > 0;
            const hasH = num(v.canvas_height, 0) > 0;
            if (hasW) {
                hide.add("extend_left");
                hide.add("extend_right");
            }
            if (hasH) {
                hide.add("extend_top");
                hide.add("extend_bottom");
            }
            if (!hasW && !hasH) hide.add("anchor");
            upscaleGate();
        } else if (String(v.color_match) === "off") {
            hide.add("color_strength");
        }
        if (kind !== "stitch" && String(v.rotation_preset || "none") !== "none") {
            hide.add("angle_degrees");
        }
        let changed = false;
        for (const w of node.widgets || []) {
            if (w === st.dw || w === st.uploadBtn) continue;
            // The upload row is an action, not a parameter: it stays reachable.
            // Ряд загрузки — действие, а не параметр: он остаётся доступным.
            if (isUploadButton(w)) {
                setHidden(w, false);
                continue;
            }
            const want = hide.has(w.name) && !linked.has(w.name);
            if (w.__agi_hidden !== want) changed = true;
            w.__agi_hidden = want;
            setHidden(w, want);
            if (w.name === "$$canvas-image-preview") setHidden(w, true);
        }
        if (st.uploadBtn) {
            const hasCore = (node.widgets || []).some((w) => w !== st.uploadBtn && isUploadButton(w));
            setHidden(st.uploadBtn, hasCore);
        }
        if (changed && st.ready) st.ensureMinHeight();
    };

    st.checkSignature = () => {
        st.vals = values(node);
        if (kind !== "stitch") {
            // A new file in the combo (upload, picker, MaskEditor) must win over
            // a leftover custom_path, otherwise the node would read the old file.
            // Новый файл в комбо (загрузка, эскизы, MaskEditor) важнее остаточного
            // custom_path, иначе нода читала бы старый файл.
            const nameNow = String(st.vals.image_name || "");
            if (nameNow !== st.lastImageName) {
                st.lastImageName = nameNow;
                if (String(st.vals.custom_path || "").trim()) {
                    setWidget(node, "custom_path", "");
                    st.vals = values(node);
                }
                st.stamp = 0;
                st.lastSrcKey = "";
                st.pathSeq++;
            }
        }
        const sig = JSON.stringify(st.vals);
        if (sig === st.lastSig) return;
        st.lastSig = sig;
        if (kind !== "stitch") {
            const okey = st.angleNow() + "|" + st.flipNow() + "|" + st.rawW + "x" + st.rawH;
            if (st.rawImg && okey !== st.orientKey) st.applyOrientation();
        }
        st.updateInfo();
        st.draw();
        if (kind === "stitch") return;
        const key = st.sourceKey();
        if (key !== st.lastSrcKey) {
            st.lastSrcKey = key;
            st.stamp = 0;
            if (key === "tensor") {
                const src = upstreamImage(node);
                if (src) st.loadImage(src.url, 0, 0);
            } else {
                st.refreshSource();
            }
        }
    };

    let dragDepth = 0;
    const hasFiles = (e) => e.dataTransfer
        && Array.from(e.dataTransfer.types || []).some((t) => t === "Files" || t.startsWith("text/"));
    panel.addEventListener("dragenter", (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragDepth++;
        st.dragOver = true;
        st.updateInfo();
    });
    panel.addEventListener("dragover", (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
    });
    panel.addEventListener("dragleave", () => {
        dragDepth = Math.max(0, dragDepth - 1);
        if (!dragDepth) {
            st.dragOver = false;
            st.updateInfo();
        }
    });
    panel.addEventListener("drop", (e) => {
        dragDepth = 0;
        st.dragOver = false;
        const data = readTransfer(e.dataTransfer);
        st.updateInfo();
        if (!data.files.length && !data.texts.length) return;
        e.preventDefault();
        e.stopPropagation();
        applyTransfer(node, data);
    });

    // Fallback upload row: older frontends ignore image_upload on optional
    // inputs, so the node provides its own row with the same label.
    // Резервный ряд загрузки: старые фронтенды игнорируют image_upload у
    // опциональных входов, поэтому нода даёт свой ряд с той же подписью.
    if (kind !== "stitch" && !(node.widgets || []).some(isUploadButton)) {
        const btn = node.addWidget("button", UPLOAD_LABEL, "image", () => {
            getFileInput((file) => uploadToNode(node, file)).click();
        });
        if (btn) {
            btn.serialize = false;
            btn.__agiUpload = true;
            st.uploadBtn = btn;
        }
    }

    const dw = node.addDOMWidget("agsoft_inpaint", "AGSOFT_INPAINT", panel, {
        serialize: false,
        hideOnZoom: false,
        getValue: () => "",
        setValue: () => {},
        getHeight: () => (st.isVueMode() ? VUE_MIN_H : st.panelH),
        getMinHeight: () => (st.isVueMode() ? VUE_MIN_H : MIN_PANEL_H),
        getMaxHeight: () => MIN_PANEL_H + MAX_EXTRA,
    });
    dw.computeSize = (width) => [width || MIN_NODE_W, st.isVueMode() ? VUE_MIN_H : MIN_PANEL_H];
    st.dw = dw;

    const origResize = node.onResize;
    node.onResize = function () {
        if (origResize) origResize.apply(this, arguments);
        if (st.layoutBusy) return;
        st.applyLayout();
        st.resizeCanvas();
        st.persistSize();
    };

    const origDraw = node.onDrawForeground;
    node.onDrawForeground = function (c) {
        st.lastClassicDraw = Date.now();
        if (origDraw) origDraw.apply(this, arguments);
        if (this.flags && this.flags.collapsed) return;
        if (st.dropHover) {
            c.save();
            c.strokeStyle = "#7fd4ff";
            c.lineWidth = 2;
            c.setLineDash([6, 4]);
            c.strokeRect(1, 1, this.size[0] - 2, this.size[1] - 2);
            c.restore();
        }
        const th = (window.LiteGraph && window.LiteGraph.NODE_TITLE_HEIGHT) || 30;
        const x = this.size[0] - 18;
        const y = -th + th / 2;
        c.save();
        c.fillStyle = "#31506e";
        c.beginPath();
        c.arc(x, y, 9, 0, TAU);
        c.fill();
        c.fillStyle = "#e8f2ff";
        c.font = "bold 12px system-ui";
        c.textAlign = "center";
        c.textBaseline = "middle";
        c.fillText("?", x, y + 0.5);
        c.restore();
        st.helpHit = [x - 11, y - 11, 22, 22];
    };

    const origDown = node.onMouseDown;
    node.onMouseDown = function (e, localPos) {
        if (st.helpHit && localPos) {
            const [hx, hy, hw, hh] = st.helpHit;
            if (localPos[0] >= hx && localPos[0] <= hx + hw && localPos[1] >= hy && localPos[1] <= hy + hh) {
                openHelp(kind);
                return true;
            }
        }
        return origDown ? origDown.apply(this, arguments) : false;
    };

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = origConn ? origConn.apply(this, arguments) : undefined;
        st.lastSig = "";
        st.lastSrcKey = "";
        st.applyVisibility();
        st.checkSignature();
        return r;
    };

    const origConfigure = node.onConfigure;
    node.onConfigure = function () {
        const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
        const props = node.properties || {};
        st.collapsed = !!props.agsoft_collapsed;
        // A stored choice wins; a fresh Outpaint starts with the highlight off.
        // Сохранённый выбор важнее; новая Outpaint стартует с выключенной подсветкой.
        st.overlay = props.agsoft_overlay === undefined ? (kind !== "outpaint") : !!props.agsoft_overlay;
        st.painting = !!props.agsoft_painting;
        st.strokes = Array.isArray(props.agsoft_strokes) ? props.agsoft_strokes : [];
        st.strokeOrient = props.agsoft_stroke_orient || null;
        st.maskDirty = true;
        st.boxKey = "";
        st.alphaKey = "";
        st.lastSig = "";
        st.lastSrcKey = "";
        st.stamp = 0;
        // A loaded workflow may legitimately hold both a path and a combo name.
        // Загруженный воркфлоу может законно хранить и путь, и имя в комбо.
        st.lastImageName = String(values(node).image_name || "");
        const cw = (node.widgets || []).find((w) => w.name === "crop_coords");
        if (cw) {
            try {
                const d = JSON.parse(String(cw.value || "[]"));
                if (d && typeof d === "object" && num(d.w, 0) > 0) {
                    st.rect = { x: num(d.x, 0), y: num(d.y, 0), w: num(d.w, 0), h: num(d.h, 0) };
                }
            } catch (err) {
                console.debug("[AGSoft Inpaint] coords parse skipped:", err);
            }
        }
        st.ready = false;
        for (const delay of RESTORE_TICKS) {
            st.timers.push(window.setTimeout(() => {
                const base = st.measureBase();
                const saved = node.properties.agsoft_node_size;
                const want = Array.isArray(saved) && saved[1] > 0
                    ? clamp(saved[1], base, base + MAX_EXTRA)
                    : base + INITIAL_EXTRA;
                if (!st.isVueMode()) {
                    node.setSize([Math.max(MIN_NODE_W, num(saved && saved[0], node.size[0])), want]);
                }
                st.applyLayout();
                st.resizeCanvas();
                st.updateInfo();
            }, delay));
        }
        st.timers.push(window.setTimeout(() => {
            st.ready = true;
            st.applyLayout();
            if (st.strokes.length) st.exportPaint();
        }, RESTORE_LOCK_MS));
        st.timers.push(window.setTimeout(() => safe(() => {
            st.vals = values(node);
            st.checkSignature();
        }, "restore source"), 30));
        return r;
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        safe(() => { livePanels.delete(st); controllers.delete(st); }, "registry");
        safe(() => {
            if (drag.st === st) {
                drag.st = null;
                drag.kind = "";
                drag.target = "";
                drag.rot = null;
            }
        }, "drag");
        safe(() => { if (thumbDialog && thumbDialog.node === node) closeThumbs(); }, "picker");
        safe(() => dropHeaderHelp(st), "header help");
        for (const t of st.timers) safe(() => window.clearTimeout(t), "timer");
        safe(() => window.clearTimeout(st.liveTimer), "live timer");
        safe(() => window.clearTimeout(st.flashTimer), "flash timer");
        safe(() => window.clearTimeout(st.pathTimer), "path timer");
        safe(() => { st.loadSeq++; st.pathSeq++; }, "sequences");
        safe(() => { if (st.ro) st.ro.disconnect(); }, "ro");
        safe(() => st.persistSize(), "size persist");
        if (origRemoved) return origRemoved.apply(this, arguments);
        return undefined;
    };

    node.hideOutputImages = true;
    for (const w of node.widgets || []) {
        if (w.name === "$$canvas-image-preview") setHidden(w, true);
        if (MARGIN_WIDGETS.includes(w.name) || CANVAS_WIDGETS.includes(w.name)) continue;
        if (STEP_SKIP.includes(w.name)) continue;
        if (w.type === "number" && w.options && !Number.isFinite(Number(w.options.step2))) {
            const step = Number(w.options.step) > 0 ? Number(w.options.step) / 10 : 1;
            w.options.step2 = step > 0 ? step : 1;
        }
    }

    // image_name widget: the edges step through files, the middle opens the picker.
    // Виджет image_name: края листают файлы, середина открывает окно эскизов.
    if (kind !== "stitch") {
        const combo = (node.widgets || []).find((w) => w.name === "image_name");
        if (combo && !combo.__agiPicker) {
            combo.__agiPicker = true;
            const localX = (options) => {
                const canvas = app.canvas;
                const ev = options && options.e ? options.e
                    : (options && options.event ? options.event : options);
                if (canvas && ev && typeof ev.clientX === "number"
                    && typeof canvas.convertEventToCanvasOffset === "function") {
                    const off = canvas.convertEventToCanvasOffset(ev);
                    return off[0] - node.pos[0];
                }
                if (canvas && canvas.graph_mouse) return canvas.graph_mouse[0] - node.pos[0];
                return node.size[0] / 2;
            };
            const step = (dir) => {
                const vals = (combo.options && combo.options.values) || combo.values;
                if (!Array.isArray(vals) || !vals.length) return;
                const cur = vals.indexOf(combo.value);
                const start = cur < 0 ? 0 : cur;
                const next = vals[(start + dir + vals.length) % vals.length];
                combo.value = next;
                if (typeof combo.callback === "function") combo.callback(next, app.canvas, node);
                node.setDirtyCanvas(true, true);
            };
            const act = (x) => {
                const now = Date.now();
                if (now - num(combo.__agiClickAt, 0) < CLICK_GUARD_MS) return true;
                combo.__agiClickAt = now;
                if (x < COMBO_ZONE) { step(-1); return true; }
                if (x > node.size[0] - COMBO_ZONE) { step(1); return true; }
                return openThumbs(node);
            };
            const prevClick = combo.onClick;
            combo.onClick = function (options) {
                if (act(localX(options))) return true;
                return prevClick ? prevClick.apply(this, arguments) : false;
            };
            const prevMouse = combo.mouse;
            combo.mouse = function (event, pos) {
                const x = Array.isArray(pos) ? num(pos[0], 0) : localX(event);
                if (act(x)) return true;
                return prevMouse ? prevMouse.apply(this, arguments) : false;
            };
            // The native upload row writes the combo without a tick: react at once.
            // Нативный ряд загрузки пишет комбо без тика: реагируем сразу.
            const prevCb = combo.callback;
            combo.callback = function () {
                if (prevCb) prevCb.apply(this, arguments);
                st.vals = values(node);
                safe(() => st.checkSignature(), "combo change");
            };
        }
    }

    st.ro = new ResizeObserver(() => safe(() => {
        st.resizeCanvas();
        st.syncTracks();
    }, "observer"));
    st.ro.observe(stage);

    livePanels.add(st);
    controllers.add(st);
    st.applyVisibility();
    st.applySteps();
    st.updateInfo();
    st.initSize(INITIAL_EXTRA);
    st.resizeCanvas();
    st.syncTracks();
    st.timers.push(window.setTimeout(() => safe(() => {
        st.initSize(INITIAL_EXTRA);
        st.resizeCanvas();
        syncHeaderHelp(st);
    }, "init size"), 0));
    if (kind !== "stitch") {
        st.vals = values(node);
        const key = st.sourceKey();
        st.lastSrcKey = key;
        if (key === "tensor") {
            const src = upstreamImage(node);
            if (src) st.loadImage(src.url, 0, 0);
        } else if (key) {
            st.refreshSource();
        }
    }
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "AGSoft.Inpaint",
    setup() {
        safe(injectStyles, "styles");
        safe(bindGlobal, "global");
        safe(startTick, "tick");
        const onState = (e) => {
            const id = String((e.detail || {}).node_id || "");
            for (const st of controllers) {
                if (String(st.node.id) === id) safe(() => st.poll(), "poll on event");
            }
        };
        api.addEventListener("agsoft_inpaint_waiting", onState);
        api.addEventListener("agsoft_inpaint_resumed", onState);
        api.addEventListener("agsoft_inpaint_state", onState);
    },
    async nodeCreated(node) {
        const kind = node.comfyClass === CROP_CLASS ? "crop"
            : (node.comfyClass === OUTPAINT_CLASS ? "outpaint"
                : (node.comfyClass === STITCH_CLASS ? "stitch" : null));
        if (!kind) return;
        if (typeof node.addDOMWidget !== "function") {
            console.warn("[AGSoft Inpaint] addDOMWidget unavailable - update the frontend.");
            return;
        }
        safe(injectStyles, "styles");
        safe(bindGlobal, "global");
        safe(startTick, "tick");
        node.properties = node.properties || {};
        safe(() => attach(node, kind), "attach");
    },
});