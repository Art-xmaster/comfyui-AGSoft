// ==============================================================================
// AGSoft_Inpaint.js
// ==============================================================================
// JS extension for 🖼️✂️AGSoft Inpaint Crop, 🖼️↔️AGSoft Outpaint,
// 🖼️🧵AGSoft Inpaint Stitch.
// JS-расширение для 🖼️✂️AGSoft Inpaint Crop, 🖼️↔️AGSoft Outpaint,
// 🖼️🧵AGSoft Inpaint Stitch.
//
// ⚡ Own image source: the image input is optional. Upload / drop feeds the node's
//   own image_name combo when no Load Image is connected, so the node runs alone.
//   Свой источник: вход image опционален. Загрузка / дроп пишет в комбо image_name
//   самой ноды, когда Load Image не подключён — нода работает самостоятельно.
// ⚡ Mask highlight is a viewing aid: it never covers the new canvas margins and
//   is OFF by default in Outpaint; while the brush is active it turns on itself.
//   Подсветка маски — помощь при просмотре: не закрывает новые поля холста и в
//   Outpaint выключена по умолчанию; на время работы кисти включается сама.
// ⚡ Outpaint panel: typed canvas size with an anchor, or drag the blue frame;
//   dragging writes the margins and releases the typed size, so mouse wins.
//   Панель Outpaint: заданный размер холста с якорем либо перетаскивание синей
//   рамки; драг пишет отступы и снимает заданный размер, поэтому мышь важнее.
// ⚡ One grid multiple_of 1..256 (default 8) for parameter arrows and frame handles.
//   Единая сетка multiple_of 1..256 (по умолчанию 8) для стрелок и ручек рамки.
// ⚡ Pointer coordinates are normalized from the scaled client rect into the
//   stage content box, so graph zoom never offsets handles or the divider.
//   Координаты указателя нормируются из масштабированного rect в контент сцены,
//   поэтому масштаб графа не смещает ручки и разделитель.
// ⚡ One raster is drawn and uploaded; the painted mask enters the server cache key.
//   Один растр рисуется и отправляется; маска входит в серверный ключ кэша.
//
// Author: AGSoft
// Date: 23.12.2026
// ==============================================================================
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Inpaint] JS extension loaded v12.23r4 (optional image input + own file source)");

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
const MIN_NODE_W = 340;
const INITIAL_EXTRA = 300;
const MAX_EXTRA = 1600;
const MAX_CANVAS_SIDE = 4096;
const MAX_CANVAS_TARGET = 16384;
const MAX_MODEL_SIDE = 8192;
const PAINT_RES = 1600;
const BRUSH_PASSES = 12;
const HANDLE_T = 13;
const MIN_RECT = 12;
const MAX_MARGIN = 4096;
const Y_OFF = -9999;
const TAU = Math.PI * 2;
const RESTORE_TICKS = [0, 60, 180, 420];
const RESTORE_LOCK_MS = 1200;
const MARGIN_WIDGETS = ["extend_left", "extend_right", "extend_top", "extend_bottom"];
const CANVAS_WIDGETS = ["canvas_width", "canvas_height"];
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
    n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", move: "move",
};

const livePanels = new Set();
const controllers = new Set();
const drag = { st: null, kind: "", sx: 0, sy: 0, rect: null, pan: null, box: null, target: "" };
let globalBound = false;
let stylesDone = false;
let tickTimer = 0;
let tickPhase = 0;
let helpEl = null;
let helpData = null;
let helpLang = "both";
let fileInput = null;
let strokeLayer = null;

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

// Screen px -> element content px. The DOM widget is scaled by the graph zoom,
// so rect.width != clientWidth; the ratio restores the drawing coordinate space.
// Экранные px -> контентные px элемента. DOM-виджет масштабирован масштабом графа,
// поэтому rect.width != clientWidth; отношение возвращает систему координат рисунка.
function localXY(el, clientX, clientY) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    const kx = (el.clientWidth || r.width) / r.width;
    const ky = (el.clientHeight || r.height) / r.height;
    return { x: (clientX - r.left) * kx, y: (clientY - r.top) * ky };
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

function injectStyles() {
    if (stylesDone) return;
    stylesDone = true;
    const st = document.createElement("style");
    st.textContent = `
.agi-panel{box-sizing:border-box;width:100%;min-height:0;padding:${PAD}px;display:flex;
 flex-direction:column;gap:${GAP}px;overflow:hidden;background:#1b1b1b;border-radius:6px;
 font:12px/1.3 system-ui,sans-serif;color:#ccc;user-select:none;-webkit-user-select:none;}
.agi-panel *{box-sizing:border-box;}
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
`;
    document.head.appendChild(st);
}

function getFileInput(onPick) {
    if (!fileInput) {
        fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = "image/png,image/jpeg,image/webp,image/bmp";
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

function insideRect(r, x, y) {
    return !!r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}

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
        safe(() => st.dragEnd(kind, e), "dragEnd");
    };
    document.addEventListener("pointerup", endDrag, true);
    document.addEventListener("pointercancel", endDrag, true);
    document.addEventListener("wheel", (e) => {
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
        if (helpEl && helpEl.classList.contains("agi-open")) {
            if (e.key === "Escape") {
                e.preventDefault();
                closeHelp();
            }
            return;
        }
        const tag = (e.target && e.target.tagName) || "";
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        for (const st of livePanels) {
            if (st.hover && st.key(e)) {
                e.preventDefault();
                e.stopPropagation();
                return;
            }
        }
    }, true);
}

function tick() {
    tickPhase = (tickPhase + 1) % 2;
    for (const st of controllers) {
        safe(() => st.applyVisibility(), "visibility");
        safe(() => st.applySteps(), "steps");
        safe(() => st.checkSignature(), "signature");
        safe(() => st.guardSize(), "size guard");
        safe(() => st.applyLayout(), "layout");
        if (tickPhase === 0) safe(() => st.poll(), "poll");
    }
}

function startTick() {
    if (tickTimer) return;
    tickTimer = window.setInterval(() => safe(tick, "tick"), 500);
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
            const annotated = String(iw.value);
            const typeMatch = annotated.match(/\[(input|output|temp)\]\s*$/i);
            const kind = typeMatch ? typeMatch[1].toLowerCase() : "input";
            const clean = annotated.replace(/\s*\[(input|output|temp)\]\s*$/i, "");
            const parts = clean.split("/");
            const name = parts.pop();
            const sub = parts.join("/");
            const url = "/view?filename=" + encodeURIComponent(name) + "&type=" + kind
                + (sub ? "&subfolder=" + encodeURIComponent(sub) : "");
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

function attach(node, kind) {
    const st = {
        node, kind, hover: false, waiting: false, dragOver: false, flashMsg: null,
        img: null, maskImg: null, before: null, after: null, cursor: null,
        imgW: 0, imgH: 0, maskBox: null, maskSrc: "none", boxKey: "",
        rect: { x: 0, y: 0, w: 0, h: 0 }, marquee: null,
        view: { zoom: 1, px: 0, py: 0 }, disp: null, wipe: 0.5,
        overlay: kind !== "outpaint", collapsed: false, ready: false, stamp: 0,
        painting: false, erase: false, brush: 0.035, soft: 0.35, strokes: [],
        maskCanvas: null, maskDirty: true, maskVersion: 0, stroke: null,
        tintCanvas: null, tintKey: "", dirtyPaint: false, sentSig: "",
        vals: values(node), lastSig: "", lastSrcKey: "", panelH: MIN_PANEL_H, baseHeight: 0,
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

    let bPaint = null, bUp = null, bFit = null, bFrame = null, bReset = null, bMask = null;
    let bPause = null, bGo = null, bWipe = null, bErase = null, bUndo = null, bClear = null;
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

    if (kind !== "stitch") {
        bPaint = mkBtn(bar, "🖌", "agi-icon",
            "Paint the mask (B). Left button paints, right button or Alt erases. "
            + "Press Queue to apply.\n---\n"
            + "Рисовать маску (B). Левая кнопка рисует, правая или Alt стирает. "
            + "Нажмите Queue, чтобы применить.");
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
                "Return to mask mode and drop the frame (R).\n---\n"
                + "Вернуться в режим mask и убрать рамку (R).");
        } else {
            bFit = mkBtn(bar, "⤢", "agi-icon",
                "Fit the canvas to the picture: clear all margins and typed sizes (F).\n---\n"
                + "Подогнать холст под картинку: убрать все поля и заданные размеры (F).");
        }
        bMask = mkBtn(bar, "◐", "agi-icon", HIGHLIGHT_TIP);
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
    const origComputeSize = origCompute ? function (...args) { return origCompute.apply(node, args); } : null;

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
        const avail = clamp(Math.round(node.size[1] - top - 10), floor, MIN_PANEL_H + MAX_EXTRA);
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
        st.refreshMaskBox(true);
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

    st.refreshMaskBox = (force) => {
        if (!st.imgW || !st.imgH) return;
        const usePaint = st.strokes.length > 0;
        const src = usePaint ? st.maskRaster() : st.maskImg;
        if (!src) {
            st.maskBox = null;
            return;
        }
        const key = usePaint ? ("p" + st.maskVersion) : ("m" + st.maskImg.src);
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
        // Painted raster keeps the mask in ALPHA, the server PNG in RED (mode L
        // becomes opaque RGBA), so the channel must follow the source.
        // Нарисованный растр держит маску в ALPHA, серверный PNG — в RED (режим L
        // становится непрозрачным RGBA), поэтому канал зависит от источника.
        const chan = usePaint ? 3 : 0;
        let minX = w, minY = h, maxX = -1, maxY = -1;
        for (let y = 0; y < h; y += 2) {
            const row = y * w;
            for (let x = 0; x < w; x += 2) {
                if (data[(row + x) * 4 + chan] > 8) {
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

    st.snap = (name, ru) => {
        const m = st.margins();
        const tx = m.el + m.er;
        const ty = m.et + m.eb;
        if (name === "center") st.setMargins(tx / 2, tx / 2, ty / 2, ty / 2);
        else if (name === "left") st.setMargins(0, tx, m.et, m.eb);
        else if (name === "right") st.setMargins(tx, 0, m.et, m.eb);
        else if (name === "top") st.setMargins(m.el, m.er, 0, ty);
        else if (name === "bottom") st.setMargins(m.el, m.er, ty, 0);
        else if (name === "fit W") st.setMargins(0, 0, m.et, m.eb);
        else if (name === "fit H") st.setMargins(m.el, m.er, 0, 0);
        st.flash("Привязка: " + (ru || name));
    };

    // An anchor only acts on a typed size; with sizes at 0 the chip seeds them
    // from the current canvas, so one click visibly repositions the picture.
    // Якорь действует только на заданный размер; при нулях кнопка заполняет размеры
    // текущим холстом, поэтому один клик заметно переставляет картинку.
    st.setAnchor = (name) => {
        const hadW = num(st.vals.canvas_width, 0) > 0;
        const hadH = num(st.vals.canvas_height, 0) > 0;
        const p = st.plan();
        setWidget(node, "anchor", name);
        if (p && !hadW && !hadH) {
            setWidget(node, "canvas_width", p.cw);
            setWidget(node, "canvas_height", p.ch);
        }
        st.vals = values(node);
        const chip = ANCHOR_CHIPS.find((a) => a[0] === name);
        st.flash("Якорь: " + (chip ? String(chip[2]).split("---")[1].trim().replace("Якорь: ", "") : name));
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
        stage.style.cursor = (st.painting && st.cursor && st.disp) ? "none"
            : (st.painting ? "crosshair" : "");
    };

    st.hoverCursor = (clientX, clientY) => {
        if (st.painting) {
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
        const scale = Math.min(w / plan.cw, h / plan.ch) * st.view.zoom;
        const dw = plan.cw * scale, dh = plan.ch * scale;
        const dx = (w - dw) / 2 + st.view.px, dy = (h - dh) / 2 + st.view.py;
        st.disp = { dx, dy, scale, plan };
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
                const layer = usePaint ? st.maskRaster() : st.maskImg;
                if (layer) {
                    const key = usePaint ? ("p" + st.maskVersion) : ("m" + st.maskImg.src);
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
            const bw = (b[3] - b[1]) * scale, bh = (b[2] - b[0]) * scale;
            ctx.strokeStyle = "#4ade80";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(bx, by, bw, bh);
            ctx.setLineDash([]);
            ctx.fillStyle = "#4ade80";
            ctx.font = "bold 11px system-ui";
            ctx.fillText("кадр " + plan.aw + "×" + plan.ah, bx + 5, by + 13);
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
        ctx.fillStyle = "rgba(10,14,18,0.7)";
        ctx.fillRect(4, h - 20, 78, 16);
        ctx.fillStyle = "#8fa3ad";
        ctx.font = "600 10px system-ui";
        ctx.fillText(Math.round(st.view.zoom * 100) + "% · шаг " + plan.mult, 10, h - 8);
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
        const names = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
        const probe = (rx, ry, rw, rh, target) => {
            const pts = st.handlePoints(rx, ry, rw, rh);
            let best = null, bd = HANDLE_T;
            for (let i = 0; i < pts.length; i++) {
                const dist = Math.hypot(p.x - pts[i][0], p.y - pts[i][1]);
                if (dist <= bd) { bd = dist; best = names[i]; }
            }
            if (best) return { kind: best, target };
            if (p.x >= rx && p.x <= rx + rw && p.y >= ry && p.y <= ry + rh) {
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
        node.properties.agsoft_strokes = st.strokes;
        st.maskDirty = true;
        st.boxKey = "";
        st.dirtyPaint = true;
        st.refreshMaskBox(true);
        st.exportPaint();
        st.updateInfo();
        st.draw();
    };

    st.beginStroke = (m, erase) => {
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
        else if (st.dragOver) text = "📥 Отпустите файл для загрузки";
        else if (st.waiting) text = "⏸ Пауза: настройте область и нажмите ▶";
        else if (kind === "stitch" && !st.after) text = "Запустите граф для сравнения «до / после» · ? справка";
        else if (!st.img) text = "Выберите файл в image_name или подключите Load Image · ? справка";
        else if (st.dirtyPaint) text = "✏ Маска изменена — нажмите Queue";
        else if (st.painting) text = st.erase
            ? "🧽 Ластик · SOFT задаёт мягкость · ↶ отмена"
            : "🖌 Кольцо — это кисть · правая кнопка стирает · ↶ отмена";
        else if (st.canvasActive()) {
            text = "🖱 Тяните синюю рамку холста, шаг сетки " + st.grid() + " · ? справка";
        } else if (canvasScope) text = "🖼 Режим canvas: включите outpaint, чтобы расширить холст";
        else if (mode === "frame") text = "🖱 Голубая рамка: грани меняют размер, середина двигает · ? справка";
        else text = "🖱 Режим mask: кадр задаётся отступом · C — режим холста";
        st.status.textContent = text;
        st.status.title = text;
        st.empty.textContent = kind === "stitch"
            ? "Запустите граф, чтобы увидеть «до / после».\n---\nRun the graph to see before / after."
            : "Выберите файл в image_name, задайте custom_path или подключите Load Image.\n---\n"
                + "Pick image_name, set custom_path or connect Load Image.";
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
        panel.classList.toggle("agi-dragover", !!st.dragOver);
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

    st.wheel = (e) => {
        if (kind === "stitch") return;
        if (st.painting && e.altKey) {
            st.brush = clamp(st.brush * (e.deltaY < 0 ? 1.12 : 1 / 1.12), 0.002, 0.2);
            st.syncTracks();
            st.draw();
            return;
        }
        if (!st.disp) return;
        st.view.zoom = clamp(st.view.zoom * (e.deltaY < 0 ? 1.12 : 1 / 1.12), 0.2, 12);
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
        if (arrows.includes(e.key)) {
            const dx = e.key === "ArrowLeft" ? -step : (e.key === "ArrowRight" ? step : 0);
            const dy = e.key === "ArrowUp" ? -step : (e.key === "ArrowDown" ? step : 0);
            if (st.canvasActive()) {
                const m = st.margins();
                st.setMargins(m.el - dx, m.er + dx, m.et - dy, m.eb + dy);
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
            if (k === "r" || k === "к") { st.toMaskMode(); return true; }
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
            st.draw();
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
            if (!b) return;
            const dir = drag.kind;
            if (dir === "move") {
                st.setMargins(b.el - dx, b.er + dx, b.et - dy, b.eb + dy);
                return;
            }
            let el = b.el, er = b.er, et = b.et, eb = b.eb;
            if (dir.includes("w")) el = clamp(b.el - dx, 0, MAX_MARGIN);
            if (dir.includes("e")) er = clamp(b.er + dx, 0, MAX_MARGIN);
            if (dir.includes("n")) et = clamp(b.et - dy, 0, MAX_MARGIN);
            if (dir.includes("s")) eb = clamp(b.eb + dy, 0, MAX_MARGIN);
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
        if (e.button === 1) {
            const p = st.local(e.clientX, e.clientY);
            if (!p) return;
            drag.st = st;
            drag.kind = "pan";
            drag.sx = p.x;
            drag.sy = p.y;
            drag.pan = { px: st.view.px, py: st.view.py };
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
        if (st.isCanvas()) {
            if (!st.canvasActive()) {
                st.flash("Включите outpaint");
                return;
            }
            if (!hit) return;
            // A fixed ratio would fight the mouse, so a manual drag releases it.
            // Заданное соотношение спорило бы с мышью — перетаскивание его снимает.
            if (String(st.vals.fit_ratio || "off") !== "off") {
                setWidget(node, "fit_ratio", "off");
                st.vals = values(node);
                st.flash("Пропорции сняты на время правки мышью");
            }
            drag.st = st;
            drag.kind = hit.kind;
            drag.target = "canvas";
            drag.box = st.margins();
            drag.sx = m.x;
            drag.sy = m.y;
            stage.style.cursor = CURSORS[hit.kind] || "crosshair";
            e.preventDefault();
            return;
        }
        if (String(st.vals.region_mode || "mask") !== "frame") {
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
    if (bReset) bReset.addEventListener("click", () => st.toMaskMode());
    if (bPaint) bPaint.addEventListener("click", () => st.togglePaint());
    if (bErase) bErase.addEventListener("click", () => {
        st.erase = !st.erase;
        st.updateInfo();
        st.draw();
    });
    if (bUndo) bUndo.addEventListener("click", () => st.undo());
    if (bClear) bClear.addEventListener("click", () => {
        st.strokes = [];
        st.saveStrokes();
        st.flash("Нарисованная маска очищена");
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

    // Upload / drop feeds the node itself when no Load Image is connected: the
    // image input is optional, so the file lands in this node's image_name combo.
    // Загрузка / дроп кормит саму ноду, когда Load Image не подключён: вход image
    // опционален, поэтому файл попадает в комбо image_name этой ноды.
    if (bUp) bUp.addEventListener("click", () => {
        getFileInput((file) => st.doUpload(file)).click();
    });

    st.doUpload = async (file) => {
        const src = upstreamImage(node);
        st.flash("📤 Загрузка...");
        try {
            const data = await uploadFile(file);
            if (!data || !data.name) throw new Error("no name");
            if (src && src.loader && src.widget) {
                const vals = src.widget.options && src.widget.options.values;
                if (Array.isArray(vals) && !vals.includes(data.name)) vals.push(data.name);
                src.widget.value = data.name;
                if (typeof src.widget.callback === "function") src.widget.callback(data.name);
                src.loader.setDirtyCanvas(true, true);
            } else {
                const own = (node.widgets || []).find((w) => w.name === "image_name");
                if (own) {
                    const vals = own.options && own.options.values;
                    if (Array.isArray(vals) && !vals.includes(data.name)) vals.push(data.name);
                    own.value = data.name;
                    if (typeof own.callback === "function") own.callback(data.name);
                }
            }
            st.loadImage(api.apiURL("/view?filename=" + encodeURIComponent(data.name) + "&type=input"), 0, 0);
            st.flash("✅ Загружено");
        } catch (e) {
            console.warn("[AGSoft Inpaint] upload failed:", e);
            st.flash("❌ Загрузка не удалась");
        }
    };

    st.loadImage = (url, realW, realH) => {
        const im = new Image();
        im.onload = () => {
            st.img = im;
            st.setImageSize(realW || im.naturalWidth, realH || im.naturalHeight);
            st.maskDirty = true;
            st.boxKey = "";
            st.refreshMaskBox(true);
            st.updateInfo();
            st.applyLayout();
            st.resizeCanvas();
        };
        im.onerror = () => {
            console.debug("[AGSoft Inpaint] preview image failed:", url);
            st.img = null;
            st.updateInfo();
            st.draw();
        };
        im.src = url;
    };

    st.loadMask = (url) => {
        const im = new Image();
        im.onload = () => {
            st.maskImg = im;
            st.tintKey = "";
            st.boxKey = "";
            st.refreshMaskBox(true);
            st.updateInfo();
            st.draw();
        };
        im.onerror = () => { st.maskImg = null; };
        im.src = url;
    };

    // Own source preview: combo image_name is served by /view?type=input; an
    // absolute custom_path is read by the server on Queue, so before the run we
    // only announce it and let the server preview take over afterwards.
    // Превью своего источника: комбо image_name отдаётся через /view?type=input;
    // абсолютный custom_path читает сервер на Queue, поэтому до прогона только
    // сообщаем о нём, а после прогона превью приходит с сервера.
    st.sourceKey = () => {
        const cp = String(st.vals.custom_path || "").trim();
        const name = String(st.vals.image_name || "").trim();
        return cp ? "path:" + cp : (name ? "name:" + name : "");
    };

    st.loadOwnSource = () => {
        const cp = String(st.vals.custom_path || "").trim();
        if (cp) {
            st.img = null;
            st.updateInfo();
            st.draw();
            st.flash("📂 custom_path задан — превью появится после Queue");
            return;
        }
        const name = String(st.vals.image_name || "").trim();
        if (name) {
            const parts = name.split("/");
            const file = parts.pop();
            const sub = parts.join("/");
            const url = "/view?filename=" + encodeURIComponent(file) + "&type=input"
                + (sub ? "&subfolder=" + encodeURIComponent(sub) : "");
            st.loadImage(api.apiURL(url), 0, 0);
        }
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
                st.maskSrc = String(data.mask_src || "none");
                st.setImageSize(data.w, data.h);
                if (data.stamp !== st.stamp) {
                    st.stamp = data.stamp;
                    st.loadImage(api.apiURL(data.image), data.w, data.h);
                    st.loadMask(api.apiURL(data.mask));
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
        let changed = false;
        for (const w of node.widgets || []) {
            if (w === st.dw) continue;
            const want = hide.has(w.name) && !linked.has(w.name);
            if (w.__agi_hidden !== want) changed = true;
            w.__agi_hidden = want;
            setHidden(w, want);
            if (w.name === "$$canvas-image-preview") setHidden(w, true);
        }
        if (changed && st.ready) st.ensureMinHeight();
    };

    st.checkSignature = () => {
        const sig = JSON.stringify(values(node));
        if (sig === st.lastSig) return;
        st.lastSig = sig;
        st.vals = values(node);
        st.updateInfo();
        st.draw();
        if (kind === "stitch") return;
        const src = upstreamImage(node);
        if (src) {
            if (st.lastSrcKey !== "upstream") {
                st.lastSrcKey = "upstream";
                st.loadImage(src.url, 0, 0);
            }
            return;
        }
        const key = st.sourceKey();
        if (key && key !== st.lastSrcKey) {
            st.lastSrcKey = key;
            st.loadOwnSource();
        }
    };

    let dragDepth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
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
        const files = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
        st.updateInfo();
        if (!files.length) return;
        e.preventDefault();
        e.stopPropagation();
        const file = files[0];
        if (file.type && file.type.startsWith("image/")) st.doUpload(file);
        else st.flash("❌ Только изображения");
    });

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
        st.applyLayout();
        st.resizeCanvas();
        st.persistSize();
    };

    const origDraw = node.onDrawForeground;
    node.onDrawForeground = function (c) {
        st.lastClassicDraw = Date.now();
        if (origDraw) origDraw.apply(this, arguments);
        if (this.flags && this.flags.collapsed) return;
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
        st.maskDirty = true;
        st.boxKey = "";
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
            if (st.strokes.length) st.exportPaint();
        }, RESTORE_LOCK_MS));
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
            }
        }, "drag");
        for (const t of st.timers) safe(() => window.clearTimeout(t), "timer");
        safe(() => window.clearTimeout(st.liveTimer), "live timer");
        safe(() => window.clearTimeout(st.flashTimer), "flash timer");
        safe(() => { if (st.ro) st.ro.disconnect(); }, "ro");
        safe(() => st.persistSize(), "size persist");
        if (origRemoved) return origRemoved.apply(this, arguments);
        return undefined;
    };

    node.hideOutputImages = true;
    for (const w of node.widgets || []) {
        if (w.name === "$$canvas-image-preview") setHidden(w, true);
        if (MARGIN_WIDGETS.includes(w.name) || CANVAS_WIDGETS.includes(w.name)) continue;
        if (w.type === "number" && w.options && !Number.isFinite(Number(w.options.step2))) {
            const step = Number(w.options.step) > 0 ? Number(w.options.step) / 10 : 1;
            w.options.step2 = step > 0 ? step : 1;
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
    }, "init size"), 0));
    if (kind !== "stitch") {
        const src = upstreamImage(node);
        if (src) {
            st.lastSrcKey = "upstream";
            st.loadImage(src.url, 0, 0);
        } else {
            const key = st.sourceKey();
            if (key) {
                st.lastSrcKey = key;
                st.loadOwnSource();
            }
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