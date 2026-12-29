// ==============================================================================
// AGSoft_Mask.js
// JS extension for 🎭AGSoft Mask Preview, 🎭AGSoft Mask Preview Plus,
// 🖼️🎭AGSoft Image / Mask Overlay.
// JS-расширение для 🎭AGSoft Mask Preview, 🎭AGSoft Mask Preview Plus,
// 🖼️🎭AGSoft Image / Mask Overlay.
//
// ⚡ Plus edits (invert, binary, threshold) live in REAL hidden widgets: the
//   panel writes them, the run reads them, so mask_processed matches the
//   viewport exactly and the core cache stays deterministic. A linked widget
//   is never hidden and never overwritten by the panel.
//   Правки Plus (invert, binary, threshold) живут в НАСТОЯЩИХ скрытых виджетах:
//   панель пишет их, прогон читает, поэтому mask_processed совпадает с viewport,
//   а кэш ядра детерминирован. Подключённый виджет не скрывается и не перезаписывается.
// ⚡ Overlay tint (colour, opacity, on/off) works the same way on the Overlay
//   node; overlay_color stays a visible hex field, the palette mirrors Outpaint.
//   Тинт Overlay (цвет, прозрачность, вкл/выкл) устроен так же на ноде Overlay;
//   overlay_color остаётся видимым hex-полем, палитра повторяет Outpaint.
// ⚡ Delivery copies AGSoft_Inpaint: per-node state polled once per second plus
//   an immediate refresh on executed; own /agsoft/mask/file route with a single
//   /view fallback. The baked overlay uses the run's tint; live viewport edits
//   re-tint client-side (L mask, RED into ALPHA, source-in rgba).
//   Доставка как в AGSoft_Inpaint: состояние по ноде раз в секунду + мгновенно
//   по executed; свой роут /agsoft/mask/file с однократным фолбэком /view.
//   Запечённый overlay использует тинт прогона; живые правки перекрашиваются
//   на клиенте (L-маска, RED в ALPHA, source-in rgba).
// ⚡ Size engine 1:1 with AGSoft_Inpaint.js; setSizeForImage intercepted; Vue
//   never gets px heights; single picture, batch arrows, no scrubber.
//   Размерный движок 1:1 с AGSoft_Inpaint.js; setSizeForImage перехвачен; Vue
//   не получает px-высот; одна картинка, стрелки батча, без скраббера.
//
// Author: AGSoft
// Date: 29.12.2026
// ==============================================================================
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Mask] JS extension loaded v12.29r10 "
    + "(overlay rename, Plus widget-synced dual outputs)");

const KINDS = {
    AGSoftMaskPreview: "mask",
    AGSoftMaskPreviewPlus: "plus",
    AGSoftImageMaskPreview: "combo",
};
const STATE_V = 10;
const PAD = 6;
const BAR_H = 26;
const PAL_H = 18;
const GAP = 6;
const STATUS_H = 20;
const HIST_H = 30;
const MIN_STAGE_H = 96;
const BOTTOM_GAP = 18;
const MAX_EXTRA = 1600;
const INITIAL_EXTRA = 300;
const Y_OFF = -9999;
const RESTORE_TICKS = [0, 60, 180, 420];
const RESTORE_LOCK_MS = 1200;
const DEF_COLOR = "#ff2626";
const DEF_ALPHA = 0.45;
// Outpaint palette + the default tint first, so the active ring has a home.
// Палитра Outpaint + дефолтный тинт первым, чтобы активному кольцу было место.
const PALETTE = [
    DEF_COLOR,
    "#000000", "#141414", "#2b2b2b", "#404040", "#606060", "#808080",
    "#a0a0a0", "#c0c0c0", "#e0e0e0", "#ffffff", "#f5e6c8", "#8b5a2b",
    "#800000", "#ff0000", "#ff7f00", "#ffd700", "#ffff00", "#808000",
    "#00ff00", "#008000", "#00ffff", "#008080", "#0000ff", "#000080",
    "#8a2be2", "#ff00ff",
];
const TINT_WIDGETS = ["overlay_enabled", "overlay_opacity"];
const PLUS_WIDGETS = ["invert", "binary", "threshold"];
const CFG = {
    mask: {
        minNodeW: 280,
        minPanel: PAD * 2 + MIN_STAGE_H + GAP + STATUS_H,
        vueMin: Math.max(64, PAD * 2 + 44 + GAP + STATUS_H),
        collapsedPanel: PAD * 2 + STATUS_H,
    },
    plus: {
        minNodeW: 360,
        minPanel: PAD * 2 + BAR_H + GAP + MIN_STAGE_H + GAP + STATUS_H,
        vueMin: PAD * 2 + BAR_H + GAP + 44 + GAP + STATUS_H,
        collapsedPanel: PAD * 2 + BAR_H + GAP + STATUS_H,
    },
    combo: {
        minNodeW: 360,
        minPanel: PAD * 2 + BAR_H + GAP + PAL_H + GAP + MIN_STAGE_H + GAP + STATUS_H,
        vueMin: PAD * 2 + BAR_H + GAP + PAL_H + GAP + 44 + GAP + STATUS_H,
        collapsedPanel: PAD * 2 + BAR_H + GAP + STATUS_H,
    },
};

const livePanels = new Set();
const dirty = new Set();
const drag = { st: null, kind: "", slider: null, x: 0, y: 0 };
let rafPending = false;
let globalBound = false;
let stylesDone = false;
let tickTimer = 0;
let tickPhase = 0;


function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Mask] " + label + " skipped:", e);
        return null;
    }
}


const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);


function el(tag, cls) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    return e;
}


function hexRGB(hex) {
    const h = String(hex || DEF_COLOR).replace("#", "");
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}


function normHex(text) {
    let s = String(text || "").trim().replace(/^#/, "").toLowerCase();
    if (s.length === 3) s = s.split("").map((c) => c + c).join("");
    return /^[0-9a-f]{6}$/.test(s) ? "#" + s : null;
}


function injectStyles() {
    if (stylesDone) return;
    stylesDone = true;
    const s = el("style");
    s.id = "agsoft-mask-style";
    s.textContent =
        `.agsm-panel{box-sizing:border-box;width:100%;min-height:0;padding:${PAD}px;display:flex;`
        + `flex-direction:column;gap:${GAP}px;overflow:hidden;background:#0d0f13;border:1px solid #22303a;`
        + `border-radius:8px;font:600 11px system-ui;color:#d7e3ec;user-select:none;-webkit-user-select:none;}`
        + `.agsm-panel *{box-sizing:border-box;}`
        + `.agsm-mask{pointer-events:none;}`
        + `.agsm-plus{pointer-events:auto;touch-action:none;cursor:crosshair;}`
        + `.agsm-plus.dragging{cursor:grabbing;}`
        + `.agsm-combo{pointer-events:none;}`
        + `.agsm-combo .agsm-toolbar,.agsm-combo .agsm-nav,.agsm-combo .agsm-pal{pointer-events:auto;}`
        + `.agsm-mask .agsm-nav{pointer-events:auto;}`
        + `.agsm-toolbar{flex:0 0 ${BAR_H}px;height:${BAR_H}px;display:flex;align-items:center;gap:4px;`
        + `min-width:0;overflow:hidden;white-space:nowrap;}`
        + `.agsm-btn{height:20px;padding:0 7px;border-radius:5px;border:1px solid #2b3a42;background:#1a242d;`
        + `color:#cfe0ea;font:600 10px system-ui;cursor:pointer;pointer-events:auto;flex:0 0 auto;}`
        + `.agsm-btn:hover{border-color:#7fd4ff;color:#fff;}`
        + `.agsm-btn:focus-visible{outline:1px solid #7fd4ff;outline-offset:1px;}`
        + `.agsm-btn.active{background:linear-gradient(135deg,#173a4a,#1d5a74);border-color:#7fd4ff;color:#eaf7ff;}`
        + `.agsm-btn.disabled,.agsm-slider.disabled{opacity:.35;pointer-events:none;}`
        + `.agsm-spoiler{width:20px;padding:0;display:inline-flex;align-items:center;justify-content:center;}`
        + `.agsm-spoiler::before{content:"";width:0;height:0;border-left:5px solid transparent;`
        + `border-right:5px solid transparent;border-top:6px solid currentColor;transition:transform .15s;}`
        + `.agsm-panel.collapsed .agsm-spoiler::before{transform:rotate(-90deg);}`
        + `.agsm-pal{flex:0 0 ${PAL_H}px;height:${PAL_H}px;display:flex;gap:2px;min-width:0;overflow:hidden;}`
        + `.agsm-pal-sw{flex:1 1 auto;min-width:6px;border:1px solid #2a2f36;border-radius:3px;cursor:pointer;`
        + `padding:0;pointer-events:auto;transition:transform .1s,border-color .1s;}`
        + `.agsm-pal-sw:hover{transform:translateY(-1px);border-color:#8fa3ad;}`
        + `.agsm-pal-sw.active{border-color:#7fd4ff;box-shadow:0 0 0 1px #7fd4ff inset;}`
        + `.agsm-pal-sw.disabled{opacity:.35;pointer-events:none;}`
        + `.agsm-slider{display:flex;align-items:center;gap:4px;flex:1 1 60px;min-width:50px;overflow:hidden;}`
        + `.agsm-slider-label{color:#7d8fa0;flex:0 0 auto;}`
        + `.agsm-slider-value{color:#7fd4ff;flex:0 0 auto;min-width:34px;text-align:right;`
        + `font-variant-numeric:tabular-nums;}`
        + `.agsm-track{position:relative;flex:1 1 40px;min-width:28px;height:16px;margin:0 5px;cursor:pointer;`
        + `touch-action:none;outline:none;pointer-events:auto;}`
        + `.agsm-track:focus-visible{box-shadow:0 0 0 1px #7fd4ff;border-radius:4px;}`
        + `.agsm-rail{position:absolute;left:0;right:0;top:50%;height:4px;margin-top:-2px;border-radius:2px;`
        + `background:#2b3a42;pointer-events:none;}`
        + `.agsm-fill{position:absolute;left:0;top:50%;height:4px;margin-top:-2px;width:0%;border-radius:2px;`
        + `pointer-events:none;background:linear-gradient(90deg,#3d6b7d,#7fd4ff);}`
        + `.agsm-thumb{position:absolute;top:50%;left:0%;width:10px;height:10px;margin:-5px 0 0 -5px;`
        + `border-radius:50%;background:#7fd4ff;pointer-events:none;transition:transform .12s ease;}`
        + `.agsm-track:hover .agsm-thumb,.agsm-track:focus-visible .agsm-thumb{transform:scale(1.25);}`
        + `.agsm-stage{position:relative;flex:1 1 auto;min-height:0;overflow:hidden;border-radius:6px;`
        + `background:#0a0c10;}`
        + `.agsm-canvas{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;}`
        + `.agsm-nav{position:absolute;top:50%;transform:translateY(-50%);width:22px;height:30px;border-radius:5px;`
        + `border:1px solid #2b3a42;background:rgba(13,17,23,.78);cursor:pointer;z-index:2;display:flex;`
        + `align-items:center;justify-content:center;}`
        + `.agsm-nav:hover{border-color:#7fd4ff;}`
        + `.agsm-nav.prev{left:6px;}`
        + `.agsm-nav.next{right:6px;}`
        + `.agsm-nav::before{content:"";width:0;height:0;border-top:5px solid transparent;`
        + `border-bottom:5px solid transparent;}`
        + `.agsm-nav.prev::before{border-right:7px solid #7fd4ff;}`
        + `.agsm-nav.next::before{border-left:7px solid #7fd4ff;}`
        + `.agsm-status{flex:0 0 ${STATUS_H}px;width:100%;height:${STATUS_H}px;min-height:${STATUS_H}px;`
        + `max-height:${STATUS_H}px;line-height:${STATUS_H}px;overflow:hidden;white-space:nowrap;`
        + `text-overflow:ellipsis;pointer-events:none;font:600 11px system-ui;font-variant-numeric:tabular-nums;`
        + `text-align:center;color:#9fb4c4;}`
        + `.agsm-status.warn{color:#ffb84d;}`
        + `.agsm-status.err{color:#ff3b5c;}`
        + `.agsm-status.ok{color:#3bff8a;}`
        + `.agsm-panel.collapsed .agsm-stage,.agsm-panel.collapsed .agsm-pal{display:none;}`;
    document.head.appendChild(s);
}


function insideRect(r, x, y) {
    return !!r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}


function zeroSize() {
    return [0, -4];
}


function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__agsm_cs")) {
            w.__agsm_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = zeroSize;
    } else if (Object.prototype.hasOwnProperty.call(w, "__agsm_cs")) {
        if (w.__agsm_cs) w.computeSize = w.__agsm_cs;
        else delete w.computeSize;
        delete w.__agsm_cs;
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


// The core preview must never paint over the DOM panel nor reserve any space.
// Core-превью не рисует поверх DOM-панели и не резервирует место.
function hidePreview(w) {
    setHidden(w, true);
    if (!Object.prototype.hasOwnProperty.call(w, "__agsm_draw")) {
        w.__agsm_draw = typeof w.drawWidget === "function" ? w.drawWidget : null;
        w.drawWidget = function () {};
    }
}


function isCorePreview(w) {
    return !!w && (w.name === "$$canvas-image-preview" || w.type === "preview");
}


function linkedNames(node) {
    const set = new Set();
    for (const inp of node.inputs || []) {
        if (inp && inp.link != null) set.add(inp.name);
    }
    return set;
}


function findWidget(node, name) {
    return (node.widgets || []).find((w) => w.name === name) || null;
}


// A linked widget belongs to the graph: the panel must not overwrite it.
// Подключённый виджет принадлежит графу: панель не должна его перезаписывать.
function setWidget(node, name, value) {
    const w = findWidget(node, name);
    if (!w || w.value === value) return false;
    if (linkedNames(node).has(name)) return false;
    w.value = value;
    if (typeof w.callback === "function") safe(() => w.callback(value), "widget callback");
    return true;
}


function applyVisibility(st) {
    const node = st.node;
    node.hideOutputImages = true;
    const linked = st.kind === "mask" ? null : linkedNames(node);
    for (const w of node.widgets || []) {
        if (w === st.dw) continue;
        if (isCorePreview(w)) {
            hidePreview(w);
            continue;
        }
        if (linked && st.kind === "combo" && TINT_WIDGETS.includes(w.name)) {
            setHidden(w, !linked.has(w.name));
        }
        if (linked && st.kind === "plus" && PLUS_WIDGETS.includes(w.name)) {
            setHidden(w, !linked.has(w.name));
        }
    }
}


function viewURL(file) {
    const p = new URLSearchParams({
        filename: file.filename,
        subfolder: file.subfolder || "",
        type: file.type || "temp",
    });
    return api.apiURL("/view?" + p.toString());
}


function fileURL(st, kind, index) {
    return api.apiURL("/agsoft/mask/file?node_id=" + encodeURIComponent(st.node.id)
        + "&kind=" + kind + "&index=" + index + "&token=" + encodeURIComponent(st.token || ""));
}


// One load per slot: the own route is primary, /view is a single fallback.
// Одна загрузка на слот: свой роут основной, /view — однократный фолбэк.
function loadSlot(st, kind, index, entry, seq) {
    const e = { img: new Image(), ready: false, error: false, triedAlt: false,
        alt: entry ? viewURL(entry) : "" };
    e.img.onload = () => {
        if (seq !== st.loadSeq || st.dead) return;
        e.ready = true;
        requestDraw(st);
        updateStatus(st);
    };
    e.img.onerror = () => {
        if (seq !== st.loadSeq || st.dead) return;
        if (e.alt && !e.triedAlt) {
            e.triedAlt = true;
            e.img.src = e.alt;
            return;
        }
        e.error = true;
        requestDraw(st);
        updateStatus(st);
    };
    e.img.src = st.token ? fileURL(st, kind, index) : (e.alt || fileURL(st, kind, index));
    return e;
}


function applyMeta(st, meta) {
    if (!meta || !meta.kind) return;
    if (meta.stamp && meta.stamp === st.stamp && st.meta) return;
    const prevPreview = st.meta && st.meta.preview;
    st.stamp = num(meta.stamp, 0);
    st.token = String(meta.token || "");
    st.meta = meta;
    st.count = Math.max(0, num(meta.count, 0));
    st.index = clamp(st.index, 0, Math.max(0, st.count - 1));
    st.waiting = false;
    st.hoverPx = null;
    st.loadSeq++;
    const seq = st.loadSeq;
    const maskEntries = meta.mask_files || [];
    const imageEntries = meta.image_files || [];
    const overEntries = meta.overlay_files || [];
    st.images = { image: [], mask: [], overlay: [] };
    for (let i = 0; i < st.count; i++) {
        st.images.mask.push(loadSlot(st, "mask", i, maskEntries[i], seq));
        if (st.kind === "combo") {
            st.images.image.push(loadSlot(st, "image", i, imageEntries[i], seq));
            if (meta.has_overlay) {
                st.images.overlay.push(loadSlot(st, "overlay", i, overEntries[i], seq));
            }
        }
    }
    // node.imgs stays real so MaskEditor and the node menu keep working.
    // node.imgs остаётся настоящим: MaskEditor и меню ноды продолжают работать.
    const primary = st.kind === "combo" ? st.images.image : st.images.mask;
    st.node.imgs = primary.map((e) => e.img);
    st.node.imageIndex = 0;
    st.pixCache.clear();
    st.procCache.clear();
    st.alphaCache.clear();
    st.tintCache.clear();
    if (!prevPreview || !meta.preview
        || prevPreview[0] !== meta.preview[0] || prevPreview[1] !== meta.preview[1]) {
        st.zoom = 1;
        st.panX = 0;
        st.panY = 0;
    }
    const slim = { ...meta, hist: st.kind === "plus" ? meta.hist : null, v: STATE_V };
    st.node.properties.agsoft_mask_state10 = slim;
    applyVisibility(st);
    safe(() => st.applyLayout(), "post-run layout");
    refreshControls(st);
    updateStatus(st);
    requestDraw(st);
    flash(st, "✓ updated / обновлено", 900);
    st.node.setDirtyCanvas(true, true);
}


// Inpaint-exact: the opaque L mask carries the value in RED; rebuild ALPHA.
// Точный путь Inpaint: непрозрачная L-маска держит значение в RED; строим ALPHA.
function maskAlpha(st, e) {
    const url = e.img.src;
    const hit = st.alphaCache.get(url);
    if (hit) return hit;
    const iw = e.img.naturalWidth, ih = e.img.naturalHeight;
    const cv = el("canvas");
    cv.width = iw;
    cv.height = ih;
    const cx = cv.getContext("2d", { willReadFrequently: true });
    cx.drawImage(e.img, 0, 0);
    const id = cx.getImageData(0, 0, iw, ih);
    const d = id.data;
    for (let i = 0; i < d.length; i += 4) {
        const v = d[i];
        d[i] = 255;
        d[i + 1] = 255;
        d[i + 2] = 255;
        d[i + 3] = v;
    }
    cx.putImageData(id, 0, 0);
    st.alphaCache.set(url, cv);
    while (st.alphaCache.size > 6) st.alphaCache.delete(st.alphaCache.keys().next().value);
    return cv;
}


// Inpaint-exact tint: source-in rgba fill over the ALPHA mask, opacity baked in.
// Точный тинт Inpaint: заливка source-in rgba поверх ALPHA-маски, прозрачность внутри.
function tinted(st, e) {
    const key = e.img.src + "|" + st.ovColor + "|" + st.ovOpacity.toFixed(4);
    const hit = st.tintCache.get(key);
    if (hit) return hit;
    const alpha = maskAlpha(st, e);
    const cv = el("canvas");
    cv.width = alpha.width;
    cv.height = alpha.height;
    const cx = cv.getContext("2d");
    cx.drawImage(alpha, 0, 0);
    cx.globalCompositeOperation = "source-in";
    const [r, g, b] = hexRGB(st.ovColor);
    cx.fillStyle = "rgba(" + r + "," + g + "," + b + "," + clamp(st.ovOpacity, 0, 1) + ")";
    cx.fillRect(0, 0, cv.width, cv.height);
    cx.globalCompositeOperation = "source-over";
    st.tintCache.set(key, cv);
    while (st.tintCache.size > 10) st.tintCache.delete(st.tintCache.keys().next().value);
    return cv;
}


// A tint with no ink must never silently replace the overlay: fall back instead.
// Тинт без чернил не должен молча подменять overlay: вместо этого откат.
function overlayHasInk(cv) {
    if (typeof cv.__agsmInk === "boolean") return cv.__agsmInk;
    let ok = false;
    try {
        const g = cv.getContext("2d", { willReadFrequently: true });
        const d = g.getImageData(0, 0, cv.width, cv.height).data;
        for (let i = 3; i < d.length; i += 16) {
            if (d[i] > 0) {
                ok = true;
                break;
            }
        }
    } catch (e) {
        console.debug("[AGSoft Mask] tint probe unavailable:", e);
        ok = false;
    }
    cv.__agsmInk = ok;
    return ok;
}


function getPixels(st, e) {
    const url = e.img.src;
    const hit = st.pixCache.get(url);
    if (hit) return hit;
    const iw = e.img.naturalWidth, ih = e.img.naturalHeight;
    const cv = el("canvas");
    cv.width = iw;
    cv.height = ih;
    const cx = cv.getContext("2d", { willReadFrequently: true });
    cx.drawImage(e.img, 0, 0);
    const rec = { data: cx.getImageData(0, 0, iw, ih).data, w: iw, h: ih };
    st.pixCache.set(url, rec);
    while (st.pixCache.size > 4) st.pixCache.delete(st.pixCache.keys().next().value);
    return rec;
}


// Binary cut THEN invert — the exact order of the Python mask_processed output.
// Срез, ЗАТЕМ инверсия — точный порядок выхода mask_processed в Python.
function processed(st, e) {
    const key = e.img.src + "|" + (st.binary ? st.threshold.toFixed(4) : "g")
        + "|" + (st.invert ? 1 : 0);
    const hit = st.procCache.get(key);
    if (hit) return hit;
    const px = getPixels(st, e);
    const cv = el("canvas");
    cv.width = px.w;
    cv.height = px.h;
    const cx = cv.getContext("2d");
    const id = new ImageData(new Uint8ClampedArray(px.data), px.w, px.h);
    const d = id.data;
    const thr = Math.round(st.threshold * 255);
    for (let i = 0; i < d.length; i += 4) {
        let v = d[i];
        if (st.binary) v = v >= thr ? 255 : 0;
        if (st.invert) v = 255 - v;
        d[i] = v;
        d[i + 1] = v;
        d[i + 2] = v;
        d[i + 3] = 255;
    }
    cx.putImageData(id, 0, 0);
    st.procCache.set(key, cv);
    while (st.procCache.size > 8) st.procCache.delete(st.procCache.keys().next().value);
    return cv;
}


function requestDraw(st) {
    if (st.dead) return;
    dirty.add(st);
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
        rafPending = false;
        for (const s of dirty) safe(() => draw(s), "draw");
        dirty.clear();
    });
}


function fitRect(iw, ih, x, y, w, h) {
    const s = Math.min(w / iw, h / ih);
    const dw = iw * s, dh = ih * s;
    return { x: x + (w - dw) / 2, y: y + (h - dh) / 2, w: dw, h: dh, s };
}


function hint(st, ctx, w, h, text) {
    ctx.fillStyle = "#7d8fa0";
    ctx.font = "600 12px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, w / 2, h / 2, Math.max(40, w - 16));
}


function slotState(e) {
    if (!e) return "none";
    if (e.ready) return "ready";
    if (e.error) return "error";
    return "pending";
}


function drawHistogram(st, ctx, w, h) {
    const hist = st.meta && st.meta.hist && st.meta.hist[st.index];
    if (!hist) return;
    const buckets = 64;
    const per = 256 / buckets;
    const sums = new Array(buckets).fill(0);
    let peak = 1;
    for (let i = 0; i < 256; i++) {
        const b = Math.min(buckets - 1, Math.floor(i / per));
        sums[b] += hist[i];
        if (sums[b] > peak) peak = sums[b];
    }
    const top = h - HIST_H;
    ctx.fillStyle = "rgba(10, 14, 18, 0.82)";
    ctx.fillRect(0, top, w, HIST_H);
    const bw = w / buckets;
    for (let b = 0; b < buckets; b++) {
        const v = sums[b] / peak;
        const bh = Math.max(sums[b] > 0 ? 2 : 0, Math.round(v * (HIST_H - 8)));
        const hue = 190 + (b / buckets) * 130;
        ctx.fillStyle = "hsla(" + hue.toFixed(0) + ", 80%, 60%, 0.85)";
        ctx.fillRect(b * bw + 0.5, h - 3 - bh, Math.max(1, bw - 1), bh);
    }
    const tx = clamp(st.threshold, 0, 1) * w;
    ctx.strokeStyle = "#ffb020";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tx, top + 2);
    ctx.lineTo(tx, h - 2);
    ctx.stroke();
    ctx.fillStyle = "#ffb020";
    ctx.font = "600 9px system-ui";
    ctx.textAlign = tx > w - 40 ? "right" : "left";
    ctx.textBaseline = "top";
    ctx.fillText("T " + st.threshold.toFixed(2), tx + (tx > w - 40 ? -4 : 4), top + 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
}


function draw(st) {
    const cv = st.canvas;
    if (!cv || !st.ctx || st.collapsed) return;
    const w = st.stage.clientWidth, h = st.stage.clientHeight;
    if (w < 4 || h < 4) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
    if (cv.width !== bw || cv.height !== bh) {
        cv.width = bw;
        cv.height = bh;
    }
    const ctx = st.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#0a0c10";
    ctx.fillRect(0, 0, w, h);
    if (!st.meta || st.count < 1) {
        hint(st, ctx, w, h, "No data — run / Нет данных — запусти");
        return;
    }
    if (st.kind === "combo") drawCombo(st, ctx, w, h);
    else drawSingle(st, ctx, w, h);
}


function drawSingle(st, ctx, w, h) {
    const e = st.images.mask[st.index];
    const state = slotState(e);
    if (state !== "ready") {
        hint(st, ctx, w, h, state === "error"
            ? "Preview expired — run again / Превью истекло — запусти снова"
            : "… loading / загрузка");
        return;
    }
    const showHist = st.kind === "plus";
    const areaH = showHist ? Math.max(24, h - HIST_H) : h;
    const iw = e.img.naturalWidth || 1, ih = e.img.naturalHeight || 1;
    let src = e.img;
    if (st.binary || st.invert) {
        // A pixel-op failure must never blank the viewer: fall back to the raw PNG.
        // Сбой попиксельной операции не должен гасить вьювер: фолбэк на сырой PNG.
        src = safe(() => processed(st, e), "mask view") || e.img;
    }
    const fit = Math.min(w / iw, areaH / ih);
    st.fitScale = fit;
    const scale = st.kind === "plus" ? fit * st.zoom : fit;
    const dw = iw * scale, dh = ih * scale;
    const x = w / 2 + (st.kind === "plus" ? st.panX : 0) - dw / 2;
    const y = areaH / 2 + (st.kind === "plus" ? st.panY : 0) - dh / 2;
    ctx.imageSmoothingEnabled = scale <= 1.5;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, x, y, dw, dh);
    st.viewRect = { x, y, w: dw, h: dh, iw, ih, areaH };
    if (showHist) drawHistogram(st, ctx, w, h);
}


// One picture, mask painted over it. The baked frame uses the RUN's tint, so
// the fast path compares against meta, not against the module defaults.
// Одна картинка, маска поверх. Запечённый кадр использует тинт ПРОГОНА, поэтому
// быстрый путь сравнивает с meta, а не с дефолтами модуля.
function drawCombo(st, ctx, w, h) {
    const ei = st.images.image[st.index];
    const em = st.meta.mask_count > 0 ? st.images.mask[st.index] : null;
    const eo = st.meta.has_overlay ? st.images.overlay[st.index] : null;
    const imgState = slotState(ei);
    if (imgState !== "ready") {
        hint(st, ctx, w, h, imgState === "error"
            ? "Preview expired — run again / Превью истекло — запусти снова"
            : "… loading / загрузка");
        return;
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    const iw = ei.img.naturalWidth || 1, ih = ei.img.naturalHeight || 1;
    const r = fitRect(iw, ih, 0, 0, w, h);
    ctx.drawImage(ei.img, r.x, r.y, r.w, r.h);
    st.overlayFallback = false;
    const maskReady = slotState(em) === "ready";
    const overReady = slotState(eo) === "ready";
    if (maskReady && st.overlay && st.ovOpacity > 0.001) {
        const runColor = normHex(st.meta.overlay_color) || DEF_COLOR;
        const runAlpha = num(st.meta.overlay_alpha, DEF_ALPHA);
        const exact = st.ovColor === runColor && Math.abs(st.ovOpacity - runAlpha) < 0.005;
        let drawn = false;
        if (exact && overReady) {
            ctx.drawImage(eo.img, r.x, r.y, r.w, r.h);
            drawn = true;
        }
        if (!drawn) {
            const tint = safe(() => tinted(st, em), "overlay tint");
            if (tint && overlayHasInk(tint)) {
                ctx.drawImage(tint, r.x, r.y, r.w, r.h);
                drawn = true;
            }
        }
        if (!drawn && overReady) {
            ctx.globalAlpha = clamp(st.ovOpacity / Math.max(0.01, runAlpha), 0, 1);
            ctx.drawImage(eo.img, r.x, r.y, r.w, r.h);
            ctx.globalAlpha = 1;
            st.overlayFallback = true;
        }
        if (!drawn && !overReady) {
            ctx.globalAlpha = clamp(st.ovOpacity, 0, 1);
            ctx.drawImage(em.img, r.x, r.y, r.w, r.h);
            ctx.globalAlpha = 1;
            st.overlayFallback = true;
        }
    }
    st.viewRect = r;
}


// Coverage describes the DISPLAYED mask: with invert on, white is below T.
// Coverage описывает ПОКАЗАННУЮ маску: при инверсии белое — ниже порога.
function coverage(st) {
    const hist = st.meta && st.meta.hist && st.meta.hist[st.index];
    if (!hist) return null;
    let total = 0, cov = 0;
    const thr = Math.round(st.threshold * 255);
    for (let i = 0; i < 256; i++) {
        total += hist[i];
        if (i >= thr) cov += hist[i];
    }
    if (total <= 0) return null;
    const c = cov / total;
    return st.invert ? 1 - c : c;
}


function softNow(st) {
    const s = st.meta && st.meta.soft && st.meta.soft[st.index];
    return num(s, 0);
}


// The outputs bake the edits only on a run: a live viewport change shows a
// Queue hint until the next execution catches up.
// Выходы запекают правки только на прогоне: живая правка показывает подсказку
// Queue, пока следующий прогон не догонит.
function pendingPlus(st) {
    const m = st.meta;
    if (!m || m.kind !== "plus") return false;
    const rb = m.binary === undefined ? false : !!m.binary;
    const ri = m.invert === undefined ? false : !!m.invert;
    const rt = num(m.threshold, 0.5);
    return !!st.binary !== rb || !!st.invert !== ri || Math.abs(st.threshold - rt) > 0.0005;
}


function pendingCombo(st) {
    const m = st.meta;
    if (!m || m.kind !== "combo" || !m.mask_count) return false;
    const runColor = normHex(m.overlay_color) || DEF_COLOR;
    const runAlpha = num(m.overlay_alpha, DEF_ALPHA);
    const runOn = m.overlay_enabled !== false;
    return st.ovColor !== runColor
        || Math.abs(st.ovOpacity - runAlpha) > 0.004
        || !!st.overlay !== runOn;
}


function statusText(st) {
    if (st.flash && Date.now() < st.flash.until) return st.flash.text;
    if (st.waiting) return "… waiting / ожидание";
    if (!st.meta) return "No data — run / Нет данных — запусти";
    const m = st.meta;
    let s = (st.count > 1 ? (st.index + 1) + "/" + st.count + " · " : "") + (m.display || "");
    if (st.kind === "plus") {
        const rec = m.stats && m.stats[st.index];
        if (rec) s += " · μ " + rec.mean.toFixed(3) + " · " + rec.min.toFixed(2) + "–" + rec.max.toFixed(2);
        const cov = coverage(st);
        if (cov != null) s += " · cov " + (cov * 100).toFixed(1) + "%";
        s += st.binary ? " · Bin t " + st.threshold.toFixed(2) : " · Gray";
        if (st.invert) s += " · inv";
        if (softNow(st) < 0.005) s += " · binary mask: T inert / бинарная: T не меняет вид";
        if (st.hoverPx != null) s += " · px " + st.hoverPx.toFixed(3);
        if (pendingPlus(st)) s += " · ⟳ Queue";
    }
    if (st.kind === "combo") {
        if (m.mask_count > 0 && m.mask_resized) {
            s += " · mask " + m.mask_width + "×" + m.mask_height + " → fit";
        }
        if (m.batch_mismatch) s += " · pairs " + m.count + " (" + m.image_total + "img/" + m.mask_total + "mask)";
        if (!m.mask_count) s += " · no mask / без маски";
        else if (st.overlay) {
            s += " · " + st.ovColor + " · overlay " + Math.round(st.ovOpacity * 100) + "%";
            if (st.overlayFallback) s += " · server tint / серверный тинт";
        } else s += " · mask off / маска выкл";
        if (pendingCombo(st)) s += " · ⟳ Queue";
    }
    if (m.truncated) s += " · truncated";
    return s;
}


function updateStatus(st) {
    if (!st.statusEl) return;
    const text = statusText(st);
    st.statusEl.textContent = text;
    st.statusEl.title = text;
    st.statusEl.className = "agsm-status"
        + (st.waiting ? " warn" : st.flash && Date.now() < st.flash.until ? " ok" : "");
}


function flash(st, text, ms) {
    st.flash = { text, until: Date.now() + ms };
    updateStatus(st);
    st.timers.push(setTimeout(() => {
        if (!st.dead && st.flash && Date.now() >= st.flash.until) {
            st.flash = null;
            updateStatus(st);
        }
    }, ms + 30));
}


function setSlider(sl, p) {
    const v = clamp(num(p, 0), 0, 1);
    sl.value = v;
    const pct = (v * 100).toFixed(2) + "%";
    sl.fill.style.width = pct;
    sl.thumb.style.left = pct;
    sl.track.setAttribute("aria-valuenow", String(Math.round(v * 1000)));
    if (sl.readout) sl.readout.textContent = sl.fmt ? sl.fmt(v) : v.toFixed(2);
}


function sliderFromEvent(sl, clientX) {
    const r = sl.track.getBoundingClientRect();
    if (r.width < 2) return;
    const p = clamp((clientX - r.left) / r.width, 0, 1);
    setSlider(sl, p);
    safe(() => sl.onChange(p), "slider change");
}


function makeSlider(st, label, value, fmt, onChange) {
    const wrap = el("div", "agsm-slider");
    const lab = el("span", "agsm-slider-label");
    lab.textContent = label;
    const track = el("div", "agsm-track");
    track.tabIndex = 0;
    track.setAttribute("role", "slider");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "1000");
    track.setAttribute("aria-label", label || "slider");
    const rail = el("div", "agsm-rail");
    const fill = el("div", "agsm-fill");
    const thumb = el("div", "agsm-thumb");
    track.append(rail, fill, thumb);
    const readout = el("span", "agsm-slider-value");
    wrap.append(lab, track, readout);
    const sl = { st, wrap, track, fill, thumb, readout, value, fmt, onChange };
    setSlider(sl, value);
    track.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        drag.st = st;
        drag.kind = "slider";
        drag.slider = sl;
        sliderFromEvent(sl, e.clientX);
        safe(() => track.setPointerCapture(e.pointerId), "capture");
    });
    track.addEventListener("lostpointercapture", () => {
        if (drag.st === st && drag.slider === sl) endDrag();
    });
    track.addEventListener("keydown", (e) => {
        let d = 0;
        if (e.key === "ArrowLeft" || e.key === "ArrowDown") d = -0.01;
        else if (e.key === "ArrowRight" || e.key === "ArrowUp") d = 0.01;
        else if (e.key === "Home") d = -1;
        else if (e.key === "End") d = 1;
        else return;
        e.preventDefault();
        e.stopPropagation();
        const p = clamp(sl.value + d, 0, 1);
        setSlider(sl, p);
        safe(() => sl.onChange(p), "slider key");
    });
    return sl;
}


function makeBtn(label, title, cls, onClick) {
    const b = el("button", "agsm-btn" + (cls ? " " + cls : ""));
    b.type = "button";
    if (label) b.textContent = label;
    if (title) b.title = title;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
        e.stopPropagation();
        safe(onClick, "button");
    });
    return b;
}


function widgetSig(st) {
    const node = st.node;
    if (st.kind === "plus") {
        const iv = findWidget(node, "invert");
        const bn = findWidget(node, "binary");
        const th = findWidget(node, "threshold");
        return JSON.stringify([iv ? !!iv.value : false, bn ? !!bn.value : false,
            th ? num(th.value, 0.5) : 0.5]);
    }
    const en = findWidget(node, "overlay_enabled");
    const co = findWidget(node, "overlay_color");
    const op = findWidget(node, "overlay_opacity");
    return JSON.stringify([en ? !!en.value : true, co ? String(co.value) : DEF_COLOR,
        op ? num(op.value, DEF_ALPHA) : DEF_ALPHA]);
}


// Widgets are the single source of truth: restore, typed values and workflow
// loads all flow through here into the viewport state.
// Виджеты — единственный источник правды: восстановление, вписанные значения
// и загрузка воркфлоу идут через сюда в состояние viewport.
function readWidgets(st) {
    if (st.kind === "mask") return;
    const node = st.node;
    if (st.kind === "plus") {
        const iv = findWidget(node, "invert");
        const bn = findWidget(node, "binary");
        const th = findWidget(node, "threshold");
        if (iv) st.invert = !!iv.value;
        if (bn) st.binary = !!bn.value;
        if (th) st.threshold = clamp(num(th.value, 0.5), 0, 1);
        if (st.thrSlider) setSlider(st.thrSlider, st.threshold);
    } else {
        const en = findWidget(node, "overlay_enabled");
        const co = findWidget(node, "overlay_color");
        const op = findWidget(node, "overlay_opacity");
        if (en) st.overlay = !!en.value;
        if (co) st.ovColor = normHex(co.value) || st.ovColor || DEF_COLOR;
        if (op) st.ovOpacity = clamp(num(op.value, DEF_ALPHA), 0, 1);
        if (st.opSlider) setSlider(st.opSlider, st.ovOpacity);
    }
    st.lastWidgetSig = widgetSig(st);
    refreshControls(st);
    updateStatus(st);
    requestDraw(st);
}


function writeWidgets(st) {
    if (st.kind === "plus") {
        setWidget(st.node, "invert", !!st.invert);
        setWidget(st.node, "binary", !!st.binary);
        setWidget(st.node, "threshold", st.threshold);
    } else if (st.kind === "combo") {
        setWidget(st.node, "overlay_enabled", !!st.overlay);
        setWidget(st.node, "overlay_color", st.ovColor);
        setWidget(st.node, "overlay_opacity", st.ovOpacity);
    }
    st.lastWidgetSig = widgetSig(st);
}


function checkWidgets(st) {
    if (st.kind === "mask") return;
    const node = st.node;
    const linked = linkedNames(node);
    if (st.kind === "combo") {
        const co = findWidget(node, "overlay_color");
        // An invalid typed hex is snapped back so the server never sees garbage.
        // Невалидный вписанный hex возвращается назад, чтобы сервер не видел мусор.
        if (co && !normHex(co.value) && !linked.has("overlay_color")) {
            setWidget(node, "overlay_color", st.ovColor);
        }
    } else {
        const th = findWidget(node, "threshold");
        if (th && !linked.has("threshold")) {
            const v = num(th.value, 0.5);
            if (v < 0 || v > 1) setWidget(node, "threshold", clamp(v, 0, 1));
        }
    }
    const sig = widgetSig(st);
    if (sig === st.lastWidgetSig) return;
    readWidgets(st);
}


function afterViewChange(st) {
    writeWidgets(st);
    refreshControls(st);
    requestDraw(st);
    updateStatus(st);
}


function setIndex(st, i) {
    if (st.count < 1) return;
    const idx = clamp(Math.round(i), 0, st.count - 1);
    if (idx === st.index) return;
    st.index = idx;
    st.hoverPx = null;
    refreshControls(st);
    requestDraw(st);
    updateStatus(st);
}


function toggleOverlay(st) {
    if (!st.meta || !st.meta.mask_count) return;
    st.overlay = !st.overlay;
    afterViewChange(st);
}


function applyCollapsed(st) {
    const node = st.node;
    st.panel.classList.toggle("collapsed", st.collapsed);
    node.properties.agsoft_collapsed = st.collapsed;
    if (!st.isVueMode()) {
        // Collapse shrinks the node to the bar; unfold restores the user height.
        // Свернуть — ужать ноду до бара; развернуть — вернуть пользовательскую высоту.
        if (st.collapsed) {
            st.uncollapsedH = node.size[1];
            const base = st.measureBase();
            const top = Math.max(0, base - st.cfg.minPanel);
            node.setSize([node.size[0], top + st.cfg.collapsedPanel + BOTTOM_GAP]);
        } else if (num(st.uncollapsedH, 0) > 0) {
            node.setSize([node.size[0], st.uncollapsedH]);
        }
        st.applyLayout();
    } else {
        st.syncVueBox();
    }
    refreshControls(st);
    node.setDirtyCanvas(true, true);
    requestDraw(st);
}


function buildToolbar(st) {
    const bar = el("div", "agsm-toolbar");
    const spoiler = makeBtn("", "Collapse / Свернуть", "agsm-spoiler", () => {
        st.collapsed = !st.collapsed;
        applyCollapsed(st);
    });
    bar.appendChild(spoiler);
    if (st.kind === "plus") {
        st.btnGray = makeBtn("Gray",
            "Grayscale: soft tones on screen AND on mask_processed (invert still applies).\n---\n"
            + "Оттенки серого: полутона на экране И на mask_processed (инверсия действует).",
            "", () => {
                st.binary = false;
                afterViewChange(st);
            });
        st.btnBin = makeBtn("Bin",
            "Binary: hard cut at T on screen AND on mask_processed.\n---\n"
            + "Бинарный: жёсткий срез по T на экране И на mask_processed.",
            "", () => {
                st.binary = true;
                afterViewChange(st);
            });
        st.btnInv = makeBtn("Inv",
            "Invert the view AND mask_processed (I).\n---\n"
            + "Инвертировать вид И mask_processed (I).",
            "", () => {
                st.invert = !st.invert;
                afterViewChange(st);
            });
        bar.append(st.btnGray, st.btnBin, st.btnInv);
        st.thrSlider = makeSlider(st, "T", st.threshold, (v) => v.toFixed(2), (p) => {
            st.threshold = Math.round(p * 100) / 100;
            afterViewChange(st);
        });
        bar.appendChild(st.thrSlider.wrap);
        bar.appendChild(makeBtn("Fit", "Fit view (Space/F) / Вписать (Space/F)", "", () => {
            st.zoom = 1;
            st.panX = 0;
            st.panY = 0;
            requestDraw(st);
        }));
        bar.appendChild(makeBtn("1:1", "Actual preview pixels (1) / Реальные пиксели превью (1)", "", () => {
            st.zoom = 1 / (st.fitScale || 1);
            st.panX = 0;
            st.panY = 0;
            requestDraw(st);
        }));
    }
    if (st.kind === "combo") {
        st.btnOverlay = makeBtn("Overlay", "Mask over image (O) / Маска поверх картинки (O)", "", () => {
            toggleOverlay(st);
        });
        bar.appendChild(st.btnOverlay);
        st.opSlider = makeSlider(st, "Op", st.ovOpacity, (v) => Math.round(v * 100) + "%", (p) => {
            st.ovOpacity = Math.round(p * 100) / 100;
            afterViewChange(st);
        });
        bar.appendChild(st.opSlider.wrap);
    }
    return bar;
}


// Outpaint-style palette row: every swatch writes overlay_color on click.
// Ряд палитры как в Outpaint: каждый образец пишет overlay_color по клику.
function buildPalette(st) {
    const row = el("div", "agsm-pal");
    st.swatches = [];
    for (const hex of PALETTE) {
        const b = el("button", "agsm-pal-sw");
        b.type = "button";
        b.style.background = hex;
        b.dataset.color = hex;
        b.title = "Overlay colour / Цвет overlay: " + hex;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            st.ovColor = hex;
            if (!st.overlay) st.overlay = true;
            afterViewChange(st);
        });
        st.swatches.push(b);
        row.appendChild(b);
    }
    return row;
}


function buildPanel(st) {
    const panel = el("div", "agsm-panel agsm-" + st.kind);
    st.panel = panel;
    if (st.kind !== "mask") {
        st.toolbar = buildToolbar(st);
        panel.appendChild(st.toolbar);
    }
    if (st.kind === "combo") {
        st.palRow = buildPalette(st);
        panel.appendChild(st.palRow);
    }
    const stage = el("div", "agsm-stage");
    const canvas = el("canvas", "agsm-canvas");
    stage.appendChild(canvas);
    st.stage = stage;
    st.canvas = canvas;
    st.ctx = canvas.getContext("2d");
    st.navPrev = el("button", "agsm-nav prev");
    st.navNext = el("button", "agsm-nav next");
    for (const [b, d] of [[st.navPrev, -1], [st.navNext, 1]]) {
        b.type = "button";
        b.title = "Batch frame / Кадр батча";
        b.style.display = "none";
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            setIndex(st, st.index + d);
        });
        stage.appendChild(b);
    }
    panel.appendChild(stage);
    st.statusEl = el("div", "agsm-status");
    panel.appendChild(st.statusEl);
    panel.addEventListener("pointerdown", (e) => {
        if (st.kind === "mask") return;
        e.stopPropagation();
        if (st.kind !== "plus") return;
        if (e.target && e.target.closest && e.target.closest("button, .agsm-track, input, select")) return;
        e.preventDefault();
        const r = st.stage.getBoundingClientRect();
        if (!insideRect(r, e.clientX, e.clientY)) return;
        drag.st = st;
        drag.kind = "pan";
        drag.x = e.clientX;
        drag.y = e.clientY;
        panel.classList.add("dragging");
        safe(() => panel.setPointerCapture(e.pointerId), "capture");
    });
    panel.addEventListener("lostpointercapture", () => endDrag());
    panel.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
        safe(() => {
            const c = app.canvas;
            if (!c || !c.processContextMenu || !c.convertEventToCanvasOffset) return;
            const off = c.convertEventToCanvasOffset(e);
            e.canvasX = off[0];
            e.canvasY = off[1];
            c.processContextMenu(st.node, e);
        }, "context menu");
    });
    st.ro = new ResizeObserver(() => safe(() => requestDraw(st), "observer"));
    st.ro.observe(stage);
}


function refreshControls(st) {
    const noMask = st.kind === "combo" && (!st.meta || !st.meta.mask_count);
    // Palette stays usable before the first run so a colour can be pre-picked.
    // Палитра доступна до первого прогона, чтобы цвет можно было выбрать заранее.
    const palDisabled = st.kind === "combo" && !!(st.meta && st.meta.mask_count === 0);
    if (st.btnGray) st.btnGray.classList.toggle("active", !st.binary);
    if (st.btnBin) st.btnBin.classList.toggle("active", st.binary);
    if (st.btnInv) st.btnInv.classList.toggle("active", st.invert);
    if (st.btnOverlay) {
        st.btnOverlay.classList.toggle("active", st.overlay && !noMask);
        st.btnOverlay.classList.toggle("disabled", noMask);
    }
    if (st.swatches) {
        for (const b of st.swatches) {
            b.classList.toggle("active", st.ovColor === b.dataset.color);
            b.classList.toggle("disabled", palDisabled);
        }
    }
    if (st.opSlider) st.opSlider.wrap.classList.toggle("disabled", noMask);
    const showNav = st.count > 1 && !st.collapsed;
    if (st.navPrev) st.navPrev.style.display = showNav ? "" : "none";
    if (st.navNext) st.navNext.style.display = showNav ? "" : "none";
}


function stageRect(st) {
    return st.stage && !st.collapsed ? st.stage.getBoundingClientRect() : null;
}


function clampPan(st) {
    const vr = st.viewRect;
    if (!vr) return;
    const r = st.stage.getBoundingClientRect();
    const areaH = num(vr.areaH, r.height);
    const mx = vr.w / 2 + r.width / 2 - 24;
    const my = vr.h / 2 + areaH / 2 - 24;
    st.panX = clamp(st.panX, -mx, mx);
    st.panY = clamp(st.panY, -my, my);
}


// The readout describes the DISPLAYED pixel: apply the same cut and invert.
// Показание описывает ПОКАЗАННЫЙ пиксель: применяем те же срез и инверсию.
function samplePixel(st, clientX, clientY) {
    const vr = st.viewRect;
    const e = st.images.mask[st.index];
    if (!vr || !e || !e.ready) return null;
    const r = st.stage.getBoundingClientRect();
    const fx = (clientX - r.left - vr.x) / vr.w;
    const fy = (clientY - r.top - vr.y) / vr.h;
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return null;
    const px = safe(() => getPixels(st, e), "pixels");
    if (!px) return null;
    const ix = clamp(Math.floor(fx * px.w), 0, px.w - 1);
    const iy = clamp(Math.floor(fy * px.h), 0, px.h - 1);
    const raw = px.data[(iy * px.w + ix) * 4];
    let v = raw / 255;
    if (st.binary) v = raw >= Math.round(st.threshold * 255) ? 1 : 0;
    if (st.invert) v = 1 - v;
    return v;
}


function endDrag() {
    if (drag.st) drag.st.panel.classList.remove("dragging");
    drag.st = null;
    drag.kind = "";
    drag.slider = null;
}


function applyDragMove(st, x, y) {
    if (drag.kind === "pan") {
        st.panX += x - drag.x;
        st.panY += y - drag.y;
        drag.x = x;
        drag.y = y;
        clampPan(st);
        requestDraw(st);
        return;
    }
    if (drag.kind === "slider" && drag.slider) sliderFromEvent(drag.slider, x);
}


function bindGlobal() {
    if (globalBound) return;
    globalBound = true;
    document.addEventListener("pointermove", (e) => {
        if (drag.st) {
            if (e.buttons === 0) {
                endDrag();
                return;
            }
            e.preventDefault();
            e.stopPropagation();
            applyDragMove(drag.st, e.clientX, e.clientY);
            return;
        }
        for (const st of livePanels) {
            st.hover = insideRect(stageRect(st), e.clientX, e.clientY);
            if (st.kind === "plus") {
                const v = st.hover ? samplePixel(st, e.clientX, e.clientY) : null;
                if (v !== st.hoverPx) {
                    st.hoverPx = v;
                    updateStatus(st);
                }
            }
        }
    }, true);
    document.addEventListener("pointerup", () => endDrag(), true);
    document.addEventListener("pointercancel", () => endDrag(), true);
    document.addEventListener("wheel", (e) => {
        for (const st of livePanels) {
            if (st.kind !== "plus" || !insideRect(stageRect(st), e.clientX, e.clientY)) continue;
            e.preventDefault();
            e.stopPropagation();
            e.stopImmediatePropagation();
            const r = st.stage.getBoundingClientRect();
            const mx = e.clientX - r.left, my = e.clientY - r.top;
            const old = st.zoom;
            const nz = clamp(old * Math.exp(-e.deltaY * 0.0015), 0.05, 32);
            const areaH = st.viewRect ? num(st.viewRect.areaH, r.height) : r.height;
            const cx = r.width / 2, cy = areaH / 2;
            st.panX = mx - cx - (mx - cx - st.panX) * (nz / old);
            st.panY = my - cy - (my - cy - st.panY) * (nz / old);
            st.zoom = nz;
            clampPan(st);
            requestDraw(st);
            return;
        }
    }, { capture: true, passive: false });
    document.addEventListener("keydown", (e) => {
        if (drag.st) return;
        const t = e.target;
        if (t && t.closest && t.closest("input, textarea, select, [contenteditable='true'], .agsm-track")) return;
        let st = null;
        for (const s of livePanels) {
            if (s.hover) {
                st = s;
                break;
            }
        }
        if (!st) return;
        const k = e.key;
        let used = true;
        if (k === "ArrowLeft") setIndex(st, st.index - 1);
        else if (k === "ArrowRight") setIndex(st, st.index + 1);
        else if (k === "Home") setIndex(st, 0);
        else if (k === "End") setIndex(st, st.count - 1);
        else if (st.kind === "plus" && (k === " " || k === "f" || k === "F")) {
            st.zoom = 1;
            st.panX = 0;
            st.panY = 0;
            requestDraw(st);
        } else if (st.kind === "plus" && k === "1") {
            st.zoom = 1 / (st.fitScale || 1);
            st.panX = 0;
            st.panY = 0;
            requestDraw(st);
        } else if (st.kind === "plus" && (k === "i" || k === "I")) {
            st.invert = !st.invert;
            afterViewChange(st);
        } else if (st.kind === "plus" && (k === "b" || k === "B")) {
            st.binary = !st.binary;
            afterViewChange(st);
        } else if (st.kind === "combo" && (k === "o" || k === "O")) {
            toggleOverlay(st);
        } else used = false;
        if (used) {
            e.preventDefault();
            e.stopPropagation();
        }
    }, true);
}


function restoreView(st) {
    const p = st.node.properties || {};
    if (st.kind !== "mask") safe(() => readWidgets(st), "restore widgets");
    st.collapsed = st.kind !== "mask" && !!p.agsoft_collapsed;
    if (st.collapsed) st.panel.classList.add("collapsed");
    refreshControls(st);
    updateStatus(st);
    requestDraw(st);
}


function cleanup(st) {
    st.dead = true;
    livePanels.delete(st);
    dirty.delete(st);
    if (drag.st === st) endDrag();
    for (const t of st.timers) safe(() => clearTimeout(t), "timer");
    st.timers.length = 0;
    if (st.ro) safe(() => st.ro.disconnect(), "ro");
    st.pixCache.clear();
    st.procCache.clear();
    st.alphaCache.clear();
    st.tintCache.clear();
}


function watchMode(st) {
    const vue = st.isVueMode();
    if (vue === st.lastVue) return;
    st.lastVue = vue;
    if (!vue) {
        const base = st.measureBase();
        if (st.node.size[1] < base) st.node.setSize([st.node.size[0], base]);
    }
    st.applyLayout();
    requestDraw(st);
}


function tick() {
    tickPhase = (tickPhase + 1) % 2;
    for (const st of livePanels) {
        safe(() => applyVisibility(st), "visibility");
        safe(() => checkWidgets(st), "widgets");
        safe(() => watchMode(st), "mode");
        safe(() => st.guardSize(), "size guard");
        safe(() => st.applyLayout(), "layout");
        if (tickPhase === 0) safe(() => st.poll(), "poll");
    }
}


function startTick() {
    if (tickTimer) return;
    tickTimer = window.setInterval(() => safe(tick, "tick"), 500);
}


function attach(node) {
    if (node.__agsmSt) return;
    const kind = KINDS[node.comfyClass];
    const cfg = CFG[kind];
    const st = {
        node, kind, cfg,
        panel: null, stage: null, canvas: null, ctx: null, statusEl: null,
        toolbar: null, palRow: null, navPrev: null, navNext: null, thrSlider: null, opSlider: null,
        btnGray: null, btnBin: null, btnInv: null, btnOverlay: null, swatches: null,
        images: { image: [], mask: [], overlay: [] }, meta: null, count: 0, index: 0,
        stamp: 0, token: "", loadSeq: 0, polling: false, lastWidgetSig: "",
        pixCache: new Map(), procCache: new Map(), alphaCache: new Map(), tintCache: new Map(),
        zoom: 1, panX: 0, panY: 0, fitScale: 1, viewRect: null,
        threshold: 0.5, binary: false, invert: false,
        // Overlay ON by default; widgets override this on attach and restore.
        // Overlay включён по умолчанию; виджеты переопределят при attach/restore.
        overlay: kind === "combo", ovColor: DEF_COLOR, ovOpacity: DEF_ALPHA, overlayFallback: false,
        collapsed: false, uncollapsedH: 0, hover: false, hoverPx: null,
        waiting: false, flash: null,
        panelH: cfg.minPanel, baseHeight: 0, layoutBusy: false, ready: false,
        lastClassicDraw: 0, lastVue: null, timers: [], ro: null, dw: null, dead: false,
    };
    node.__agsmSt = st;
    node.properties = node.properties || {};
    safe(() => buildPanel(st), "panel");
    const panel = st.panel;

    st.isVueMode = () => {
        if (st.lastClassicDraw > 0 && Date.now() - st.lastClassicDraw < 1500) return false;
        if (app.ui && app.ui.settings && typeof app.ui.settings.getSettingValue === "function") {
            try {
                const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
                if (typeof v === "boolean") return v;
            } catch (e) {
                console.debug("[AGSoft Mask] vue setting unavailable:", e);
            }
        }
        return !!(panel.parentElement && panel.closest("[data-testid], .lg-node, .graph-node"));
    };

    // Inpaint-style delivery: poll the per-node state; executed triggers it too.
    // Доставка как в Inpaint: опрос состояния ноды; executed тоже запускает его.
    st.poll = async () => {
        if (st.dead || st.polling) return;
        if (String(node.id) === "-1" || node.id == null) return;
        st.polling = true;
        try {
            const r = await fetch(api.apiURL("/agsoft/mask/state?node_id=" + encodeURIComponent(node.id)));
            if (r.ok) {
                const data = await r.json();
                if (data && data.stamp && data.meta) safe(() => applyMeta(st, data.meta), "applyMeta");
            }
        } catch (e) {
            console.debug("[AGSoft Mask] poll skipped:", e);
        } finally {
            st.polling = false;
        }
    };

    // ---- Size engine, 1:1 with AGSoft_Inpaint.js / Размерный движок 1:1 с Inpaint ----
    const origCompute = node.computeSize;
    const origComputeSize = origCompute
        ? function (...args) { return origCompute.apply(node, args); }
        : null;
    st.measureBase = () => {
        const saved = st.panelH;
        st.panelH = cfg.minPanel;
        const s = origComputeSize ? origComputeSize() : [node.size[0], node.size[1]];
        st.panelH = saved;
        st.baseHeight = Math.max(cfg.minPanel + 40, Number(s && s[1]) || 0);
        return st.baseHeight;
    };
    node.computeSize = function (...args) {
        const saved = st.panelH;
        st.panelH = cfg.minPanel;
        const s = origComputeSize ? origComputeSize.apply(this, args) : [this.size[0], this.size[1]];
        st.panelH = saved;
        if (Array.isArray(s)) {
            s[0] = Math.max(Number(s[0]) || 0, cfg.minNodeW);
            s[1] = Math.max(Number(s[1]) || 0, cfg.minPanel + 40);
        }
        return s;
    };
    st.syncVueBox = () => {
        let elx = panel.parentElement;
        while (elx && elx !== document.body && elx.children.length === 1) {
            elx.style.display = "flex";
            elx.style.flexDirection = "column";
            elx.style.flex = "1 1 auto";
            elx.style.height = "100%";
            elx.style.minHeight = "0";
            elx = elx.parentElement;
        }
        if (elx && elx !== document.body) {
            elx.style.flex = "1 1 auto";
            elx.style.minHeight = "0";
        }
        // Vue forbids px heights on the panel: flex only, so the card can shrink.
        // Vue запрещает px-высоты панели: только flex, чтобы карточка сжималась.
        panel.style.height = "100%";
        panel.style.minHeight = "0";
        panel.style.flex = "1 1 auto";
    };
    // The panel never pushes its status outside the node: when the space left
    // is below the minimum, the node grows by the deficit instead (Classic only).
    // Панель не выталкивает статус за ноду: если места меньше минимума, нода
    // дорастает на недостающую величину (только Classic).
    st.applyLayout = () => {
        if (node.flags && node.flags.collapsed) return;
        if (st.isVueMode()) {
            st.syncVueBox();
            requestDraw(st);
            return;
        }
        if (!st.baseHeight) st.measureBase();
        const top = (st.dw && typeof st.dw.last_y === "number" && st.dw.last_y > 0)
            ? st.dw.last_y
            : Math.max(0, st.baseHeight - cfg.minPanel);
        const floor = st.collapsed ? cfg.collapsedPanel : cfg.minPanel;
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
        avail = clamp(avail, floor, cfg.minPanel + MAX_EXTRA);
        panel.style.minHeight = floor + "px";
        if (Math.abs(avail - st.panelH) > 1) {
            st.panelH = avail;
            panel.style.height = avail + "px";
            requestDraw(st);
            st.persistSize();
        }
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
    st.initSize = (extra) => {
        if (st.isVueMode()) {
            st.syncVueBox();
            return;
        }
        const base = st.measureBase();
        const want = clamp(Math.max(node.size[1], base + extra), base, base + MAX_EXTRA);
        node.setSize([Math.max(node.size[0], cfg.minNodeW), want]);
        st.applyLayout();
        st.persistSize();
        node.setDirtyCanvas(true, true);
    };

    // The frontend inflates OUTPUT_NODEs to fit ui.images on every run; this
    // interception keeps the node from running away down the canvas.
    // Фронтенд раздувает OUTPUT_NODE под ui.images на каждом прогоне; перехват
    // не даёт ноде улетать вниз по холсту.
    node.setSizeForImage = function () {
        safe(() => st.applyLayout(), "size for image");
        node.setDirtyCanvas(true, true);
    };
    // Hide the core preview the instant it is added, not half a second later.
    // Скрываем core-превью в момент добавления, а не через полсекунды.
    const origAddWidget = node.addWidget;
    if (typeof origAddWidget === "function") {
        node.addWidget = function (...args) {
            const w = origAddWidget.apply(this, args);
            safe(() => { if (isCorePreview(w)) hidePreview(w); }, "preview hook");
            return w;
        };
    }

    const dw = node.addDOMWidget("agsoft_mask_panel", "AGSOFT_MASK_PANEL", panel, {
        serialize: false,
        hideOnZoom: false,
        getValue: () => "",
        setValue: () => {},
        getHeight: () => (st.isVueMode() ? cfg.vueMin : st.panelH),
        getMinHeight: () => (st.isVueMode() ? cfg.vueMin : cfg.minPanel),
        getMaxHeight: () => cfg.minPanel + MAX_EXTRA,
    });
    dw.computeSize = (width) => [width || cfg.minNodeW, st.isVueMode() ? cfg.vueMin : cfg.minPanel];
    st.dw = dw;

    const origResize = node.onResize;
    node.onResize = function () {
        if (origResize) origResize.apply(this, arguments);
        if (st.layoutBusy) return;
        st.applyLayout();
        requestDraw(st);
        st.persistSize();
    };
    const origDraw = node.onDrawForeground;
    node.onDrawForeground = function () {
        st.lastClassicDraw = Date.now();
        if (origDraw) origDraw.apply(this, arguments);
    };
    const origConfigure = node.onConfigure;
    node.onConfigure = function () {
        const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
        safe(() => restoreView(st), "restore view");
        st.ready = false;
        for (const delay of RESTORE_TICKS) {
            st.timers.push(window.setTimeout(() => safe(() => {
                if (st.dead) return;
                const base = st.measureBase();
                const saved = node.properties.agsoft_node_size;
                const want = Array.isArray(saved) && saved[1] > 0
                    ? clamp(saved[1], base, base + MAX_EXTRA)
                    : base + INITIAL_EXTRA;
                if (!st.isVueMode()) {
                    node.setSize([Math.max(cfg.minNodeW, num(saved && saved[0], node.size[0])), want]);
                }
                st.applyLayout();
                requestDraw(st);
                updateStatus(st);
            }, "restore"), delay));
        }
        st.timers.push(window.setTimeout(() => {
            if (st.dead) return;
            st.ready = true;
            st.applyLayout();
        }, RESTORE_LOCK_MS));
        return r;
    };
    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        safe(() => cleanup(st), "cleanup");
        if (origRemoved) return origRemoved.apply(this, arguments);
        return undefined;
    };

    node.hideOutputImages = true;
    for (const w of node.widgets || []) {
        if (isCorePreview(w)) hidePreview(w);
    }
    livePanels.add(st);
    safe(() => readWidgets(st), "init widgets");
    safe(() => applyVisibility(st), "visibility");
    safe(() => refreshControls(st), "controls");
    safe(() => updateStatus(st), "status");
    safe(() => st.initSize(INITIAL_EXTRA), "init size");
    st.timers.push(window.setTimeout(() => safe(() => {
        if (st.dead) return;
        st.initSize(INITIAL_EXTRA);
        st.poll();
        requestDraw(st);
    }, "init repeat"), 0));
    requestDraw(st);
    node.setDirtyCanvas(true, true);
}


function clearWaiting() {
    for (const st of livePanels) {
        if (!st.waiting) continue;
        st.waiting = false;
        updateStatus(st);
    }
}


app.registerExtension({
    name: "AGSoft.MaskPreview",
    setup() {
        safe(injectStyles, "styles");
        safe(bindGlobal, "global");
        safe(startTick, "tick");
        api.addEventListener("executing", (ev) => {
            const d = ev.detail;
            const nid = d && typeof d === "object" ? d.node : d;
            for (const st of livePanels) {
                if (String(st.node.id) !== String(nid)) continue;
                st.waiting = true;
                st.flash = null;
                updateStatus(st);
            }
        });
        api.addEventListener("executed", (ev) => {
            const d = ev.detail || {};
            for (const st of livePanels) {
                if (String(st.node.id) !== String(d.node)) continue;
                st.waiting = false;
                const out = d.output || {};
                if (out.agsoft_mask) safe(() => applyMeta(st, out.agsoft_mask), "executed meta");
                safe(() => st.poll(), "executed poll");
            }
        });
        api.addEventListener("execution_error", (ev) => {
            const d = ev.detail || {};
            for (const st of livePanels) {
                if (String(st.node.id) !== String(d.node_id)) continue;
                st.waiting = false;
                flash(st, "✗ error / ошибка", 4000);
            }
        });
        api.addEventListener("execution_success", clearWaiting);
        api.addEventListener("execution_interrupted", clearWaiting);
    },
    async nodeCreated(node) {
        if (!KINDS[node.comfyClass]) return;
        if (typeof node.addDOMWidget !== "function") {
            console.warn("[AGSoft Mask] addDOMWidget unavailable - update the frontend.");
            return;
        }
        safe(injectStyles, "styles");
        safe(bindGlobal, "global");
        safe(startTick, "tick");
        safe(() => attach(node), "attach");
    },
});