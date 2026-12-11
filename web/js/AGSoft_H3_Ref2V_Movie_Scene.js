/*
==============================================================================
AGSoft_H3_Ref2V_Movie_Scene.js
==============================================================================
Нода / Node: 🎬AGSoft H3 Ref2V Movie Scene
Версия / Version: v12.11
Автор / Author: AGSoft
Дата / Date: 11.12.2026
------------------------------------------------------------------------------
Описание / Description:
EN:
 Frontend layer of the movie scene node. The info line lives in a fixed-height
 panel that is the LAST widget in the stack, so it can never be pushed past the
 node edge. Classic sizing follows the proven measureBase + promptExtra pattern
 with the extra subtracted in computeSize, so the node shrinks when widgets hide
 and a manual stretch of the prompt survives. In Nodes 2.0 the renderer owns the
 height: only the individual widget wrappers are stretched. Two settings are
 film-level and therefore visible on the first scene only: geiru_drop and
 color_reference; on links their values arrive through chain_base, and the info
 line still shows the true inherited geiru by walking the link back to the scene
 that owns the decision. color_strength and color_ramp_frames stay visible while
 colour correction is on and hide at off. The geiru tail is only counted when
 ANOTHER SCENE reads this node's latent, mirroring the backend: an upscaler is
 not a continuation. Mode rules are ANDed with bus rules, sockets are rebuilt
 without ever dropping a linked one, and hiding uses four independent channels.
RU:
 Фронтенд-слой ноды сцены фильма. Инфострока живёт в панели фиксированной
 высоты, которая стоит ПОСЛЕДНИМ виджетом в стеке, поэтому её не может
 вытолкнуть за кромку ноды. Размеры в Classic идут по проверенному паттерну
 measureBase + promptExtra с вычетом extra в computeSize, поэтому нода
 сжимается при скрытии виджетов, а растяжение prompt пользователем сохраняется.
 В Nodes 2.0 высотой владеет рендерер: растягиваются только индивидуальные
 обёртки виджета. Две настройки — уровня фильма, поэтому видны только на первой
 сцене: geiru_drop и color_reference; на звеньях их значения приходят по
 chain_base, а инфострока всё равно показывает настоящее унаследованное geiru,
 доходя по линку до сцены-владельца решения. color_strength и color_ramp_frames
 видны пока коррекция цвета включена и скрываются при off. Geiru-хвост
 учитывается только когда латент этой ноды читает ДРУГАЯ СЦЕНА, как в бэкенде:
 апскейлер продолжением не является. Правила режима комбинируются с правилами
 шин через И, сокеты пересобираются без потери подключённых, скрытие виджетов —
 четыре независимых канала.
Возможности / Features:
⚡ color_ramp_frames hides with the colour group and refreshes the info line
 color_ramp_frames скрывается с цвет-группой и обновляет инфостроку
⚡ Continuation means another SCENE: the info line matches the backend exactly
 Продолжение — другая СЦЕНА: инфострока совпадает с бэкендом кадр в кадр
⚡ geiru_drop and color_reference are film-level: visible on scene 1 only
 geiru_drop и color_reference уровня фильма: видны только на сцене 1
⚡ Seed is never hidden: it stays per-scene even with chain_advanced linked
 Сид не скрывается никогда: он свой на сцену даже с подключённой chain_advanced
⚡ Info line last in a fixed panel: it cannot overflow the node edge
 Инфострока последняя в фиксированной панели: не может вылезти за кромку
⚡ Classic shrinks and stretches; Vue height belongs to the renderer
 Classic сжимается и растягивается; в Vue высотой владеет рендерер
⚡ Safe sockets: linked sockets survive, indices never shift
 Безопасные сокеты: подключённые живут, индексы не съезжают
⚡ Four hiding channels, unconditional reapply, linked widgets never hidden
 Четыре канала скрытия, безусловное переприменение, линкованные не скрываются
==============================================================================
*/
import { app } from "../../../scripts/app.js";

console.log("[AGSoft H3 Ref2V Movie Scene] JS extension loaded v12.11 (colour ramp widget)");

const NODE_ID = "AGSoftH3Ref2VMovieScene";
const MAX_GUIDES = 8;
const BAR_H = 18;
const MIN_NODE_WIDTH = 280;
const BAR_SLOT_H = BAR_H + 10;
const CLASSIC_BOTTOM_GAP = 20;
const Y_OFF = -9999;
const TICK_MS = 400;
const VUE_SILENCE_MS = 1500;
const INPUT_TYPE = 1;
const OUT_LATENT_BUS = 4;
const OUT_LATENT_PLAIN = 6;
const FPS = 24;
const GEIRU_FRAMES = 17;
const PROMPT_EXTRA = 170;
const PROMPT_MAX = 620;
const GEIRU_DEPTH_MAX = 32;

const REF_GROUPS = [
    { prefix: "ref_image_", cap: 9, type: "IMAGE" },
    { prefix: "ref_video_", cap: 3, type: "IMAGE" },
    { prefix: "ref_video_audio_", cap: 3, type: "AUDIO" },
    { prefix: "ref_audio_", cap: 3, type: "AUDIO" },
];
const ADV_WIDGETS = ["steps", "cfg", "sampler_name", "scheduler", "denoise",
                     "decode_mode", "tile_size", "overlap", "temporal_size", "temporal_overlap"];
const HOOK_NAMES = ["mode", "preset", "invert_orientation", "custom_width", "custom_height",
                    "megapixels_value", "aspect_ratio", "frame_count_source", "length_seconds",
                    "frame_count", "number_of_guides", "position_mode", "hold_mode",
                    "overlap_frames", "geiru_drop", "audio_mode", "sound_release_ms", "fps",
                    "color_stabilize", "color_reference", "color_strength", "color_ramp_frames",
                    "refs_policy"];

const controllers = new Set();
let lastClassicDraw = 0;
let tickTimer = null;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft H3 Movie Scene] " + label + " skipped:", e);
        return null;
    }
}

function wobj(node, name) {
    return (node.widgets || []).find((w) => w.name === name) || null;
}

function wval(node, name, fallback) {
    const w = wobj(node, name);
    return w ? w.value : fallback;
}

function inputLinked(node, name) {
    const inp = (node.inputs || []).find((i) => i.name === name);
    return !!inp && inp.link !== null && inp.link !== undefined;
}

function graphLink(node, id) {
    if (id === null || id === undefined || !node.graph) return null;
    const links = node.graph.links;
    if (!links) return null;
    return links.get ? (links.get(id) || null) : (links[id] || null);
}

function linkOrigin(node, inputName) {
    const inp = (node.inputs || []).find((i) => i.name === inputName);
    if (!inp || inp.link === null || inp.link === undefined) return null;
    const lk = graphLink(node, inp.link);
    if (!lk || !node.graph.getNodeById) return null;
    return node.graph.getNodeById(lk.origin_id);
}

// Продолжение — только другая СЦЕНА: апскейлер не резервирует geiru-хвост.
// Continuation is another SCENE only: an upscaler reserves no geiru tail.
function continuedByScene(node) {
    if (!node || !node.graph || !node.graph.getNodeById) return false;
    for (const slot of [OUT_LATENT_BUS, OUT_LATENT_PLAIN]) {
        const out = (node.outputs || [])[slot];
        if (!out || !Array.isArray(out.links)) continue;
        for (const id of out.links) {
            const lk = graphLink(node, id);
            if (!lk) continue;
            const target = node.graph.getNodeById(lk.target_id);
            if (target && target.comfyClass === NODE_ID) return true;
        }
    }
    return false;
}

// Значение флага фильма живёт на сцене без chain_base: доходим до неё по линку.
// The film flag lives on the scene without chain_base: walk the link to it.
function effectiveGeiru(node, depth) {
    if (!node || depth > GEIRU_DEPTH_MAX) return false;
    if (!inputLinked(node, "chain_base")) return !!wval(node, "geiru_drop", false);
    const src = linkOrigin(node, "chain_base");
    if (!src || src.comfyClass !== NODE_ID) return !!wval(node, "geiru_drop", false);
    return effectiveGeiru(src, depth + 1);
}

function isVueMode(node) {
    if (lastClassicDraw > 0 && Date.now() - lastClassicDraw < VUE_SILENCE_MS) return false;
    if (app.ui && app.ui.settings && typeof app.ui.settings.getSettingValue === "function") {
        try {
            const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
            if (typeof v === "boolean") return v;
        } catch (e) {
            console.debug("[AGSoft H3 Movie Scene] vue setting unavailable:", e);
        }
    }
    const el = node && node.__ags ? node.__ags.panelEl : null;
    return !!(el && el.closest("[data-testid], .lg-node, .graph-node, [class*='node']"));
}

function findInput(node, name) {
    return (node.inputs || []).findIndex((i) => i.name === name);
}

function ensureInput(node, name, type) {
    if (findInput(node, name) >= 0) return false;
    node.addInput(name, type);
    return true;
}

// Подключённый сокет не удаляется никогда: индексы и линки не съезжают.
// A linked socket is never removed: indices and links never shift.
function dropInput(node, name) {
    const idx = findInput(node, name);
    if (idx < 0) return false;
    if (inputLinked(node, name)) return false;
    node.removeInput(idx);
    return true;
}

function highestLinked(node, prefix, cap) {
    let top = -1;
    for (let i = 0; i < cap; i++) {
        if (inputLinked(node, prefix + i)) top = i;
    }
    return top;
}

function syncRefSockets(node) {
    let changed = false;
    for (const g of REF_GROUPS) {
        const top = highestLinked(node, g.prefix, g.cap);
        const target = Math.min(g.cap, Math.max(1, top + 2));
        for (let i = g.cap - 1; i >= target; i--) {
            changed = dropInput(node, g.prefix + i) || changed;
        }
        for (let i = 0; i < target; i++) {
            changed = ensureInput(node, g.prefix + i, g.type) || changed;
        }
    }
    return changed;
}

function syncGuideSockets(node) {
    const count = Math.max(0, Math.min(MAX_GUIDES,
        parseInt(wval(node, "number_of_guides", 0), 10) || 0));
    let top = -1;
    for (let i = 1; i <= MAX_GUIDES; i++) {
        if (inputLinked(node, "image_" + i) || inputLinked(node, "audio_" + i)) top = i;
    }
    const target = Math.max(count, top);
    let changed = false;
    for (let i = MAX_GUIDES; i > target; i--) {
        changed = dropInput(node, "audio_" + i) || changed;
        changed = dropInput(node, "image_" + i) || changed;
    }
    for (let i = 1; i <= target; i++) {
        changed = ensureInput(node, "image_" + i, "IMAGE") || changed;
        changed = ensureInput(node, "audio_" + i, "AUDIO") || changed;
    }
    return changed;
}

function zeroSize() {
    return [0, -4];
}

function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__ags_cs")) {
            w.__ags_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = zeroSize;
    } else if (Object.prototype.hasOwnProperty.call(w, "__ags_cs")) {
        if (w.__ags_cs) w.computeSize = w.__ags_cs;
        else delete w.computeSize;
        delete w.__ags_cs;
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

// Правила режима комбинируются с правилами шин через И: иначе цикл по группе
// затирает режимные правила и в Megapixels лезут preset и custom.
// Mode rules are ANDed with bus rules: otherwise the group loop overwrites
// the mode rules and Megapixels leaks preset and custom.
function visibilityRules(node) {
    const rules = {};
    const baseLinked = inputLinked(node, "chain_base");
    const advLinked = inputLinked(node, "chain_advanced");
    const refsLinked = inputLinked(node, "chain_refs");
    const sizeOn = !baseLinked;
    const mode = String(wval(node, "mode", "Megapixels"));
    rules.mode = sizeOn;
    rules.invert_orientation = sizeOn;
    rules.preset = sizeOn && mode === "Preset";
    rules.custom_width = sizeOn && mode === "Custom";
    rules.custom_height = sizeOn && mode === "Custom";
    rules.megapixels_value = sizeOn && mode === "Megapixels";
    rules.aspect_ratio = sizeOn && mode === "Megapixels";
    rules.fps = sizeOn;
    rules.source_audio_start_seconds = sizeOn && inputLinked(node, "source_audio");
    const src = String(wval(node, "frame_count_source", "Seconds"));
    rules.length_seconds = src === "Seconds";
    rules.frame_count = src === "Frames";
    for (const name of ADV_WIDGETS) rules[name] = !advLinked;
    // Сид у каждой сцены свой: шина его не несёт, поэтому он виден всегда.
    // The seed is per-scene: the bus does not carry it, so it stays visible.
    rules.seed = true;
    rules.ref_image_size = !refsLinked;
    // Источник эталона мерится один раз на сцене 1; сила и рампа нужны только
    // пока коррекция вообще включена.
    // The reference source is measured once on scene 1; strength and ramp
    // matter only while correction is on.
    const colorOn = String(wval(node, "color_stabilize", "mean_std")) !== "off";
    rules.color_reference = sizeOn && colorOn;
    rules.color_strength = colorOn;
    rules.color_ramp_frames = colorOn;
    const hasPrev = inputLinked(node, "chain_latent") || inputLinked(node, "latent");
    const hold = String(wval(node, "hold_mode", "masked"));
    const carryOn = hasPrev && hold !== "last_frame";
    rules.overlap_frames = carryOn;
    // Флаг фильма ставится там, где нет шины; на звеньях им владеет chain_base.
    // The film flag is set where there is no bus; links take it from chain_base.
    rules.geiru_drop = !baseLinked;
    rules.audio_mode = hasPrev;
    rules.sound_release_ms = hasPrev && hold === "masked" &&
        String(wval(node, "audio_mode", "hard")) !== "off";
    const count = Math.max(0, Math.min(MAX_GUIDES,
        parseInt(wval(node, "number_of_guides", 0), 10) || 0));
    const pos = String(wval(node, "position_mode", "Seconds"));
    for (let i = 1; i <= MAX_GUIDES; i++) {
        const active = i <= count;
        rules["seconds_" + i] = active && pos === "Seconds";
        rules["frames_" + i] = active && pos === "Frames";
    }
    return rules;
}

function updateWidgets(node) {
    const rules = visibilityRules(node);
    let changed = false;
    for (const w of node.widgets || []) {
        if (!Object.prototype.hasOwnProperty.call(rules, w.name)) continue;
        const want = inputLinked(node, w.name) ? false : !rules[w.name];
        const was = !!w.hidden;
        setHidden(w, want);
        if (was !== want) changed = true;
    }
    return changed;
}

function pyRound(x) {
    const n = Number(x);
    if (!isFinite(n)) return 0;
    const floor = Math.floor(n);
    const diff = n - floor;
    if (diff > 0.5) return floor + 1;
    if (diff < 0.5) return floor;
    return (floor % 2 === 0) ? floor : floor + 1;
}

function fit32(v) {
    return Math.ceil(Math.max(0, Math.trunc(Number(v) || 0)) / 32) * 32;
}

function align17n5(v) {
    const n = Math.max(5, Math.trunc(Number(v) || 5));
    return n + (((5 - (n % 17)) % 17) + 17) % 17;
}

const RATIOS = [[1, 1], [5, 4], [4, 3], [3, 2], [16, 9], [21, 9], [2, 1]];

function approxRatio(w, h) {
    const target = Math.max(w, h) / Math.max(1, Math.min(w, h));
    let best = RATIOS[0];
    let diff = Infinity;
    for (const pair of RATIOS) {
        const d = Math.abs(pair[0] / pair[1] - target);
        if (d < diff) { diff = d; best = pair; }
    }
    return w >= h ? best[0] + ":" + best[1] : best[1] + ":" + best[0];
}

function calcSize(node) {
    if (inputLinked(node, "chain_base")) return null;
    const mode = String(wval(node, "mode", "Megapixels"));
    let w = 1280;
    let h = 704;
    if (mode === "Preset") {
        const m = String(wval(node, "preset", "") || "").match(/(\d+)\D+(\d+)/);
        if (m) { w = parseInt(m[1], 10); h = parseInt(m[2], 10); }
    } else if (mode === "Custom") {
        w = parseInt(wval(node, "custom_width", 1280), 10) || 1280;
        h = parseInt(wval(node, "custom_height", 704), 10) || 704;
    } else {
        const mp = parseFloat(wval(node, "megapixels_value", 0.9)) || 0.9;
        const parts = String(wval(node, "aspect_ratio", "16:9") || "16:9").split(":");
        const wr = parseInt(parts[0], 10) || 16;
        const hr = parseInt(parts[1], 10) || 9;
        const x = Math.sqrt((mp * 1000000) / (wr * hr));
        w = pyRound(wr * x);
        h = pyRound(hr * x);
    }
    if (wval(node, "invert_orientation", false)) { const t = w; w = h; h = t; }
    return [Math.max(64, fit32(w)), Math.max(64, fit32(h))];
}

function calcWindow(node) {
    const src = String(wval(node, "frame_count_source", "Seconds"));
    const newFrames = src === "Frames"
        ? (parseInt(wval(node, "frame_count", 243), 10) || 243)
        : pyRound((parseFloat(wval(node, "length_seconds", 10)) || 10) * FPS);
    const hasPrev = inputLinked(node, "chain_latent") || inputLinked(node, "latent");
    const hold = String(wval(node, "hold_mode", "masked"));
    let carry = 0;
    if (hasPrev && hold !== "last_frame") {
        carry = align17n5(parseInt(wval(node, "overlap_frames", 22), 10) || 22);
    }
    const tail = (effectiveGeiru(node, 0) && continuedByScene(node)) ? GEIRU_FRAMES : 0;
    const win = align17n5(newFrames + carry + tail);
    return { win: win, carry: carry, tail: tail, out: Math.max(1, win - carry - tail) };
}

function trimNum(v, digits) {
    return Number(Number(v).toFixed(digits)).toString();
}

function computeInfo(node) {
    const size = calcSize(node);
    const w = calcWindow(node);
    const head = size ? (size[0] + "×" + size[1]) : "bus";
    const mp = size ? (trimNum((size[0] * size[1]) / 1000000, 2) + "MP") : "—";
    const ratio = size ? ("~" + approxRatio(size[0], size[1])) : "—";
    let text = "⚙ " + head + " • " + mp + " • " + ratio + " • " + w.out + "f • " +
        trimNum(w.out / FPS, 3) + "s";
    if (w.carry || w.tail) text += " • −" + w.carry + "/" + w.tail;
    return text;
}

function updateBar(node) {
    const st = node.__ags;
    if (!st || !st.barEl) return;
    const text = computeInfo(node);
    if (st.barEl.textContent !== text) st.barEl.textContent = text;
}

function passthrough(node) {
    const st = node.__ags;
    if (!st || !st.panelEl) return;
    st.panelEl.style.pointerEvents = "none";
    st.barEl.style.pointerEvents = "none";
    let el = st.panelEl.parentElement;
    let guard = 0;
    while (el && el !== document.body && guard < 8) {
        if (el.children.length > 1) break;
        el.style.pointerEvents = "none";
        el = el.parentElement;
        guard += 1;
    }
}

function resetVueLayout(node) {
    const st = node.__ags;
    if (!st || !st.panelEl) return;
    st.panelEl.style.height = BAR_SLOT_H + "px";
}

// Паттерн из AGSoft_Load_Image_Mask_Resize: панель — flex-колонка с height: 100%,
// одиночные обёртки тянутся на всю высоту слота, а инфострока прижата к низу.
function layoutVue(node) {
    const st = node.__ags;
    if (!st || !st.panelEl || !st.panelEl.isConnected) return;
    let el = st.panelEl.parentElement;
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
    st.panelEl.style.height = "100%";
}

// Точный замер нативной высоты ноды без нашей панели.
// Exact native node height measurement without our panel.
function measureBase(node) {
    const st = node.__ags;
    if (!st) return [MIN_NODE_WIDTH, 120];
    const widget = st.barWidget;
    const origW = widget ? widget.computeSize : null;
    const prevExtra = st.promptExtra || 0;
    st.promptExtra = 0;
    if (widget) widget.computeSize = () => [0, 0];
    let size;
    try {
        size = st.baseComputeSize ? st.baseComputeSize.call(node) : [MIN_NODE_WIDTH, 120];
    } finally {
        if (widget) widget.computeSize = origW;
        st.promptExtra = prevExtra;
    }
    const base = [Math.max(MIN_NODE_WIDTH, Number(size && size[0]) || MIN_NODE_WIDTH),
        Math.ceil(Number(size && size[1]) || 0)];
    st.baseHeight = base[1];
    return base;
}

function syncClassicSize(node, preserveUserHeight, initialExtra) {
    if (!node || !node.size || isVueMode(node)) return;
    if (node.flags && node.flags.collapsed) return;
    const st = node.__ags;
    if (!st || st.inSync) return;
    const base = measureBase(node);
    const minH = base[1] + BAR_SLOT_H + CLASSIC_BOTTOM_GAP;
    const currentW = Math.max(Number(node.size[0]) || MIN_NODE_WIDTH, base[0]);
    const hasSavedExtra = node.properties && node.properties.agsoft_prompt_extra != null &&
        !Number.isNaN(Number(node.properties.agsoft_prompt_extra));
    if (!st.initDone && hasSavedExtra) {
        st.promptExtra = Math.max(0, Math.min(PROMPT_MAX,
            Number(node.properties.agsoft_prompt_extra)));
    }
    let targetH = preserveUserHeight ? (minH + (st.promptExtra || 0)) : (minH + initialExtra);
    st.promptExtra = Math.max(0, Math.min(PROMPT_MAX, targetH - minH));
    targetH = Math.max(minH, targetH);
    if (st.panelEl) {
        st.panelEl.style.height = BAR_SLOT_H + "px";
        st.panelEl.style.justifyContent = "flex-start";
    }
    if (Math.abs((Number(node.size[0]) || 0) - currentW) <= 1 &&
        Math.abs((Number(node.size[1]) || 0) - targetH) <= 1) {
        return;
    }
    st.inSync = true;
    try {
        node.setSize([currentW, targetH]);
        persistHeight(node);
        if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    } finally {
        st.inSync = false;
    }
}

function ensureFits(node) {
    if (!node || !node.size || isVueMode(node)) return;
    if (node.flags && node.flags.collapsed) return;
    const st = node.__ags;
    syncClassicSize(node, true, st ? (st.promptExtra || 0) : 0);
}

function initialHeight(node) {
    const st = node.__ags;
    if (!st || st.initDone || isVueMode(node)) return;
    const hasSaved = node.properties && node.properties.agsoft_prompt_extra != null &&
        !Number.isNaN(Number(node.properties.agsoft_prompt_extra));
    syncClassicSize(node, hasSaved, PROMPT_EXTRA);
    st.initDone = true;
}

function persistHeight(node) {
    if (!node.properties || !node.size || isVueMode(node)) return;
    const st = node.__ags;
    const extra = st ? Math.round(st.promptExtra || 0) : 0;
    if (node.properties.agsoft_prompt_extra !== extra) {
        node.properties.agsoft_prompt_extra = extra;
    }
}

function createBar(node) {
    const st = node.__ags;
    const panel = document.createElement("div");
    panel.style.cssText = "display:flex;flex-direction:column;justify-content:flex-end;" +
        "width:100%;height:" + BAR_SLOT_H + "px;min-height:" + BAR_H + "px;" +
        "padding-bottom:4px;box-sizing:border-box;pointer-events:none;";
    const div = document.createElement("div");
    div.style.cssText = "display:block;width:100%;max-width:100%;height:" + BAR_H +
        "px;min-height:" + BAR_H + "px;max-height:" + BAR_H + "px;line-height:" + BAR_H +
        "px;flex:0 0 " + BAR_H + "px;box-sizing:border-box;overflow:hidden;white-space:nowrap;" +
        "text-overflow:ellipsis;text-align:center;pointer-events:none;" +
        "font:600 10px ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;" +
        "border-radius:8px;padding:0 6px;background:#263238;color:#9ecbdd;";
    div.textContent = computeInfo(node);
    panel.appendChild(div);
    const w = node.addDOMWidget("agsoft_scene_bar", "agsoft_scene_bar", panel, {
        serialize: false,
        hideOnZoom: false,
        getHeight: () => (isVueMode(node) ? BAR_H : BAR_SLOT_H),
        getMinHeight: () => BAR_H,
        getValue: () => "",
        setValue: () => {},
    });
    w.serialize = false;
    w.computeSize = (width) => [width, isVueMode(node) ? BAR_H : BAR_SLOT_H];
    st.panelEl = panel;
    st.barEl = div;
    st.barWidget = w;
    keepBarLast(node);
    passthrough(node);
}

// Строка всегда последняя: перед prompt её выталкивало за нижнюю кромку.
// The line is always last: before prompt it was pushed past the bottom edge.
function keepBarLast(node) {
    const st = node.__ags;
    if (!st || !st.barWidget) return;
    const ws = node.widgets || [];
    const bi = ws.indexOf(st.barWidget);
    if (bi < 0 || bi === ws.length - 1) return;
    ws.splice(bi, 1);
    ws.push(st.barWidget);
}

function refresh(node, sockets) {
    const a = safe(() => updateWidgets(node), "widgets") || false;
    let b = false;
    if (sockets !== false) {
        b = safe(() => syncRefSockets(node), "ref sockets") || false;
        b = (safe(() => syncGuideSockets(node), "guide sockets") || false) || b;
    }
    safe(() => keepBarLast(node), "bar order");
    safe(() => updateBar(node), "bar");
    safe(() => passthrough(node), "passthrough");
    if (isVueMode(node)) safe(() => layoutVue(node), "vue layout");
    else safe(() => resetVueLayout(node), "vue reset");
    safe(() => ensureFits(node), "fit");
    if ((a || b) && node.setDirtyCanvas) node.setDirtyCanvas(true, true);
}

function scheduleRefresh(node) {
    const st = node.__ags;
    if (!st || st.pending) return;
    st.pending = true;
    setTimeout(() => {
        st.pending = false;
        if (!node.inputs) return;
        safe(() => refresh(node, true), "deferred refresh");
    }, 0);
}

function hookWidgets(node) {
    for (const name of HOOK_NAMES) {
        const w = wobj(node, name);
        if (!w || w.__ags_hooked) continue;
        w.__ags_hooked = true;
        const prev = w.callback;
        w.callback = (v) => {
            safe(() => { if (prev) prev.call(w, v); }, "cb " + name);
            scheduleRefresh(node);
        };
    }
}

function hookNode(node) {
    const origDraw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        lastClassicDraw = Date.now();
        safe(() => { if (origDraw) origDraw.apply(this, arguments); }, "draw");
    };
    node.computeSize = function () {
        const base = measureBase(this);
        if (isVueMode(this)) return [base[0], base[1] + BAR_H];
        return [base[0], base[1] + BAR_SLOT_H + CLASSIC_BOTTOM_GAP];
    };
    const origResize = node.onResize;
    node.onResize = function (size) {
        safe(() => { if (origResize) origResize.apply(this, arguments); }, "resize");
        if (isVueMode(this)) {
            safe(() => layoutVue(this), "resize vue layout");
            return;
        }
        const st = this.__ags;
        if (st && st.inSync) return;
        if (st) {
            const base = measureBase(this);
            const minH = base[1] + BAR_SLOT_H + CLASSIC_BOTTOM_GAP;
            const h = size ? Number(size[1]) : Number(this.size[1]);
            st.promptExtra = Math.max(0, Math.min(PROMPT_MAX, h - minH));
        }
        safe(() => persistHeight(this), "persist height");
        safe(() => ensureFits(this), "resize fit");
    };
    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (type, index, connected, linkInfo) {
        safe(() => { if (origConn) origConn.apply(this, arguments); }, "connections");
        scheduleRefresh(this);
    };
    const origCfg = node.onConfigure;
    node.onConfigure = function (info) {
        safe(() => { if (origCfg) origCfg.apply(this, arguments); }, "configure");
        const st = this.__ags;
        if (!st) return;
        safe(() => updateWidgets(this), "configure visibility");
        if (!isVueMode(this)) {
            const hasSavedExtra = this.properties && this.properties.agsoft_prompt_extra != null &&
                !Number.isNaN(Number(this.properties.agsoft_prompt_extra));
            if (hasSavedExtra) {
                st.promptExtra = Math.max(0, Math.min(PROMPT_MAX,
                    Number(this.properties.agsoft_prompt_extra)));
            } else if (info && Array.isArray(info.size) && Number(info.size[1]) > 0) {
                const base = measureBase(this);
                const minH = base[1] + BAR_SLOT_H + CLASSIC_BOTTOM_GAP;
                st.promptExtra = Math.max(0, Math.min(PROMPT_MAX, Number(info.size[1]) - minH));
            } else {
                st.promptExtra = 0;
            }
            st.initDone = true;
            syncClassicSize(this, true, 0);
            persistHeight(this);
        }
        scheduleRefresh(this);
    };
    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        safe(() => controllers.delete(node), "registry cleanup");
        safe(() => resetVueLayout(this), "layout cleanup");
        safe(() => { if (origRemoved) origRemoved.apply(this, arguments); }, "removed");
    };
}

function startTick() {
    if (tickTimer) return;
    tickTimer = setInterval(() => {
        for (const node of controllers) {
            if (!node.widgets) continue;
            const wChanged = safe(() => updateWidgets(node), "tick widgets") || false;
            safe(() => keepBarLast(node), "tick bar order");
            safe(() => updateBar(node), "tick bar");
            safe(() => passthrough(node), "tick passthrough");
            if (isVueMode(node)) {
                safe(() => layoutVue(node), "tick vue layout");
            } else if (wChanged) {
                safe(() => ensureFits(node), "tick fit");
            }
        }
    }, TICK_MS);
}

app.registerExtension({
    name: "AGSoft.H3Ref2VMovieScene",
    setup() {
        safe(() => startTick(), "start tick");
    },
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;
        if (node.__ags) return;
        node.__ags = {
            panelEl: null, barEl: null, barWidget: null,
            baseComputeSize: node.computeSize,
            pending: false, initDone: false, inSync: false,
            promptExtra: 0, baseHeight: null,
        };
        node.properties = node.properties || {};
        safe(() => hookWidgets(node), "hook widgets");
        safe(() => hookNode(node), "hook node");
        safe(() => updateWidgets(node), "initial visibility");
        safe(() => createBar(node), "create bar");
        safe(() => controllers.add(node), "registry add");
        safe(() => refresh(node, false), "initial refresh");
        setTimeout(() => {
            safe(() => refresh(node, true), "deferred sockets");
            safe(() => initialHeight(node), "initial height");
            if (app.graph) app.graph.setDirtyCanvas(true);
        }, 0);
        setTimeout(() => {
            safe(() => refresh(node, true), "late refresh");
            safe(() => initialHeight(node), "late height");
            if (app.graph) app.graph.setDirtyCanvas(true);
        }, 180);
    },
});