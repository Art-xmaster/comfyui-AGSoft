// ==============================================================================
// ags_h3_ref2v.js
// ==============================================================================
// JS-расширение ноды 🎬AGSoft H3 Ref2V.
// Версия / Version: v11.30c
//
// НАЗНАЧЕНИЕ / PURPOSE
// Фронтенд-слой единой ноды кондиционирования H3 Ref2V + гайды: автоскрытие
// пар seconds_i/frames_i, динамические сокеты рефов и гайдов, санация высоты
// по видимым виджетам. Инфостроки нет сознательно: ширина, высота и кадры
// обычно приходят линками из 🎬AGSoft MiniMax Base — дублировать нечего.
// Frontend layer of the single H3 Ref2V + guides conditioning node: auto-hiding
// of seconds_i/frames_i pairs, dynamic ref and guide sockets, height sanitize
// over visible widgets. No info line on purpose: width, height and frames
// usually arrive via links from 🎬AGSoft MiniMax Base — nothing to duplicate.
//
// ЧТО ДЕЛАЕТ / WHAT IT DOES
// 1. Автоскрытие виджетов / widget auto-hiding.
//    Пары seconds_i/frames_i видны только для активных слотов
//    (i <= number_of_guides) и только своего режима position_mode.
//    Скрытие в четыре независимых канала, каждый в своём safe():
//    w.hidden, w.options.hidden, computeSize -> [0, -4], w.y = -9999.
//    Виджет с подключённым линком не скрывается никогда; значения скрытых
//    виджетов сохраняются (serialize не отключается).
//    Pairs seconds_i/frames_i are visible only for active slots
//    (i <= number_of_guides) and only in their position_mode.
//    Hiding uses four independent channels, each in its own safe():
//    w.hidden, w.options.hidden, computeSize -> [0, -4], w.y = -9999.
//    A widget with a linked input is never hidden; hidden widget values
//    are preserved (serialize stays on).
// 2. Динамические сокеты / dynamic sockets.
//    Рефы: группы image/video/vaudio/audio держат ровно (подключено+1)
//    слотов, минимум 1, максимум объявленного (9/3/3/3 — 1:1 с нативом).
//    Гайды: image_i для активных слотов; audio_i только при подключённом
//    audio_vae. Порядок сокетов всегда: статика -> рефы -> гайды.
//    Пересборка отложена на следующий тик и идёт только через
//    removeInput/addInput; линки восстанавливаются от тех же нод-источников
//    сохранённой ссылкой на метод и call(src, ...).
//    Refs: image/video/vaudio/audio groups keep exactly (connected+1)
//    slots, min 1, max declared (9/3/3/3 — 1:1 with native).
//    Guides: image_i for active slots; audio_i only while audio_vae is
//    linked. Socket order is always: static -> refs -> guides.
//    The rebuild is deferred to the next tick and runs only through
//    removeInput/addInput; links are restored from the same origin nodes
//    via a saved method reference and call(src, ...).
// 3. Высота ноды / node height.
//    JS пишет высоту только при смене видимости виджетов: стопка видимых
//    виджетов + доля prompt (кламп 60..600, дефолт 200). Ручной ресайз в обе
//    стороны и растяжение prompt остаются нативными; в Vue высота не
//    трогается вовсе — раскладкой владеет рендерер.
//    JS writes height only when widget visibility changes: visible widget
//    stack + prompt share (clamp 60..600, default 200). Manual resize both
//    ways and prompt stretch stay native; in Vue the height is never
//    touched — the renderer owns the layout.
// 4. Реконсиляция и безопасность / reconciliation and safety.
//    Один общий setInterval на страницу (пустой реестр = нулевая работа),
//    безусловное переприменение видимости в тике, debounce scheduleRefresh,
//    хуки колбэков один раз (__ag_hooked), cleanup в onRemoved.
//    Режим Vue определяется настройкой Comfy.VueNodes.Enabled с fallback
//    на тишину canvas-отрисовки. Каждый шаг изолирован safe(fn, label).
//    One shared page setInterval (empty registry = zero work), unconditional
//    visibility re-apply in the tick, scheduleRefresh debounce, one-time
//    callback hooks (__ag_hooked), cleanup in onRemoved.
//    Vue mode is detected via the Comfy.VueNodes.Enabled setting with a
//    canvas-draw silence fallback. Every step is isolated by safe(fn, label).
//
// Автор / Author: AGSoft
// Дата / Date: 30.11.2026
// ==============================================================================

import { app } from "../../../scripts/app.js";

console.log("[AGSoft H3 Ref2V] JS extension loaded v11.30c (detailed headers, no info bar)");

const NODE = "AGSoft_H3_Ref2V";
const MAX_GUIDES = 16;
const GROUP_ORDER = ["image", "video", "vaudio", "audio"];
const GUIDE_HOOKS = ["number_of_guides", "position_mode"];
const Y_OFF = -9999;
const INPUT_TYPE = 1;
const TICK_MS = 250;
const VUE_SILENCE_MS = 1500;
const PROMPT_H0 = 200;
const PROMPT_MIN = 60;
const PROMPT_MAX = 600;
const REF_NAMES = { image: [], video: [], vaudio: [], audio: [] };
for (let i = 0; i < 9; i++) REF_NAMES.image.push("ref_image_" + i);
for (let i = 0; i < 3; i++) REF_NAMES.video.push("ref_video_" + i);
for (let i = 0; i < 3; i++) REF_NAMES.vaudio.push("ref_video_audio_" + i);
for (let i = 0; i < 3; i++) REF_NAMES.audio.push("ref_audio_" + i);

// Один общий тик на страницу: пустой реестр = нулевая работа.
// One shared page tick: an empty registry means zero work.
const liveNodes = new Set();
let tickTimer = null;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft H3 Ref2V] " + label + " skipped:", e);
        return null;
    }
}

function wget(node, name) {
    const w = (node.widgets || []).find((x) => x.name === name);
    return w ? w.value : null;
}

function wobj(node, name) {
    return (node.widgets || []).find((x) => x.name === name) || null;
}

function inputLinked(node, name) {
    const inp = (node.inputs || []).find((i) => i.name === name);
    return !!(inp && inp.link !== null && inp.link !== undefined);
}

function guideCount(node) {
    return Math.max(0, Math.min(MAX_GUIDES,
        parseInt(wget(node, "number_of_guides"), 10) || 0));
}

function groupOf(name) {
    if (!name) return null;
    if (name.indexOf("ref_video_audio_") === 0) return "vaudio";
    if (name.indexOf("ref_image_") === 0) return "image";
    if (name.indexOf("ref_video_") === 0) return "video";
    if (name.indexOf("ref_audio_") === 0) return "audio";
    return null;
}

function guideKind(name) {
    if (/^image_\d+$/.test(name)) return "gimage";
    if (/^audio_\d+$/.test(name)) return "gaudio";
    return null;
}

function numOf(name) {
    const m = name.match(/(\d+)$/);
    return m ? parseInt(m[1], 10) : 0;
}

// Скрытие в четыре канала (Classic + Vue), каждый в своём safe().
// Four-channel hiding (Classic + Vue), each in its own safe().
function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__ag_cs")) {
            w.__ag_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = function () { return [0, -4]; };
    } else if (Object.prototype.hasOwnProperty.call(w, "__ag_cs")) {
        if (w.__ag_cs) w.computeSize = w.__ag_cs;
        else delete w.computeSize;
        delete w.__ag_cs;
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

// Правила видимости: только пары секунд/кадры активных слотов своего режима.
// Visibility rules: only seconds/frames pairs of active slots in their mode.
function visibilityRules(node) {
    const pos = wget(node, "position_mode") || "Seconds";
    const count = guideCount(node);
    const rules = {};
    for (let i = 1; i <= MAX_GUIDES; i++) {
        const on = i <= count;
        rules["seconds_" + i] = on && pos === "Seconds";
        rules["frames_" + i] = on && pos === "Frames";
    }
    return rules;
}

function updateWidgets(node) {
    const rules = visibilityRules(node);
    let changed = false;
    for (const w of node.widgets || []) {
        if (!(w.name in rules)) continue;
        const want = inputLinked(node, w.name) ? false : !rules[w.name];
        const was = !!w.hidden;
        setHidden(w, want);
        if (was !== want) changed = true;
    }
    return changed;
}

function linkById(node, id) {
    if (id === null || id === undefined) return null;
    const links = node.graph ? node.graph.links : null;
    if (!links) return null;
    return links.get ? (links.get(id) || null) : (links[id] || null);
}

function originOf(node, inp) {
    if (!inp || inp.link === null || inp.link === undefined) return null;
    const lk = linkById(node, inp.link);
    return lk ? { id: lk.origin_id, slot: lk.origin_slot } : null;
}

function findInput(node, name) {
    return (node.inputs || []).findIndex((x) => x.name === name);
}

function dropInput(node, name) {
    const idx = findInput(node, name);
    if (idx < 0) return;
    safe(() => {
        if (node.inputs[idx].link != null) node.disconnectInput(idx);
    }, "disconnect");
    node.removeInput(idx);
}

function sameOrigin(a, b) {
    if (a === null && b === null) return true;
    if (a === null || b === null) return false;
    return a.id === b.id && a.slot === b.slot;
}

// Единая пересборка динамики: рефы (подключено+1), затем гайды по счётчику.
// Порядок сокетов всегда: статика -> рефы -> гайды; линки восстанавливаются
// сохранённой ссылкой на метод источника и call(src, ...).
// Unified dynamic rebuild: refs (connected+1), then guides by counter.
// Socket order is always: static -> refs -> guides; links are restored via a
// saved method reference of the origin node plus call(src, ...).
function manageSockets(node) {
    if (!node.graph) return;
    const types = {};
    const current = [];
    for (const inp of node.inputs || []) {
        if (!inp) continue;
        const g = groupOf(inp.name);
        const k = g || guideKind(inp.name);
        if (!k) continue;
        types[inp.name] = inp.type;
        current.push({ name: inp.name, k: k, origin: originOf(node, inp) });
    }
    const desired = [];
    for (const g of GROUP_ORDER) {
        const names = REF_NAMES[g];
        const conn = current.filter((c) => c.k === g && c.origin !== null);
        const target = Math.min(names.length, Math.max(1, conn.length + 1));
        for (let k = 0; k < target; k++) {
            desired.push({
                name: names[k], k: g,
                origin: k < conn.length ? conn[k].origin : null,
            });
        }
    }
    const count = guideCount(node);
    const useAudio = inputLinked(node, "audio_vae");
    for (let i = 1; i <= count; i++) {
        const img = current.find((c) => c.name === "image_" + i);
        desired.push({ name: "image_" + i, k: "gimage", origin: img ? img.origin : null });
        if (useAudio) {
            const aud = current.find((c) => c.name === "audio_" + i);
            desired.push({ name: "audio_" + i, k: "gaudio", origin: aud ? aud.origin : null });
        }
    }
    if (current.length === desired.length) {
        let same = true;
        for (let i = 0; i < current.length; i++) {
            if (current[i].name !== desired[i].name ||
                !sameOrigin(current[i].origin, desired[i].origin)) {
                same = false;
                break;
            }
        }
        if (same) return;
    }
    for (let i = node.inputs.length - 1; i >= 0; i--) {
        const inp = node.inputs[i];
        if (inp && (groupOf(inp.name) || guideKind(inp.name))) node.removeInput(i);
    }
    for (const d of desired) {
        const fallback = (d.k === "vaudio" || d.k === "audio" || d.k === "gaudio")
            ? "AUDIO" : "IMAGE";
        node.addInput(d.name, types[d.name] || fallback);
        const idx = node.inputs.length - 1;
        if (d.origin !== null) {
            safe(() => {
                const src = node.graph.getNodeById ?
                    node.graph.getNodeById(d.origin.id) : null;
                if (src && src.outputs && src.outputs[d.origin.slot]) {
                    const linkFn = src.connect;
                    if (typeof linkFn === "function") {
                        linkFn.call(src, d.origin.slot, node, idx);
                    }
                }
            }, "relink");
        }
    }
}

function vueMode(node) {
    try {
        const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
        if (typeof v === "boolean") return v;
    } catch (e) {
        console.warn("[AGSoft H3 Ref2V] settings read skipped:", e);
    }
    return node.__ag_canvasAt ? (Date.now() - node.__ag_canvasAt > VUE_SILENCE_MS) : false;
}

function promptHeightOf(node) {
    const pw = wobj(node, "prompt");
    if (!pw) return 0;
    const cs = safe(() => (pw.computeSize ? pw.computeSize(100) : null), "prompt size");
    if (cs && cs[1]) return cs[1];
    return pw.computedHeight || pw.height || 0;
}

// Высота = стопка видимых виджетов + доля prompt (кламп 60..600, дефолт 200).
// Срабатывает только при смене видимости: ручной ресайз не трогаем.
// Height = visible widget stack + prompt share (clamp 60..600, default 200).
// Runs only on visibility change: manual resize is left untouched.
function fitNode(node) {
    if (!node || node.__ag_fitting || !node.size) return;
    if (node.flags && node.flags.collapsed) return;
    if (vueMode(node)) return;
    const cs = safe(() => node.computeSize(), "computeSize");
    if (!cs || !cs[1]) return;
    const stack = Math.max(0, cs[1] - promptHeightOf(node));
    const cur = node.size[1] || 0;
    let target = cur;
    if (!cur) target = stack + PROMPT_H0;
    else if (cur > stack + PROMPT_MAX) target = stack + PROMPT_H0;
    else if (cur < stack + PROMPT_MIN) target = stack + PROMPT_MIN;
    if (Math.abs(target - cur) < 1) return;
    node.__ag_fitting = true;
    safe(() => {
        node.size[0] = node.size[0] || cs[0];
        node.size[1] = target;
        node.setDirtyCanvas(true, true);
    }, "fit");
    node.__ag_fitting = false;
}

function refresh(node, allowSockets) {
    const changed = safe(() => updateWidgets(node), "widgets");
    if (allowSockets !== false) safe(() => manageSockets(node), "sockets");
    if (changed || !node.__ag_sized) {
        node.__ag_sized = true;
        safe(() => fitNode(node), "fit");
    }
    safe(() => node.setDirtyCanvas(true, true), "dirty");
}

function scheduleRefresh(node) {
    if (node.__ag_pending) return;
    node.__ag_pending = true;
    setTimeout(() => {
        node.__ag_pending = false;
        if (!node.inputs) return;
        refresh(node, true);
    }, 0);
}

function tick() {
    for (const node of liveNodes) {
        if (!node.inputs) continue;
        const changed = safe(() => updateWidgets(node), "tick widgets");
        if (changed) safe(() => fitNode(node), "tick fit");
    }
}

app.registerExtension({
    name: "AGSoft.H3Ref2V",
    async nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        safe(() => {
            for (const name of GUIDE_HOOKS) {
                const w = wobj(node, name);
                if (!w || w.__ag_hooked) continue;
                w.__ag_hooked = true;
                const prev = w.callback;
                const oc = prev ? (v) => prev.call(w, v) : null;
                w.callback = (v) => {
                    if (oc) oc(v);
                    scheduleRefresh(node);
                };
            }
        }, "widget hooks");
        safe(() => {
            const origConn = node.onConnectionsChange;
            node.onConnectionsChange = function (type, index, connected, link_info) {
                if (origConn) origConn.apply(this, arguments);
                if (type === INPUT_TYPE) scheduleRefresh(this);
            };
            const origConf = node.onConfigure;
            node.onConfigure = function (info) {
                if (origConf) origConf.apply(this, arguments);
                scheduleRefresh(this);
            };
            const origDraw = node.onDrawForeground;
            node.onDrawForeground = function () {
                if (origDraw) origDraw.apply(this, arguments);
                this.__ag_canvasAt = Date.now();
            };
            const origRemoved = node.onRemoved;
            node.onRemoved = function () {
                liveNodes.delete(this);
                if (origRemoved) origRemoved.apply(this, arguments);
            };
        }, "lifecycle hooks");
        safe(() => updateWidgets(node), "initial widgets");
        liveNodes.add(node);
        if (!tickTimer) tickTimer = setInterval(tick, TICK_MS);
        setTimeout(() => scheduleRefresh(node), 0);
        setTimeout(() => {
            if (node.inputs) refresh(node, true);
        }, 150);
    },
});