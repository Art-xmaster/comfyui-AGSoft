// ==============================================================================
// AGSoft_Audio_Concatenate_plus.js
// ==============================================================================
// Нода: 🔊🪡AGSoft Audio Concatenate Plus
// Описание / Description:
// Фронтенд-расширение: динамические универсальные сокеты audio_N (тип "*") по
// правилу «подключено+1» (минимум 1, максимум 20) и санация высоты ноды по
// видимым виджетам. Виджетов путей нет: путь подаётся прямо в сокет строкой.
// Линки восстанавливаются через сохранённую ссылку на метод и call(src, ...).
// ---
// Frontend extension: dynamic universal audio_N sockets (type "*") by the
// "connected+1" rule (min 1, max 20) and node height sanitize over visible
// widgets. There are no path widgets: a path is fed straight into the socket
// as a string. Links are restored via a saved method reference and call(src, ...).
// Возможности / Features:
// ⚡ Универсальные сокеты audio_N ("*"): AUDIO / VIDEO / путь / тензор.
//    Universal audio_N sockets ("*"): AUDIO / VIDEO / path / tensor.
// ⚡ Динамика «подключено+1» с восстановлением линков.
//    "Connected+1" dynamics with link restoration.
// ⚡ Высота по нативному computeSize, нода сжимается в обе стороны (Classic).
//    Height via native computeSize, the node shrinks both ways (Classic).
// ⚡ Один общий таймер на страницу, cleanup в onRemoved.
//    One shared page timer, cleanup in onRemoved.
// Автор / Author: AGSoft
// Дата / Date: 04.12.2026
// ==============================================================================

import { app } from "../../../scripts/app.js";

console.log("[AGSoft Audio Concatenate Plus] JS extension loaded v12.04c");

const NODE = "AGSoftAudioConcatenatePlus";
const MAX_INPUTS = 20;
const INPUT_TYPE = 1;
const TICK_MS = 250;
const VUE_SILENCE_MS = 1500;
const MIN_W = 260;

const liveNodes = new Set();
let tickTimer = null;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Audio Concat Plus] " + label + " skipped:", e);
        return null;
    }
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

function sameOrigin(a, b) {
    if (a === null && b === null) return true;
    if (a === null || b === null) return false;
    return a.id === b.id && a.slot === b.slot;
}

// Управление сокетами: (подключено+1), минимум 1, максимум MAX_INPUTS.
// Socket management: (connected+1), min 1, max MAX_INPUTS.
function manageSockets(node) {
    if (!node.graph) return false;

    const types = {};
    const current = [];
    for (const inp of node.inputs || []) {
        if (!inp) continue;
        const m = inp.name.match(/^audio_(\d+)$/);
        if (!m) continue;
        types[inp.name] = inp.type;
        current.push({
            name: inp.name,
            index: parseInt(m[1], 10),
            origin: originOf(node, inp),
        });
    }

    const connected = current.filter((c) => c.origin !== null);
    const target = Math.min(MAX_INPUTS, Math.max(1, connected.length + 1));

    const desired = [];
    for (let i = 1; i <= target; i++) {
        const existing = current.find((c) => c.index === i);
        desired.push({
            name: "audio_" + i,
            index: i,
            origin: existing ? existing.origin : null,
        });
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
        if (same) return false;
    }

    for (let i = node.inputs.length - 1; i >= 0; i--) {
        const inp = node.inputs[i];
        if (inp && /^audio_\d+$/.test(inp.name)) {
            safe(() => {
                if (inp.link != null) node.disconnectInput(i);
            }, "disconnect");
            node.removeInput(i);
        }
    }

    for (const d of desired) {
        node.addInput(d.name, types[d.name] || "*");
        const idx = node.inputs.length - 1;
        if (d.origin !== null) {
            safe(() => {
                const src = node.graph.getNodeById ? node.graph.getNodeById(d.origin.id) : null;
                if (src && src.outputs && src.outputs[d.origin.slot]) {
                    const linkFn = src.connect;
                    if (typeof linkFn === "function") {
                        linkFn.call(src, d.origin.slot, node, idx);
                    }
                }
            }, "relink");
        }
    }
    return true;
}

function vueMode(node) {
    const v = safe(() => app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled"), "settings");
    if (typeof v === "boolean") return v;
    return node.__ag_canvasAt ? (Date.now() - node.__ag_canvasAt > VUE_SILENCE_MS) : false;
}

// Высота = нативный computeSize по видимым виджетам; сжатие разрешено.
// Height = native computeSize over visible widgets; shrinking allowed.
function fitNode(node) {
    if (!node || node.__ag_fitting || !node.size) return;
    if (node.flags && node.flags.collapsed) return;
    if (vueMode(node)) return;
    const cs = safe(() => node.computeSize(), "computeSize");
    if (!cs || !cs[1]) return;
    const h = Math.ceil(cs[1]);
    const w = Math.max(MIN_W, node.size[0] || MIN_W);
    if (Math.abs(node.size[1] - h) < 1 && Math.abs(node.size[0] - w) < 1) return;
    node.__ag_fitting = true;
    safe(() => {
        if (node.setSize) node.setSize([w, h]);
        else node.size = [w, h];
    }, "fit");
    node.__ag_fitting = false;
}

function refresh(node) {
    const socketsChanged = safe(() => manageSockets(node), "sockets");
    if (socketsChanged || !node.__ag_sized) {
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
        refresh(node);
    }, 0);
}

function tick() {
    for (const node of liveNodes) {
        if (!node.inputs) continue;
        safe(() => fitNode(node), "tick fit");
    }
}

app.registerExtension({
    name: "AGSoft.AudioConcatenatePlus",

    async nodeCreated(node) {
        if (node.comfyClass !== NODE) return;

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

            const origResize = node.onResize;
            node.onResize = function (size) {
                if (origResize) origResize.apply(this, arguments);
                fitNode(this);
            };

            const origDraw = node.onDrawForeground;
            node.onDrawForeground = function () {
                if (origDraw) origDraw.apply(this, arguments);
                this.__ag_canvasAt = Date.now();
            };

            const origRemoved = node.onRemoved;
            node.onRemoved = function () {
                liveNodes.delete(this);
                if (liveNodes.size === 0 && tickTimer) {
                    clearInterval(tickTimer);
                    tickTimer = null;
                }
                if (origRemoved) origRemoved.apply(this, arguments);
            };
        }, "lifecycle hooks");

        liveNodes.add(node);
        if (!tickTimer) tickTimer = setInterval(tick, TICK_MS);

        setTimeout(() => scheduleRefresh(node), 0);
        setTimeout(() => {
            if (node.inputs) refresh(node);
        }, 150);
    },
});