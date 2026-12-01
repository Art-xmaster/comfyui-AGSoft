/*
==============================================================================
AGSoft_Minimax_H3_Latent_Upscaler_Segments.js
==============================================================================
Нода: 🎬🧊 AGSoft Minimax H3 Latent Upscaler Segments
Описание / Description:
Фронтенд-спутник сегментного апскейлера: автоскрытие виджетов размера и
сегмента по режиму (четыре независимых канала, Блок 2) и фиксированная
инфострока статуса (Блок 1). Работает в Classic-канвасе и в Nodes 2.0 (Vue).
Механизм раскладки скопирован с эталона agsoft_image_compare.js: один
flex-панельный DOM-виджет, строка статистики — его дочерний div и единственный
носитель текста; baseSize с временным обнулением computeSize панели; честный
computeSize в Vue и независимый минимум в Classic; режим Vue по настройке
фронтенда плюс тишина canvas-отрисовки; общий тик реконсиляции на страницу;
восстановление пользовательского размера серией отложенных тиков с локом.
В Vue высота тиком НЕ снапится: раскладкой владеет рендерер, поэтому пустого
хвоста под нодой нет. Панель и строка pointer-events:none — холст под нодой
панорамируется и зумится, текст строки не выделяется. Завершение строки
ловится по переходам executing / execution_success / execution_error, так как
нода не отдаёт UI-вывод и событие executed для неё не приходит.
---
Frontend companion of the segment upscaler: mode-based auto-hiding of the size
and segment widgets (four independent channels, Block 2) and a fixed status
info bar (Block 1). Works in the Classic canvas and in Nodes 2.0 (Vue).
The layout mechanism is copied from the agsoft_image_compare.js reference: one
flex panel DOM widget, the stats line is its child div and the single text
carrier; baseSize with the panel computeSize temporarily zeroed; honest
computeSize in Vue and a size-independent minimum in Classic; Vue mode from the
frontend setting plus canvas draw silence; one shared reconciliation tick per
page; user size restore via deferred ticks with a lock. In Vue the height is
never snapped by the tick: the renderer owns the layout, so there is no empty
tail under the node. Panel and bar are pointer-events:none, so the canvas below
the node pans and zooms and the bar text cannot be selected. Bar completion is
caught from executing / execution_success / execution_error transitions because
the node emits no UI output and the executed event never fires for it.
Возможности / Features:
⚡ Автоскрытие scale/width/height/megapixels/segment_frames по режиму и пресету
Auto-hiding of scale/width/height/megapixels/segment_frames by mode and preset
⚡ Четыре канала скрытия: hidden, options.hidden, computeSize [0,-4], y=-9999
Four hiding channels: hidden, options.hidden, computeSize [0,-4], y=-9999
⚡ Виджет с подключённым линком не скрывается; входы и линки не трогаются
A linked widget is never hidden; inputs and links are never modified
⚡ Инфострока: сегмент + целевой размер + статус, единственный носитель текста
Info bar: segment + target size + status, a single text carrier
⚡ Статус processing / done / stopped / error по событиям выполнения графа
Status processing / done / stopped / error from graph execution events
⚡ Режим Vue по настройке + тишине canvas, общий тик реконсиляции
Vue mode from the setting + canvas silence, one shared reconciliation tick
⚡ Честный computeSize в Vue, независимый минимум в Classic, нода сжимается
Honest computeSize in Vue, size-independent minimum in Classic, node shrinks
⚡ Пользовательский размер сохраняется и восстанавливается отложенными тиками
User size is persisted and restored through deferred ticks
Автор / Author: AGSoft
Дата / Date: 01.12.2026
==============================================================================
*/
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Minimax H3 Latent Upscaler Segments] JS extension loaded v12.04 (compare-proven layout)");

const NODE_CLASS = "AGSoftMinimaxH3LatentUpscalerSegments";
const MIN_W = 220;
const BAR_H = 18;                  // высота строки статуса / status bar height
const GAP = 0;                     // зазор flex-колонки / flex column gap
const MIN_PANEL_H = BAR_H;         // панель = только строка / panel = bar only
const PANEL_DEFAULT_H = BAR_H;
const BOTTOM_GAP = 4;              // зазор под панелью в Classic / gap below panel in Classic
const MODE_TICK_MS = 500;          // шаг реконсиляции / reconciliation step
const VUE_SILENCE_MS = 1500;       // тишина canvas = Vue / canvas silence means Vue
const RESTORE_TICKS = [0, 60, 180, 420];
const RESTORE_LOCK_MS = 1200;
const Y_OFF = -9999;               // вынос из карты попаданий / off the hit map

// Виджеты, влияющие на текст строки / Widgets that affect the bar text
const TEXT_WIDGETS = [
    "mode", "segment_preset", "segment_frames", "scale", "width", "height", "megapixels",
];

const modeWatchers = new Set();
let modeTimer = null;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Segments] " + label + " skipped:", e);
        return null;
    }
}

function num(v, d) { const p = Number(v); return Number.isFinite(p) ? p : d; }

function el(tag, css, parent) {
    const d = document.createElement(tag);
    if (css) d.style.cssText = css;
    if (parent) parent.appendChild(d);
    return d;
}

function findWidget(node, name) {
    for (const w of node.widgets || []) { if (w && w.name === name) return w; }
    return null;
}
function widgetValue(node, name, dflt) {
    const w = findWidget(node, name);
    return w ? w.value : dflt;
}

function vueNodesSetting() {
    if (!app.ui || !app.ui.settings || typeof app.ui.settings.getSettingValue !== "function") return null;
    try {
        const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
        return typeof v === "boolean" ? v : null;
    } catch (e) { return null; }
}
function watchMode(c) {
    modeWatchers.add(c);
    if (!modeTimer) modeTimer = setInterval(() => {
        const now = Date.now();
        for (const ctl of modeWatchers) {
            try { ctl.check(now); } catch (e) {
                console.warn("[AGSoft Segments] mode check skipped:", e);
            }
        }
    }, MODE_TICK_MS);
}
function unwatchMode(c) {
    modeWatchers.delete(c);
    if (!modeWatchers.size && modeTimer) { clearInterval(modeTimer); modeTimer = null; }
}

//------------------------------------------------------------------------------
// Автоскрытие: четыре независимых канала / auto-hiding: four independent channels
//------------------------------------------------------------------------------
function isLinkedInput(node, name) {
    if (!name) return false;
    for (const inp of node.inputs || []) {
        if (inp && inp.name === name && inp.link !== null && inp.link !== undefined) return true;
    }
    return false;
}

function zeroSize() { return [0, -4]; }

function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__ag_cs")) {
            w.__ag_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = zeroSize;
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

function visibilityRules(node) {
    const mode = String(widgetValue(node, "mode", "scale by multiplier"));
    const preset = String(widgetValue(node, "segment_preset", "5s (124)"));
    return {
        mode: true,
        segment_preset: true,
        segment_frames: preset === "custom",
        scale: mode === "scale by multiplier",
        width: mode === "target dimensions",
        height: mode === "target dimensions",
        megapixels: mode === "megapixels",
    };
}

// Переприменяется безусловно: внешняя перекладка не оставит залипших виджетов.
// Reapplied unconditionally so an external relayout cannot leave stuck widgets.
function applyVisibility(node) {
    const st = node.__ag;
    if (!st) return false;
    const rules = visibilityRules(node);
    let changed = false;
    for (const w of node.widgets || []) {
        if (!w || w === st.panelWidget) continue;
        if (!Object.prototype.hasOwnProperty.call(rules, w.name)) continue;
        const want = isLinkedInput(node, w.name) ? false : !rules[w.name];
        const was = !!w.hidden;
        setHidden(w, want);
        if (was !== want) changed = true;
    }
    return changed;
}

//------------------------------------------------------------------------------
// Размеры: baseSize + честный computeSize / sizes: baseSize + honest computeSize
//------------------------------------------------------------------------------
function baseSize(node) {
    const st = node.__ag;
    const w = st.panelWidget;
    const orig = w ? w.computeSize : null;
    if (w) w.computeSize = () => [0, 0];
    let s;
    try {
        s = st.baseComputeSize ? st.baseComputeSize.call(node) : [MIN_W, 120];
    } finally {
        if (w) w.computeSize = orig;
    }
    return [s[0] || MIN_W, Math.max(0, s[1] || 0)];
}
function panelHeight(node) {
    const st = node.__ag;
    return Math.max(MIN_PANEL_H, num(st.panelH, PANEL_DEFAULT_H));
}
function bottomGap(node) { return node.__ag.vueMode ? 0 : BOTTOM_GAP; }

function syncBox(node) {
    const st = node.__ag;
    if (!st || !st.panelEl) return;
    st.panelEl.style.height = st.vueMode ? "100%" : `${panelHeight(node)}px`;
}
function persistUserSize(node) {
    const st = node.__ag;
    if (!st || !st.ready || !node.properties) return;
    const w = Math.round(num(node.size[0], MIN_W));
    const h = Math.round(num(node.size[1], 0));
    if (h <= 0) return;
    const prev = node.properties.agsoft_node_size;
    if (Array.isArray(prev) && prev[0] === w && prev[1] === h) return;
    node.properties.agsoft_node_size = [w, h];
}
function savedNodeSize(node) {
    const raw = node.properties ? node.properties.agsoft_node_size : null;
    if (!Array.isArray(raw) || raw.length < 2) return null;
    const w = num(raw[0], 0), h = num(raw[1], 0);
    if (w < MIN_W || h <= 0) return null;
    return [w, h];
}
function refreshNodeSize(node) {
    const st = node.__ag;
    if (!st) return;
    const base = baseSize(node);
    const width = Math.max(node.size[0], base[0], MIN_W);
    const height = base[1] + panelHeight(node) + bottomGap(node);
    if (node.size[0] !== width || Math.abs(node.size[1] - height) > 0.5) node.setSize([width, height]);
    st.lastHeight = node.size[1];
    persistUserSize(node);
    syncBox(node);
    node.setDirtyCanvas(true, true);
}
function applyUserSize(node) {
    const st = node.__ag;
    if (!st) return;
    const saved = savedNodeSize(node);
    if (saved) {
        if (node.size[0] !== saved[0] || Math.abs(node.size[1] - saved[1]) > 0.5) {
            node.setSize([saved[0], saved[1]]);
        }
        st.lastHeight = node.size[1];
        syncBox(node);
        node.setDirtyCanvas(true, true);
        return;
    }
    refreshNodeSize(node);
}
function scheduleRestore(node) {
    const st = node.__ag;
    if (!st) return;
    st.ready = false;
    for (const t of st.restoreTimers) clearTimeout(t);
    st.restoreTimers = [];
    for (const d of RESTORE_TICKS) {
        st.restoreTimers.push(setTimeout(() => { if (node.__ag) applyUserSize(node); }, d));
    }
    st.restoreTimers.push(setTimeout(() => {
        if (!node.__ag) return;
        applyUserSize(node);
        node.__ag.ready = true;
        persistUserSize(node);
    }, RESTORE_LOCK_MS));
}
function setVueMode(node, on) {
    const st = node.__ag;
    if (!st || st.vueMode === on) return;
    st.vueMode = on;
    syncBox(node);
    if (st.ready) refreshNodeSize(node);
    node.setDirtyCanvas(true, true);
}

//------------------------------------------------------------------------------
// Текст строки / bar text
//------------------------------------------------------------------------------
function baseText(node) {
    const preset = String(widgetValue(node, "segment_preset", "5s (124)"));
    const seg = preset === "custom"
        ? String(widgetValue(node, "segment_frames", 124)) + "f"
        : preset;
    const mode = String(widgetValue(node, "mode", "scale by multiplier"));
    let size = mode;
    if (mode === "scale by multiplier") {
        size = "x" + String(widgetValue(node, "scale", 2));
    } else if (mode === "megapixels") {
        size = String(widgetValue(node, "megapixels", 2)) + "MP";
    } else if (mode === "target dimensions") {
        size = String(widgetValue(node, "width", 1920)) + "x" + String(widgetValue(node, "height", 1088));
    }
    return "seg " + seg + " · " + size;
}
function clientText(node) { return baseText(node) + " · ready"; }

function valueSignature(node) {
    // Сигнатура значений: Vue может не звать legacy-колбэки, тик сверяет сам.
    // Value signature: Vue may skip legacy callbacks, the tick compares itself.
    const parts = [];
    for (const name of TEXT_WIDGETS) parts.push(String(widgetValue(node, name, "")));
    return parts.join("|");
}

function applyTheme(node, elm) {
    const bg = node.bgcolor || "#1d2129";
    const fg = node.color || "#7fd4ff";
    elm.style.background = bg;
    elm.style.color = fg;
    if (window.CSS && CSS.supports && CSS.supports("color", "color-mix(in srgb, red, blue)")) {
        elm.style.background = "color-mix(in srgb, " + bg + " 80%, black)";
        elm.style.color = "color-mix(in srgb, " + fg + " 80%, white)";
    }
}

function updateBar(node) {
    const st = node.__ag;
    if (!st || !st.barEl) return;
    const text = st.executedText || clientText(node);
    if (st.barEl.textContent !== text) st.barEl.textContent = text;
}

function finishRunning(node, label) {
    const st = node.__ag;
    if (!st || !st.running) return;
    st.running = false;
    st.executedText = label + " · " + baseText(node);
    safe(() => updateBar(node), "finish bar");
}

function scheduleRefresh(node) {
    if (!node || node.__ag_pending) return;
    node.__ag_pending = true;
    setTimeout(() => {
        node.__ag_pending = false;
        const st = node.__ag;
        if (!st) return;
        const changed = safe(() => applyVisibility(node), "visibility");
        safe(() => updateBar(node), "bar");
        safe(() => {
            // В Vue раскладкой владеет рендерер: высоту не пересчитываем.
            // In Vue the renderer owns the layout: do not recompute the height.
            if (st.vueMode) {
                syncBox(node);
                node.setDirtyCanvas(true, true);
                return;
            }
            if (changed) refreshNodeSize(node);
        }, "size");
        safe(() => app.graph.setDirtyCanvas(true, true), "dirty");
    }, 0);
}

//------------------------------------------------------------------------------
// Панель: один flex-виджет, строка — его дочерний div
// panel: one flex widget, the bar is its child div
//------------------------------------------------------------------------------
function createPanel(node) {
    const st = node.__ag;
    const panel = el("div", "display:flex;flex-direction:column;gap:" + GAP + "px;width:100%;" +
        "height:100%;min-height:" + MIN_PANEL_H + "px;box-sizing:border-box;pointer-events:none;");
    st.barEl = el("div", `flex:0 0 ${BAR_H}px;width:100%;height:${BAR_H}px;min-height:${BAR_H}px;` +
        `max-height:${BAR_H}px;box-sizing:border-box;overflow:hidden;white-space:nowrap;` +
        `text-overflow:ellipsis;pointer-events:none;user-select:none;text-align:center;` +
        `font:600 11px system-ui;font-variant-numeric:tabular-nums;line-height:${BAR_H}px;` +
        `border-radius:4px;color:#9ecbdd;`, panel);
    st.barEl.textContent = clientText(node);
    applyTheme(node, st.barEl);
    const widget = node.addDOMWidget("agsoft_segments_bar", "agsoft_segments_bar", panel, {
        serialize: false,
        hideOnZoom: false,
        getHeight: () => panelHeight(node),
        getMinHeight: () => MIN_PANEL_H,
        getValue: () => "",
        setValue: () => {},
    });
    widget.serialize = false;
    widget.computeSize = (width) => [width, panelHeight(node)];
    st.panelEl = panel;
    st.panelWidget = widget;
}

//------------------------------------------------------------------------------
// Хуки ноды / node hooks
//------------------------------------------------------------------------------
function hookWidgets(node) {
    for (const name of TEXT_WIDGETS) {
        const wd = findWidget(node, name);
        if (!wd || wd.__agHooked) continue;
        wd.__agHooked = true;
        const prev = wd.callback;
        const oc = prev ? (v) => prev.call(wd, v) : null;
        wd.callback = (v) => {
            if (oc) oc(v);
            safe(() => {
                const st = node.__ag;
                if (st) {
                    st.executedText = "";
                    st.sig = valueSignature(node);
                }
            }, "widget callback");
            scheduleRefresh(node);
        };
    }
}

function hookNode(node) {
    const st = node.__ag;
    st.baseComputeSize = node.computeSize;
    node.computeSize = function (out) {
        const base = baseSize(node);
        const width = Math.max(base[0], MIN_W);
        if (st.vueMode) return [width, base[1] + panelHeight(node)];
        return [width, base[1] + MIN_PANEL_H + BOTTOM_GAP];
    };
    const baseDraw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (baseDraw) baseDraw.apply(this, arguments);
        st.canvasAt = Date.now();
    };
    const baseResize = node.onResize;
    node.onResize = function (size) {
        if (baseResize) baseResize.apply(this, arguments);
        // Никакого setSize внутри onResize: вертикаль свободна.
        // No setSize inside onResize: the vertical stays free.
        st.lastHeight = num(size && size[1], num(node.size[1], 0));
        persistUserSize(node);
        syncBox(node);
    };
    const baseConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        if (baseConfigure) baseConfigure.apply(this, arguments);
        st.executedText = "";
        st.running = false;
        st.sig = valueSignature(node);
        safe(() => applyVisibility(this), "configure visibility");
        safe(() => updateBar(this), "configure bar");
        safe(() => scheduleRestore(this), "configure restore");
    };
    const baseRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (baseRemoved) baseRemoved.apply(this, arguments);
        safe(() => {
            for (const t of st.restoreTimers) clearTimeout(t);
            if (st.controller) unwatchMode(st.controller);
        }, "cleanup");
    };
}

function attach(node) {
    if (node.__ag) return;
    node.properties = node.properties || {};
    node.__ag = {
        node: node, panelEl: null, barEl: null, panelWidget: null,
        vueMode: false, ready: false, canvasAt: Date.now(),
        panelH: PANEL_DEFAULT_H, lastHeight: num(node.size && node.size[1], 0),
        baseComputeSize: null, controller: null, restoreTimers: [],
        executedText: "", sig: "", running: false,
    };
    const st = node.__ag;
    safe(() => hookWidgets(node), "widget hooks");
    safe(() => hookNode(node), "node hooks");
    safe(() => createPanel(node), "panel");
    safe(() => applyVisibility(node), "visibility");
    safe(() => updateBar(node), "bar");
    safe(() => scheduleRestore(node), "restore");
    st.sig = valueSignature(node);
    st.controller = {
        check(now) {
            const setting = vueNodesSetting();
            const vue = setting !== null ? setting : (now - st.canvasAt) > VUE_SILENCE_MS;
            safe(() => setVueMode(node, vue), "mode");
            const changed = safe(() => applyVisibility(node), "tick visibility");
            const sig = valueSignature(node);
            if (sig !== st.sig) {
                st.sig = sig;
                st.executedText = "";
            }
            safe(() => updateBar(node), "tick bar");
            safe(() => {
                if (st.vueMode) {
                    syncBox(node);
                    return;
                }
                if (changed) refreshNodeSize(node);
            }, "tick size");
        },
    };
    watchMode(st.controller);
}

app.registerExtension({
    name: "AGSoft.MinimaxH3LatentUpscalerSegments",
    setup() {
        api.addEventListener("executing", (ev) => {
            const d = ev.detail;
            const id = (d && typeof d === "object") ? String(d.node) : (d != null ? String(d) : null);
            const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
            for (const n of nodes) {
                if (!n || n.comfyClass !== NODE_CLASS || !n.__ag) continue;
                const st = n.__ag;
                if (id !== null && String(n.id) === id) {
                    st.running = true;
                    st.executedText = "processing…";
                } else if (st.running) {
                    // Нода больше не исполняется: завершаем её строку.
                    // The node is no longer executing: finalize its bar.
                    finishRunning(n, "done");
                }
                safe(() => updateBar(n), "executing bar");
            }
        });
        api.addEventListener("progress", (ev) => {
            const d = ev.detail || {};
            if (!d.max) return;
            const pct = Math.round((d.value / d.max) * 100);
            const target = d.node != null ? String(d.node) : null;
            const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
            for (const n of nodes) {
                if (!n || n.comfyClass !== NODE_CLASS || !n.__ag) continue;
                const st = n.__ag;
                if (!st.running) continue;
                if (target !== null && String(n.id) !== target) continue;
                st.executedText = "processing… " + pct + "%";
                safe(() => updateBar(n), "progress bar");
            }
        });
        api.addEventListener("executed", (ev) => {
            const d = ev.detail || {};
            const node = app.graph.getNodeById(d.node);
            if (!node || node.comfyClass !== NODE_CLASS || !node.__ag) return;
            let text = "done · " + baseText(node);
            const out = d.output || {};
            if (out.filepath && out.filepath.length) text = "done: " + String(out.filepath[0]);
            else if (out.text && out.text.length) text = String(out.text[0]);
            node.__ag.running = false;
            node.__ag.executedText = text;
            safe(() => updateBar(node), "executed bar");
        });
        api.addEventListener("execution_success", () => {
            const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
            for (const n of nodes) {
                if (n && n.comfyClass === NODE_CLASS) finishRunning(n, "done");
            }
        });
        api.addEventListener("execution_interrupted", () => {
            const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
            for (const n of nodes) {
                if (n && n.comfyClass === NODE_CLASS) finishRunning(n, "stopped");
            }
        });
        api.addEventListener("execution_error", (ev) => {
            const d = ev.detail || {};
            const badId = d.node_id != null ? String(d.node_id) : null;
            const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
            for (const n of nodes) {
                if (!n || n.comfyClass !== NODE_CLASS || !n.__ag || !n.__ag.running) continue;
                if (badId !== null && String(n.id) === badId) {
                    n.__ag.running = false;
                    n.__ag.executedText = "error · see console";
                    safe(() => updateBar(n), "error bar");
                } else {
                    finishRunning(n, "done");
                }
            }
        });
    },
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS) return;
        if (typeof node.addDOMWidget !== "function") return;
        safe(() => attach(node), "attach");
    },
});