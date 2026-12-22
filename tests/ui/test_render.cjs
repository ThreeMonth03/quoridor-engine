"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");

const staticDir = join(__dirname, "../../quoridor/ui/static");
const page = readFileSync(join(staticDir, "index.html"), "utf8");

class Element {
    constructor(document) {
        this.document = document;
    }

    style = {
        setProperty: (name, value) => {
            this.style[name] = value;
        },
    };
    clientWidth = 340;
    scrollTop = 0;
    attributes = {};
    children = [];
    dataset = {};
    events = {};
    textContent = "";
    classes = new Set();
    classList = {
        contains: (name) => this.attributes.class?.split(" ").includes(name),
        toggle: (name, enabled) => {
            if (enabled) this.classes.add(name);
            else this.classes.delete(name);
        },
    };

    setAttribute(name, value) {
        this.attributes[name] = String(value);
        if (name.startsWith("data-")) this.dataset[name.slice(5)] = value;
    }
    hasAttribute(name) {
        return name in this.attributes;
    }

    append(...children) {
        for (const child of children) {
            if (child instanceof Element) child.parent = this;
        }
        this.children.push(...children);
    }
    remove() {
        this.parent.children.splice(this.parent.children.indexOf(this), 1);
    }
    focus() {
        this.document.activeElement = this;
        this.events.focus?.();
    }
    setPointerCapture() {}

    add(child) {
        this.append(child);
    }
    replaceChildren(...children) {
        this.children = [];
        this.append(...children);
    }
    addEventListener(name, listener) {
        this.events[name] = listener;
    }
    closest() {
        return this.dataset.action ? this : null;
    }
    showModal() {
        this.open = true;
    }
    close() {
        this.open = false;
    }

    getScreenCTM() {
        const [x, y] = (this.attributes.transform || "0 0")
            .match(/\d+/g)
            .map(Number);
        // Simulate a board scaled to half size and offset in the viewport.
        return { inverse: () => ({ x, y }) };
    }
}

class SvgElement extends Element {
    // Browsers only reflect the hidden attribute on HTML elements.
    get hidden() {
        return "hidden" in this.attributes;
    }
    set hidden(value) {
        throw new Error("Set the hidden attribute on SVG elements");
    }

    toggleAttribute(name, force) {
        if (force) this.attributes[name] = "";
        else delete this.attributes[name];
    }
}

class DOMPoint {
    constructor(x, y) {
        Object.assign(this, { x, y });
    }

    matrixTransform({ x, y }) {
        return { x: (this.x - 10) * 2 - x, y: (this.y - 20) * 2 - y };
    }
}

function snapshot({ record = [], state = {}, ...overrides } = {}) {
    return {
        id: "game",
        record,
        legal: [],
        thinking: false,
        analysis: [],
        analysis_pending: false,
        can_undo: !!record.length,
        seats: [{ kind: "human" }, { kind: "engine", player: "search" }],
        ...overrides,
        state: {
            size: 5,
            players: 2,
            walls: 3,
            max_plies: 0,
            pawns: ["c1", "c5"],
            walls_left: [3, 3],
            placed: [],
            to_move: 0,
            winner: null,
            result: "ongoing",
            ...state,
        },
    };
}

async function ui(
    initial = snapshot(),
    { enginePlayers = ["search", "greedy", "random"], createGame } = {},
) {
    const svgIds = new Set(
        Array.from(page.matchAll(/<svg\b[^>]*\bid="([^"]+)"/g), ([, id]) => id),
    );
    const document = {
        activeElement: null,
        events: {},
        getElementById: (id) => elements[id],
        createElement: () => new Element(document),
        createElementNS: () => new SvgElement(document),
        addEventListener(name, listener) {
            this.events[name] = listener;
        },
    };
    const elements = Object.fromEntries(
        Array.from(page.matchAll(/\bid="([^"]+)"/g), ([, id]) => [
            id,
            svgIds.has(id) ? new SvgElement(document) : new Element(document),
        ]),
    );
    elements["setup-form"].elements = {
        players: { value: "2", addEventListener() {} },
    };
    const fields = new Map([
        ["size", "5"],
        ["players", "2"],
        ["walls", "3"],
    ]);
    const requests = [];
    let nextPoll;
    let response = initial;
    const window = {
        document,
        DOMPoint,
        ResizeObserver: class {
            constructor(callback) {
                this.callback = callback;
            }
            observe(element) {
                element.resize = (width) => {
                    element.clientWidth = width;
                    this.callback([{ contentRect: { width } }]);
                };
            }
        },
        Option: class {
            constructor(text, value) {
                Object.assign(this, { text, value });
            }
        },
        FormData: class {
            get(key) {
                return fields.get(key);
            }
        },
        clearTimeout(callback) {
            if (nextPoll === callback) nextPoll = undefined;
        },
        setTimeout(callback) {
            nextPoll = callback;
            return callback;
        },
        async fetch(path, options = {}) {
            requests.push([
                path,
                options.body === undefined
                    ? undefined
                    : JSON.parse(options.body),
            ]);
            if (path === "/api/options") {
                return {
                    ok: true,
                    json: async () => ({ engine_players: enginePlayers }),
                };
            }
            if (path === "/api/games" && createGame)
                return createGame(requests.at(-1)[1]);
            return { ok: true, json: async () => response };
        },
    };
    const { start } = await import("../../quoridor/ui/static/game.mjs");
    const render = start(window);
    await new Promise(setImmediate);
    const board = elements.board;
    return {
        elements,
        requests,
        board,
        fields,
        render,
        key(key, target = board, overrides) {
            let prevented = false;
            document.events.keydown({
                key,
                target,
                preventDefault() {
                    prevented = true;
                },
                ...overrides,
            });
            return prevented;
        },
        async poll(next) {
            response = next;
            assert.ok(nextPoll);
            await nextPoll();
        },
        respond(next) {
            response = next;
        },
        drawn: (className) =>
            board.children.filter(({ attributes }) =>
                attributes.class?.split(" ").includes(className),
            ),
    };
}

function withClass(parent, name) {
    return parent.children.filter(({ attributes }) =>
        attributes.class?.split(" ").includes(name),
    );
}

function analysis(ply, seat, win_probability, action, reply) {
    return {
        ply,
        seat,
        win_probability,
        action,
        pv: [action, reply].filter(Boolean),
    };
}

function extent(target, axis) {
    const offset = Number(target.attributes.transform.match(/\d+/g)[axis]);
    const values = target.attributes.points
        .split(" ")
        .map((point) => Number(point.split(",")[axis]) + offset);
    return [Math.min(...values), Math.max(...values)];
}

function pointer(target, dx, dy) {
    const [x, y] = target.attributes.transform.match(/\d+/g).map(Number);
    return { target, clientX: (x + dx) / 2 + 10, clientY: (y + dy) / 2 + 20 };
}

test("game panels follow reading order and the icon is inline", () => {
    const ids = [
        "board-title",
        "turn",
        "probability-title",
        "moves-title",
        "players-title",
        "analysis-title",
    ];
    const positions = ids.map((id) => page.indexOf(`id="${id}"`));
    assert.ok(
        positions.every(
            (position, index) => position > (positions[index - 1] ?? -1),
        ),
    );
    assert.match(page, /<link rel="icon"[^>]+href="data:image\/svg\+xml,/);
});

test("wall hit zones meet at groove midpoints and reach the board edges", async () => {
    for (const size of [3, 5, 9]) {
        const { drawn } = await ui(snapshot({ state: { size } }));
        const targets = drawn("wall-target");
        assert.equal(targets.length, (size - 1) ** 2);
        for (let index = 0; index < size - 1; index++) {
            const row = targets.slice(
                index * (size - 1),
                (index + 1) * (size - 1),
            );
            const column = targets
                .filter((_, i) => i % (size - 1) === index)
                .reverse();
            for (const [axis, line] of [row, column].entries()) {
                line.forEach((target, i) => {
                    const start = i === 0 ? 0 : (i + 0.5) * 64;
                    const end = i === size - 2 ? size * 64 : (i + 1.5) * 64;
                    assert.deepEqual(extent(target, axis), [start, end]);
                });
            }
        }
    }
});

test("wall preview and click use the same orientation within one junction", async () => {
    const { board, drawn, elements, requests } = await ui(
        snapshot({ legal: ["b2h", "b2v"] }),
    );
    const target = drawn("wall-target").find(
        ({ dataset }) => dataset.anchor === "b2",
    );
    for (const [dx, dy, action] of [
        [-5, 1, "b2h"],
        [0, -5, "b2v"],
        [4, 4, "b2h"],
    ]) {
        const event = pointer(target, dx, dy);
        board.events.pointermove(event);
        assert.equal(
            elements["board-hint"].textContent,
            `Place wall ${action}.`,
        );
        const { width, height } = drawn("preview")[0].attributes;
        assert.equal(Number(width) > Number(height), action.endsWith("h"));
        board.events.click(event);
        assert.deepEqual(requests.at(-1), [
            "/api/games/game/actions",
            { action },
        ]);
        await new Promise(setImmediate);
    }
});

test("unavailable orientation previews without submitting and legal walls take keyboard focus", async () => {
    const { board, drawn, elements, requests } = await ui(
        snapshot({ legal: ["b2v"] }),
    );
    const target = drawn("wall-target").find(
        ({ dataset }) => dataset.anchor === "b2",
    );
    const event = pointer(target, 0, 0);
    board.events.pointermove(event);
    assert.equal(
        elements["board-hint"].textContent,
        "Wall b2h is unavailable.",
    );
    board.events.click(event);
    assert.equal(requests.length, 2);

    const [control, ...others] = drawn("wall-control");
    assert.equal(others.length, 0);
    assert.equal(control.attributes.tabindex, "0");
    assert.equal(control.attributes["aria-label"], "Place wall b2v");
    board.events.focusin({ target: control });
    assert.equal(elements["board-hint"].textContent, "Place wall b2v.");
    for (const key of ["Enter", " "]) {
        let prevented = false;
        board.events.keydown({
            key,
            target: control,
            preventDefault() {
                prevented = true;
            },
        });
        assert.equal(prevented, true);
        assert.deepEqual(requests.at(-1), [
            "/api/games/game/actions",
            { action: "b2v" },
        ]);
        await new Promise(setImmediate);
    }
    assert.equal(requests.length, 4);
});

test("touch previews an orientation and places it only on a second tap", async () => {
    const { board, drawn, elements, requests } = await ui(
        snapshot({ legal: ["b2v"] }),
    );
    const target = drawn("wall-target").find(
        ({ dataset }) => dataset.anchor === "b2",
    );
    function tap(dx, dy) {
        const event = { ...pointer(target, dx, dy), pointerType: "touch" };
        board.events.pointerdown(event);
        board.events.pointermove(event);
        board.events.pointerleave(event);
        board.events.click(event);
    }
    tap(0, -5);
    assert.equal(elements["board-hint"].textContent, "Tap again to place b2v.");
    assert.equal(drawn("preview")[0].attributes.class, "preview legal");
    tap(5, 0);
    assert.equal(
        elements["board-hint"].textContent,
        "Wall b2h is unavailable.",
    );
    tap(0, -5);
    assert.equal(requests.length, 2);
    tap(0, -5);
    assert.deepEqual(requests.at(-1), [
        "/api/games/game/actions",
        { action: "b2v" },
    ]);
});

test("setup lists available players and shows network startup and rejection", async () => {
    const basePlayers = ["search", "greedy", "random"];
    const initial = snapshot();
    const choices = (elements) =>
        elements[
            "seat-settings"
        ].children[1].children[1].children[1].children[0].children.map(
            ({ value }) => value,
        );
    const withoutNetwork = await ui(initial);
    assert.deepEqual(choices(withoutNetwork.elements), basePlayers);

    let finish;
    const pending = new Promise((resolve) => {
        finish = resolve;
    });
    const { elements, fields } = await ui(initial, {
        enginePlayers: [...basePlayers, "network"],
        createGame: ({ seats }) =>
            seats[1].player === "network"
                ? pending
                : { ok: true, json: async () => initial },
    });
    assert.deepEqual(choices(elements), [...basePlayers, "network"]);
    fields.set("South-kind", "human");
    fields.set("North-kind", "engine");
    fields.set("North-player", "network");
    fields.set("North-movetime", "150");
    elements["new-game"].events.click();
    const submit = elements["setup-form"].events.submit({
        preventDefault() {},
    });
    assert.equal(
        elements["setup-status"].textContent,
        "Starting network engine...",
    );
    assert.equal(elements["start-game"].disabled, true);
    const error =
        "Network engine could not set up the game: unsupported board size";
    finish({ ok: false, json: async () => ({ error }) });
    await submit;
    assert.equal(elements.setup.open, true);
    assert.equal(elements["setup-error"].textContent, error);
    assert.equal(elements["setup-status"].textContent, "");
    assert.equal(elements["start-game"].disabled, false);
});

test("game over shows the winner or draw and opens setup from the board", async () => {
    const { drawn, elements, render } = await ui();
    assert.equal(elements["game-over"].hidden, true);
    render(snapshot({ state: { to_move: null, winner: 1, result: "win" } }));
    assert.equal(elements["game-over"].hidden, false);
    assert.equal(elements["board-result"].textContent, "North wins");
    assert.equal(elements["board-result"].className, "north");
    assert.equal(elements.turn.textContent, "North wins");
    assert.equal(elements["turn-detail"].textContent, "Game over");
    assert.equal(drawn("wall-target").length, 0);
    elements["board-new-game"].events.click();
    assert.equal(elements.setup.open, true);

    render(snapshot({ state: { to_move: null, result: "draw" } }));
    assert.equal(elements["board-result"].textContent, "Draw");
    assert.equal(elements["board-result"].className, "");
    assert.equal(elements.turn.textContent, "Draw");
    render(snapshot());
    assert.equal(elements["game-over"].hidden, true);
});

test("last action follows the record through moves, wall placement, pass and undo", async () => {
    const { drawn, render } = await ui();
    const ring = () =>
        drawn("last-pawn-move").map(({ attributes }) => [
            attributes.cx,
            attributes.cy,
            attributes.class,
        ]);
    const record = ["c2", "b1v", "a2h", "c4", "c3"];
    const state = { pawns: ["c3", "c4"], placed: ["b1v", "a2h"], to_move: 1 };
    render(
        snapshot({
            record: record.slice(0, 1),
            state: { pawns: ["c2", "c5"], to_move: 1 },
        }),
    );
    assert.deepEqual(ring(), [["160", "288", "last-pawn-move south"]]);
    render(snapshot({ record, state }));
    assert.deepEqual(ring(), [["160", "224", "last-pawn-move south"]]);
    assert.equal(drawn("last-wall").length, 0);

    render(
        snapshot({
            record: record.slice(0, 3),
            state: { ...state, pawns: ["c2", "c5"] },
        }),
    );
    assert.deepEqual(ring(), []);
    assert.equal(drawn("placed-wall").length, 2);
    assert.equal(drawn("last-wall")[0], drawn("placed-wall")[1]);

    const fourSeats = Array(4).fill({ kind: "human" });
    const fourPlayer = { players: 4, placed: ["a1h"], to_move: 2 };
    render(
        snapshot({
            record: ["a1h", "b2"],
            seats: fourSeats,
            state: { ...fourPlayer, size: 4, pawns: ["c1", "b2", "b4", "d3"] },
        }),
    );
    assert.deepEqual(ring(), [["32", "160", "last-pawn-move west"]]);
    render(
        snapshot({
            record: ["b1v", "b2", "a1v", "c3", "pass"],
            seats: fourSeats,
            state: {
                ...fourPlayer,
                size: 3,
                pawns: ["b1", "b2", "b3", "c3"],
                placed: ["b1v", "a1v"],
                walls_left: [0, 1, 0, 1],
                to_move: 1,
            },
        }),
    );
    assert.deepEqual(ring(), []);
    assert.equal(drawn("last-wall").length, 0);
    render(snapshot());
    assert.deepEqual(ring(), []);
    assert.equal(drawn("placed-wall").length, 0);
});

test("analysis scores retain the engine seat after the turn changes", async () => {
    const { elements, render } = await ui();
    const scores = [
        ["cp", 18, "+0.18 steps for North"],
        ["cp", -25, "-0.25 steps for North"],
        ["win", 3, "mate in 3 for North"],
        ["loss", 4, "mate in 4 against North"],
        [null, null, "Unavailable"],
    ];
    for (const [score_type, score, expected] of scores) {
        render(
            snapshot({
                info: { score_type, score, depth: 3, pv: ["c4"] },
                info_seat: 1,
            }),
        );
        assert.equal(elements.score.textContent, expected);
        assert.equal(elements["analysis-seat"].textContent, "North");
        assert.equal(elements.turn.textContent, "South to move");
    }
    render(
        snapshot({
            seats: [{ kind: "human" }, { kind: "engine", player: "network" }],
            info: { score_type: "cp", score: 48, depth: 3, pv: ["c4"] },
            info_seat: 1,
        }),
    );
    assert.equal(elements.score.textContent, "74% expected for North");
    render(
        snapshot({
            state: {
                players: 4,
                pawns: ["c1", "e3", "c5", "a3"],
                walls_left: [2, 2, 2, 2],
            },
            seats: [
                { kind: "human" },
                { kind: "engine", player: "network" },
                { kind: "human" },
                { kind: "human" },
            ],
            info: { score_type: "cp", score: 10, depth: 3, pv: ["c4"] },
            info_seat: 1,
        }),
    );
    assert.match(elements.score.textContent, /^35% expected for /);
});

test("probability chart polls on human turns and truncates after undo or a new game", async () => {
    const initial = snapshot({ analysis_pending: true });
    const { elements, requests, poll, render } = await ui(initial);
    const chart = elements["probability-chart"];
    assert.equal(chart.hidden, true);
    const first = analysis(0, 0, [0.52, 0.48], "c2");
    const second = analysis(1, 1, [0.84, 0.16], "b1h");
    const next = snapshot({ record: ["c2"], analysis: [first, second] });
    await poll(next);
    assert.deepEqual(requests.at(-1), ["/api/games/game", undefined]);
    assert.equal(chart.hidden, false);
    assert.equal(withClass(chart, "probability-line").length, 1);
    assert.equal(
        withClass(chart, "probability-reference")[0].attributes.y1,
        "69",
    );
    const points = withClass(chart, "probability-point");
    assert.equal(points.length, 2);
    assert.ok(
        Number(points[0].attributes.cy) > Number(points[1].attributes.cy),
    );

    const target = withClass(chart, "probability-target")[0];
    chart.events.pointermove({ target, pointerId: 1, clientX: 323 / 2 + 10 });
    assert.equal(
        elements["probability-detail"].textContent,
        "Ply 1 / c2 / South 84.0% / North 16.0%",
    );
    chart.events.pointerleave();
    assert.equal(elements["probability-detail"].textContent, "");
    chart.focus();
    assert.equal(
        chart.attributes["aria-valuetext"],
        elements["probability-detail"].textContent,
    );

    render(snapshot({ analysis: [first] }));
    assert.equal(withClass(chart, "probability-point").length, 1);
    render(snapshot({ id: "replacement", analysis_pending: true }));
    assert.equal(withClass(chart, "probability-point").length, 0);
    assert.equal(chart.hidden, true);
});

test("four-player chart shows each seat and leaves gaps for unscored positions", async () => {
    const { elements } = await ui(
        snapshot({
            state: {
                players: 4,
                pawns: ["c1", "a3", "c5", "e3"],
                walls_left: [2, 2, 2, 2],
            },
            seats: Array(4).fill({ kind: "human" }),
            record: ["c2", "b3"],
            analysis: [
                analysis(0, 0, [0.4, 0.2, 0.2, 0.2], "c2"),
                analysis(1, 1, null, "b3"),
                analysis(2, 2, [0.2, 0.2, 0.4, 0.2], "c4"),
            ],
        }),
    );
    const chart = elements["probability-chart"];
    assert.equal(withClass(chart, "probability-reference").length, 0);
    const lines = withClass(chart, "probability-line");
    assert.deepEqual(
        lines.map(({ attributes }) => attributes.class),
        [
            "probability-line south",
            "probability-line west",
            "probability-line north",
            "probability-line east",
        ],
    );
    assert.ok(lines.every(({ attributes }) => /^M .* M /.test(attributes.d)));
    assert.equal(withClass(chart, "probability-point").length, 8);
    chart.resize(290);
    assert.equal(chart.attributes.viewBox, "0 0 290 156");
    assert.equal(chart.attributes["aria-valuenow"], "2");
    const labels = withClass(chart, "probability-label");
    assert.deepEqual(labels.map(({ textContent }) => textContent).sort(), [
        "East",
        "North",
        "South",
        "West",
    ]);
    const ys = labels.map(({ attributes }) => Number(attributes.y));
    assert.ok(ys.every((y, index) => !index || ys[index - 1] - y >= 16));
    assert.ok(labels.every(({ attributes }) => Number(attributes.x) === 245));
    const bar = elements["probability-bar"];
    assert.equal(
        bar.attributes["aria-label"],
        "Win probability: South 20%, West 20%, North 40%, East 20%",
    );
    assert.deepEqual(
        bar.children.map(({ style }) => style.flexBasis),
        ["20%", "20%", "40%", "20%"],
    );
    chart.focus();
    assert.equal(
        elements["probability-detail"].textContent,
        "Ply 2 / b3 / South 20.0% / West 20.0% / North 40.0% / East 20.0%",
    );
});

test("best move is off by default and marks a pawn or wall and its reply on human turns", async () => {
    assert.doesNotMatch(page, /Shortest paths|show-paths/);
    assert.match(page, /<input type="checkbox" id="show-best-move">/);
    for (const size of [3, 4, 5, 6, 7, 8, 9]) {
        for (const players of [2, 4]) {
            const state = {
                size,
                players,
                pawns: ["b1", "b3", "a2", "c2"].slice(0, players),
                walls_left: Array(players).fill(1),
            };
            const seats = Array(players).fill({ kind: "human" });
            seats[1] = { kind: "engine", player: "search" };
            const position = { state, seats, legal: ["b2", "b1h"] };
            const probabilities = Array(players).fill(1 / players);
            const initial = snapshot({
                ...position,
                analysis: [analysis(0, 0, probabilities, "b2", "a1v")],
            });
            const { elements, drawn, render } = await ui(initial);
            const hints = () => drawn("move-hints")[0].children;
            assert.equal(hints().length, 0);
            elements["show-best-move"].checked = true;
            elements["show-best-move"].events.change();
            const [pawn, wallReply] = hints().map(
                ({ attributes }) => attributes,
            );
            assert.equal(pawn["aria-label"], "Best move b2");
            assert.equal(pawn.y, String((size - 1.5) * 64 - 24));
            assert.equal(pawn.width, pawn.height);
            assert.equal(wallReply["aria-label"], "Expected reply a1v");
            assert.ok(Number(wallReply.width) < Number(wallReply.height));
            assert.equal(
                wallReply.class,
                `move-hint ${players === 2 ? "north" : "west"} reply`,
            );

            render(
                snapshot({
                    ...position,
                    analysis: [analysis(0, 0, probabilities, "b1h", "a2")],
                }),
            );
            const [wall, pawnReply] = hints().map(
                ({ attributes }) => attributes,
            );
            assert.equal(wall["aria-label"], "Best move b1h");
            assert.ok(Number(wall.width) > Number(wall.height));
            assert.equal(pawnReply["aria-label"], "Expected reply a2");

            render(
                snapshot({
                    ...position,
                    record: ["b2"],
                    analysis: initial.analysis,
                }),
            );
            assert.equal(hints().length, 0);
            const engineTurn = analysis(1, 1, probabilities, "a2", "b1h");
            render(
                snapshot({
                    ...position,
                    state: { ...state, to_move: 1 },
                    record: ["b2"],
                    thinking: true,
                    legal: ["a2"],
                    analysis: [...initial.analysis, engineTurn],
                }),
            );
            assert.equal(hints().length, 0);
            render(initial);
            assert.equal(hints().length, 2);
            assert.equal(elements["recommended-moves"].children.length, 1);
            elements["show-best-move"].checked = false;
            elements["show-best-move"].events.change();
            assert.equal(hints().length, 0);
        }
    }
});

test("a forced pass uses the turn control or text for a reply", async () => {
    const { elements, drawn, render } = await ui();
    elements["show-best-move"].checked = true;
    const probabilities = [0.5, 0.5];
    render(
        snapshot({
            legal: ["pass"],
            analysis: [analysis(0, 0, probabilities, "pass", "c4")],
        }),
    );
    assert.equal(elements.pass.hidden, false);
    assert.ok(elements.pass.classes.has("suggested"));
    assert.equal(
        drawn("move-hints")[0].children[0].attributes["aria-label"],
        "Expected reply c4",
    );

    render(
        snapshot({
            legal: ["c2"],
            analysis: [analysis(0, 0, probabilities, "c2", "pass")],
        }),
    );
    assert.equal(elements.pass.hidden, true);
    assert.ok(!elements.pass.classes.has("suggested"));
    assert.equal(elements["pass-hints"].textContent, "North would pass");
});

test("chart, list and keyboard review the same position and block moves", async () => {
    const first = analysis(0, 0, [0.7, 0.3], "c3", "b3");
    first.candidates = [
        first,
        analysis(0, 0, [0.54, 0.46], "c2", "b1h"),
        analysis(0, 0, [0.5, 0.5], "b1", "c4"),
    ].map(({ action, pv, win_probability }) => ({
        action,
        pv,
        win_probability,
    }));
    const next = snapshot({
        record: ["c2", "c4", "b2"],
        state: { pawns: ["b2", "c4"], to_move: 1 },
        legal: ["c3", "b2h", "pass"],
        analysis: [first],
    });
    const { elements, board, drawn, key, requests } = await ui(next);
    elements["show-best-move"].checked = true;
    const chart = elements["probability-chart"];
    const [hit] = withClass(chart, "probability-target");
    const [dest] = drawn("destination");
    const event = { target: hit, button: 0, pointerId: 1, clientX: 72 };
    chart.events.pointerdown(event);
    assert.equal(chart.attributes["aria-valuenow"], "1");
    assert.equal(elements.turn.textContent, "Viewing move 1 of 3");
    assert.equal(elements["back-to-live"].hidden, false);
    assert.equal(drawn("destination").length, 0);
    assert.equal(drawn("wall-target").length, 0);
    assert.equal(elements.pass.hidden, true);
    board.events.click({ target: dest });
    board.events.keydown({ target: dest, key: "Enter", preventDefault() {} });
    elements.pass.events.click();
    assert.equal(
        requests.filter(([url]) => url.endsWith("/actions")).length,
        0,
    );
    const [played] = withClass(drawn("move-hints")[0], "played");
    assert.equal(played.attributes["aria-label"], "Played next c4");
    chart.events.pointermove({ ...event, target: chart, clientX: 118 });
    assert.equal(chart.attributes["aria-valuenow"], "2");
    chart.events.lostpointercapture();
    elements.record.children[0].children[0].events.click();
    assert.equal(chart.attributes["aria-valuenow"], "1");
    assert.equal(
        elements.record.children[0].children[0].attributes["aria-current"],
        "true",
    );
    assert.equal(key("ArrowRight"), true);
    assert.equal(chart.attributes["aria-valuenow"], "2");
    assert.equal(key("ArrowLeft", { closest: () => elements.setup }), false);
    assert.equal(chart.attributes["aria-valuenow"], "2");
    assert.equal(key("ArrowLeft", board, { repeat: true }), true);
    assert.equal(chart.attributes["aria-valuenow"], "1");
    assert.equal(key("Home"), true);
    assert.equal(chart.attributes["aria-valuenow"], "0");
    const moves = elements["recommended-moves"].children;
    assert.equal(moves.length, 3);
    const alternate = moves[1].children[0];
    assert.equal(alternate.children[1].textContent, "54%");
    const hintLabels = () =>
        drawn("move-hints")[0].children.map(
            ({ attributes }) => attributes["aria-label"],
        );
    alternate.events.pointerenter({ pointerType: "mouse" });
    assert.deepEqual(hintLabels().slice(0, 2), [
        "Recommended move c2",
        "Expected reply b1h",
    ]);
    alternate.events.pointerleave();
    assert.equal(hintLabels()[0], "Best move c3");
    alternate.focus();
    assert.equal(hintLabels()[0], "Recommended move c2");
    alternate.events.blur();
    alternate.events.click();
    assert.equal(alternate.attributes["aria-pressed"], "true");
    assert.equal(hintLabels()[0], "Recommended move c2");
    assert.match(elements["recommendation-change"].textContent, /16 pp lower/);
    assert.equal(key("End"), true);
    assert.equal(chart.attributes["aria-valuenow"], "3");
    assert.equal(elements["back-to-live"].hidden, true);
    key("ArrowLeft");
    key("Escape");
    assert.equal(elements["back-to-live"].hidden, true);
    key("ArrowLeft");
    elements["back-to-live"].events.click();
    assert.equal(elements["back-to-live"].hidden, true);
});

test("analysis and engine turns preserve the review and update the chart and marks", async () => {
    const first = analysis(0, 0, [0.55, 0.45], "c2");
    const second = analysis(1, 1, [0.32, 0.68], "c4", "b2h");
    const twoMoves = ["d1", "b5"];
    const initial = snapshot({
        record: twoMoves,
        analysis: [first],
        thinking: true,
    });
    const { board, drawn, elements, key, poll } = await ui(initial);
    elements["show-best-move"].checked = true;
    key("ArrowLeft");
    const pawns = drawn("pawn");
    const grid = board.children[0];
    const next = snapshot({
        record: [...twoMoves, "d2"],
        state: { pawns: ["d2", "b5"], to_move: 1 },
        analysis: [first, second],
    });
    await poll(next);
    assert.equal(elements.turn.textContent, "Viewing move 1 of 3");
    assert.equal(board.children[0], grid);
    assert.deepEqual(drawn("pawn"), pawns);
    assert.equal(
        elements["probability-headline"].children[0].children[0].textContent,
        "32%",
    );
    assert.equal(
        elements["probability-change"].textContent,
        "-23 pp on the last move",
    );
    const bar = elements["probability-bar"];
    assert.equal(
        bar.attributes["aria-label"],
        "Win probability: South 32%, North 68%",
    );
    assert.deepEqual(
        bar.children.map(({ style }) => style.flexBasis),
        ["32%", "68%"],
    );
    const mark = "? Best was c2 (55%)";
    assert.equal(
        elements.record.children[0].children[0].children[3].textContent,
        mark,
    );
    const chart = elements["probability-chart"];
    const [marker] = withClass(
        withClass(chart, "probability-marks")[0],
        "probability-mark",
    );
    const [, point] = withClass(chart, "probability-point");
    assert.equal(marker.attributes.x, point.attributes.cx);
    assert.equal(marker.attributes.y, point.attributes.cy);
    assert.equal(marker.children[0].textContent, mark);
    assert.deepEqual(
        drawn("move-hints")[0].children.map(
            ({ attributes }) => attributes["aria-label"],
        ),
        ["Best move c4", "Expected reply b2h", "Played next b5"],
    );
});

test("undo and a new game return to live even when the selected ply still exists", async () => {
    const initial = snapshot({ record: ["c2", "c4", "b2"] });
    const { elements, key, render, respond } = await ui(initial);
    const chart = elements["probability-chart"];
    key("Home");
    const undone = snapshot({ record: ["c2", "c4"] });
    respond(undone);
    assert.equal(key("u"), false);
    await new Promise(setImmediate);
    assert.equal(chart.attributes["aria-valuenow"], "2");
    assert.equal(elements["back-to-live"].hidden, true);
    key("Home");
    key("n");
    assert.equal(elements.setup.open, true);
    respond(snapshot({ id: "new-game" }));
    await elements["setup-form"].events.submit({ preventDefault() {} });
    assert.equal(elements.setup.open, false);
    assert.equal(chart.attributes["aria-valuemax"], "0");
    assert.equal(elements["back-to-live"].hidden, true);
    assert.equal(elements.turn.textContent, "South to move");

    render(undone);
    key("Home");
    render(snapshot({ id: "replacement-with-moves", record: ["c2", "c4"] }));
    assert.equal(chart.attributes["aria-valuenow"], "2");
    assert.equal(elements["back-to-live"].hidden, true);
});
