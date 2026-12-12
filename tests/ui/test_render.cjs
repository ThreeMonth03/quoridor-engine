"use strict";

const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {test} = require("node:test");
const {createContext, runInContext} = require("node:vm");

const staticDir = join(__dirname, "../../quoridor/ui/static");
const script = readFileSync(join(staticDir, "app.js"), "utf8");
const page = readFileSync(join(staticDir, "index.html"), "utf8");

class Element {
    attributes = {};
    children = [];
    dataset = {};
    events = {};
    textContent = "";
    classList = {toggle() {}};

    setAttribute(name, value) {
        this.attributes[name] = String(value);
        if (name.startsWith("data-")) this.dataset[name.slice(5)] = value;
    }

    append(...children) { this.children.push(...children); }
    add(child) { this.append(child); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(name, listener) { this.events[name] = listener; }
    closest() { return this.dataset.action ? this : null; }
    showModal() { this.open = true; }

    getScreenCTM() {
        const [x, y] = this.attributes.transform.match(/\d+/g).map(Number);
        // Simulate a board scaled to half size and offset in the viewport.
        return {inverse: () => ({x, y})};
    }
}

class DOMPoint {
    constructor(x, y) { Object.assign(this, {x, y}); }

    matrixTransform({x, y}) {
        return {x: (this.x - 10) * 2 - x, y: (this.y - 20) * 2 - y};
    }
}

function snapshot({record = [], state = {}, ...overrides} = {}) {
    return {
        id: "game", record, legal: [], thinking: false, can_undo: !!record.length,
        seats: [{kind: "human"}, {kind: "engine", player: "search"}],
        ...overrides,
        state: {
            size: 5, players: 2, pawns: ["c1", "c5"], walls_left: [3, 3],
            placed: [], to_move: 0, winner: null, result: "ongoing", ...state,
        },
    };
}

async function ui(initial = snapshot()) {
    const elements = Object.fromEntries(Array.from(page.matchAll(/\bid="([^"]+)"/g),
        ([, id]) => [id, new Element()]));
    elements["setup-form"].elements = {players: {value: "2", addEventListener() {}}};
    const fields = new Map([["size", "5"], ["players", "2"], ["walls", "3"]]);
    const requests = [];
    const context = createContext({
        document: {
            getElementById: (id) => elements[id],
            createElement: () => new Element(),
            createElementNS: () => new Element(),
            addEventListener() {},
        },
        DOMPoint, Option: class {}, FormData: class {get(key) { return fields.get(key); }},
        clearTimeout() {}, setTimeout() {},
        async fetch(path, options) {
            requests.push([path, JSON.parse(options.body)]);
            return {ok: true, json: async () => initial};
        },
    });
    runInContext(script, context);
    await new Promise(setImmediate);
    const board = elements.board;
    return {
        elements, requests, board,
        render(next) {
            context.next = next;
            runInContext("game = next; render();", context);
        },
        drawn: (className) => board.children.filter(
            ({attributes}) => attributes.class?.split(" ").includes(className),
        ),
    };
}

function extent(target, axis) {
    const offset = Number(target.attributes.transform.match(/\d+/g)[axis]);
    const values = target.attributes.points.split(" ").map((point) =>
        Number(point.split(",")[axis]) + offset,
    );
    return [Math.min(...values), Math.max(...values)];
}

function pointer(target, dx, dy) {
    const [x, y] = target.attributes.transform.match(/\d+/g).map(Number);
    return {target, clientX: (x + dx) / 2 + 10, clientY: (y + dy) / 2 + 20};
}

test("wall hit zones meet at groove midpoints and reach the board edges", async () => {
    for (const size of [3, 5, 9]) {
        const {drawn} = await ui(snapshot({state: {size}}));
        const targets = drawn("wall-target");
        assert.equal(targets.length, (size - 1) ** 2);
        for (let index = 0; index < size - 1; index++) {
            const row = targets.slice(index * (size - 1), (index + 1) * (size - 1));
            const column = targets.filter((_, i) => i % (size - 1) === index).reverse();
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
    const {board, drawn, elements, requests} = await ui(snapshot({legal: ["b2h", "b2v"]}));
    const target = drawn("wall-target").find(({dataset}) => dataset.anchor === "b2");
    for (const [dx, dy, action] of [[-5, 1, "b2h"], [0, -5, "b2v"], [4, 4, "b2h"]]) {
        const event = pointer(target, dx, dy);
        board.events.pointermove(event);
        assert.equal(elements["board-hint"].textContent, `Place wall ${action}.`);
        const {width, height} = drawn("preview")[0].attributes;
        assert.equal(Number(width) > Number(height), action.endsWith("h"));
        board.events.click(event);
        assert.deepEqual(requests.at(-1), ["/api/games/game/actions", {action}]);
        await new Promise(setImmediate);
    }
});

test("unavailable orientation previews without submitting and legal walls take keyboard focus", async () => {
    const {board, drawn, elements, requests} = await ui(snapshot({legal: ["b2v"]}));
    const target = drawn("wall-target").find(({dataset}) => dataset.anchor === "b2");
    const event = pointer(target, 0, 0);
    board.events.pointermove(event);
    assert.equal(elements["board-hint"].textContent, "Wall b2h is unavailable.");
    board.events.click(event);
    assert.equal(requests.length, 1);

    const [control, ...others] = drawn("wall-control");
    assert.equal(others.length, 0);
    assert.equal(control.attributes.tabindex, "0");
    assert.equal(control.attributes["aria-label"], "Place wall b2v");
    board.events.focusin({target: control});
    assert.equal(elements["board-hint"].textContent, "Place wall b2v.");
    for (const key of ["Enter", " "]) {
        let prevented = false;
        board.events.keydown({key, target: control, preventDefault() { prevented = true; }});
        assert.equal(prevented, true);
        assert.deepEqual(requests.at(-1), ["/api/games/game/actions", {action: "b2v"}]);
        await new Promise(setImmediate);
    }
    assert.equal(requests.length, 3);
});

test("game over shows the winner or draw and opens setup from the board", async () => {
    const {drawn, elements, render} = await ui();
    assert.equal(elements["game-over"].hidden, true);
    render(snapshot({state: {to_move: null, winner: 1, result: "win"}}));
    assert.equal(elements["game-over"].hidden, false);
    assert.equal(elements["board-result"].textContent, "North wins");
    assert.equal(elements["board-result"].className, "north");
    assert.equal(elements.turn.textContent, "North wins");
    assert.equal(elements["turn-detail"].textContent, "Game over");
    assert.equal(drawn("wall-target").length, 0);
    elements["board-new-game"].events.click();
    assert.equal(elements.setup.open, true);

    render(snapshot({state: {to_move: null, result: "draw"}}));
    assert.equal(elements["board-result"].textContent, "Draw");
    assert.equal(elements["board-result"].className, "");
    assert.equal(elements.turn.textContent, "Draw");
    render(snapshot());
    assert.equal(elements["game-over"].hidden, true);
});

test("last action follows the record through moves, wall placement, pass and undo", async () => {
    const {drawn, render} = await ui();
    const ring = () => drawn("last-pawn-move").map(({attributes}) =>
        [attributes.cx, attributes.cy, attributes.class],
    );
    const record = ["c2", "b1v", "a2h", "c4", "c3"];
    const state = {pawns: ["c3", "c4"], placed: ["b1v", "a2h"], to_move: 1};
    render(snapshot({record: record.slice(0, 1), state: {pawns: ["c2", "c5"], to_move: 1}}));
    assert.deepEqual(ring(), [["160", "288", "last-pawn-move south"]]);
    render(snapshot({record, state}));
    assert.deepEqual(ring(), [["160", "224", "last-pawn-move south"]]);
    assert.equal(drawn("last-wall").length, 0);

    render(snapshot({record: record.slice(0, 3), state: {...state, pawns: ["c2", "c5"]}}));
    assert.deepEqual(ring(), []);
    assert.equal(drawn("placed-wall").length, 2);
    assert.equal(drawn("last-wall")[0], drawn("placed-wall")[1]);

    const fourSeats = Array(4).fill({kind: "human"});
    const fourPlayer = {players: 4, placed: ["a1h"], to_move: 2};
    render(snapshot({
        record: ["a1h", "b2"], seats: fourSeats,
        state: {...fourPlayer, size: 4, pawns: ["c1", "b2", "b4", "d3"]},
    }));
    assert.deepEqual(ring(), [["32", "160", "last-pawn-move west"]]);
    render(snapshot({
        record: ["b1v", "b2", "a1v", "c3", "pass"], seats: fourSeats,
        state: {
            ...fourPlayer, size: 3, pawns: ["b1", "b2", "b3", "c3"],
            placed: ["b1v", "a1v"], walls_left: [0, 1, 0, 1], to_move: 1,
        },
    }));
    assert.deepEqual(ring(), []);
    assert.equal(drawn("last-wall").length, 0);
    render(snapshot());
    assert.deepEqual(ring(), []);
    assert.equal(drawn("placed-wall").length, 0);
});

test("analysis scores retain the engine seat after the turn changes", async () => {
    const {elements, render} = await ui();
    const scores = [
        ["cp", 18, "+0.18 steps for North"], ["cp", -25, "-0.25 steps for North"],
        ["win", 3, "mate in 3 for North"], ["loss", 4, "mate in 4 against North"],
        [null, null, "Unavailable"],
    ];
    for (const [score_type, score, expected] of scores) {
        render(snapshot({info: {score_type, score, depth: 3, pv: ["c4"]}, info_seat: 1}));
        assert.equal(elements.score.textContent, expected);
        assert.equal(elements["analysis-seat"].textContent, "North");
        assert.equal(elements.turn.textContent, "South to move");
    }
});
