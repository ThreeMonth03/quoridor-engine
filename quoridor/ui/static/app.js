"use strict";

const $ = (id) => document.getElementById(id);
const board = $("board");
const chart = $("probability-chart");
const setup = $("setup");
const form = $("setup-form");
const tile = 64;
const inset = 6;
const margin = 30;
const seatOrders = {
    2: ["South", "North"],
    4: ["South", "West", "North", "East"],
};
const goalEdges = {
    South: "top",
    West: "right",
    North: "bottom",
    East: "left",
};
const seatDefaults = Object.fromEntries(
    seatOrders[4].map((name, index) => [
        name,
        {
            kind: index === 0 ? "human" : "engine",
            player: "search",
            movetime_ms: 500,
        },
    ]),
);

let game;
let enginePlayers;
let busy = false;
let generation = 0;
let pollTimer;
let boardKey;
let chartKey;
let hintLayer;
let hintEntry;
let wallPreview;
let hint;

function html(tag, text, className) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    if (className) element.className = className;
    return element;
}

function svg(parent, tag, attributes, label) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) {
        element.setAttribute(key, value);
    }
    if (label !== undefined) element.textContent = label;
    parent.append(element);
    return element;
}

function showText(id, text) {
    const element = $(id);
    if (element.textContent !== text) element.textContent = text;
}

function showError(id, message) {
    showText(id, message || "");
    $(id).hidden = !message;
}

function coordinate(notation) {
    return [notation.charCodeAt(0) - 97, Number(notation[1]) - 1];
}

function center(x, y, size) {
    return [(x + 0.5) * tile, (size - y - 0.5) * tile];
}

function squareName(x, y) {
    return String.fromCharCode(97 + x) + (y + 1);
}

function wallRect(action, size) {
    const [x, y] = center(...coordinate(action), size);
    const length = 112;
    const width = 9;
    const horizontal = action.endsWith("h");
    const w = horizontal ? length : width;
    const h = horizontal ? width : length;
    return {
        x: x + (tile - w) / 2,
        y: y - (tile + h) / 2,
        width: w,
        height: h,
    };
}

function actionAttributes(action, label) {
    return {
        "data-action": action,
        role: "button",
        tabindex: 0,
        "aria-label": label,
    };
}

function humanTurn() {
    return game && game.state.to_move !== null && !game.thinking && !game.error;
}

function drawGrid(size, names) {
    const edge = size * tile;
    board.setAttribute(
        "viewBox",
        [-margin, -margin, edge + 2 * margin, edge + 2 * margin].join(" "),
    );
    svg(board, "rect", {
        x: -6,
        y: -6,
        width: edge + 12,
        height: edge + 12,
        rx: 12,
        class: "board-back",
    });
    for (const name of names) {
        const horizontal = ["top", "bottom"].includes(goalEdges[name]);
        const offset = ["top", "left"].includes(goalEdges[name])
            ? -5
            : edge + 1;
        svg(board, "rect", {
            x: horizontal ? 4 : offset,
            y: horizontal ? offset : 4,
            width: horizontal ? edge - 8 : 4,
            height: horizontal ? 4 : edge - 8,
            rx: 2,
            class: `goal ${name.toLowerCase()}`,
        });
    }

    const squares = svg(board, "g", {});
    for (let y = 0; y < size; y++) {
        const bottom = y * tile;
        const coordinateCenter = bottom + tile / 2;
        svg(
            board,
            "text",
            { x: coordinateCenter, y: edge + 18, class: "coordinate" },
            String.fromCharCode(97 + y),
        );
        svg(
            board,
            "text",
            { x: -19, y: edge - coordinateCenter, class: "coordinate" },
            y + 1,
        );
        for (let x = 0; x < size; x++) {
            svg(squares, "rect", {
                x: x * tile + inset,
                y: bottom + inset,
                width: tile - 2 * inset,
                height: tile - 2 * inset,
                rx: 7,
                class: "square",
            });
        }
    }
}

function drawPawns(state, names) {
    state.pawns.forEach((pawn, seat) => {
        const [x, y] = center(...coordinate(pawn), state.size);
        const marker = svg(board, "g", {
            class: names[seat].toLowerCase(),
            transform: `translate(${x} ${y})`,
        });
        svg(marker, "title", {}, `${names[seat]} on ${pawn}`);
        svg(marker, "circle", { cy: 3, r: 18, class: "pawn-shadow" });
        svg(marker, "circle", { r: 16, class: "pawn" });
        svg(marker, "circle", { cy: -1, r: 8, class: "pawn-center" });
        if (seat === state.to_move)
            svg(marker, "circle", { r: 21, class: "pawn-ring" });
    });
}

function drawDestinations(legal, size, name) {
    for (const action of legal) {
        if (action.length !== 2) continue;
        const [x, y] = center(...coordinate(action), size);
        const target = svg(board, "g", {
            ...actionAttributes(action, `Move to ${action}`),
            class: `destination ${name.toLowerCase()}`,
        });
        svg(target, "rect", {
            x: x - 26,
            y: y - 26,
            width: 52,
            height: 52,
            rx: 7,
        });
        svg(target, "circle", { cx: x, cy: y, r: 8 });
    }
}

function drawWallTarget(x, y, size, anchor) {
    // Adjacent anchors share the groove at its midpoint. At the board edge
    // the outermost anchor owns the entire segment.
    const left = x === 0 ? -tile : -tile / 2;
    const right = x === size - 2 ? tile : tile / 2;
    const top = y === size - 2 ? -tile : -tile / 2;
    const bottom = y === 0 ? tile : tile / 2;
    const points = [
        [-inset, top],
        [inset, top],
        [inset, -inset],
        [right, -inset],
        [right, inset],
        [inset, inset],
        [inset, bottom],
        [-inset, bottom],
        [-inset, inset],
        [left, inset],
        [left, -inset],
        [-inset, -inset],
    ];
    svg(board, "polygon", {
        points: points.map((point) => point.join(",")).join(" "),
        transform: `translate(${(x + 1) * tile} ${(size - y - 1) * tile})`,
        "data-anchor": anchor,
        class: "wall-target",
    });
}

function drawWallTargets(legal, size) {
    for (let y = 0; y < size - 1; y++) {
        for (let x = 0; x < size - 1; x++) {
            const anchor = squareName(x, y);
            drawWallTarget(x, y, size, anchor);
            for (const direction of ["h", "v"]) {
                const action = anchor + direction;
                if (!legal.has(action)) continue;
                svg(board, "rect", {
                    ...wallRect(action, size),
                    ...actionAttributes(action, `Place wall ${action}`),
                    "data-wall": action,
                    class: "wall-control",
                });
            }
        }
    }
}

function pointerWall(event) {
    const target = event.target;
    const anchor = target.dataset.anchor;
    if (!anchor) return undefined;
    const point = new DOMPoint(event.clientX, event.clientY);
    const { x, y } = point.matrixTransform(target.getScreenCTM().inverse());
    return anchor + (Math.abs(x) >= Math.abs(y) ? "h" : "v");
}

function drawLastPawnMove(state, names, record) {
    if (record.at(-1)?.length !== 2) return;
    const seat = (record.length - 1) % state.players;
    const name = names[seat];
    // Earlier turns of this seat may have been wall placements or passes.
    let previous;
    for (
        let index = record.length - 1 - state.players;
        index >= 0;
        index -= state.players
    ) {
        if (record[index].length !== 2) continue;
        previous = coordinate(record[index]);
        break;
    }
    if (!previous) {
        const middle = Math.floor(state.size / 2);
        const last = state.size - 1;
        previous = {
            South: [middle, 0],
            West: [0, last - middle],
            North: [last - middle, last],
            East: [last, middle],
        }[name];
    }
    const [cx, cy] = center(...previous, state.size);
    svg(board, "circle", {
        cx,
        cy,
        r: 20,
        class: `last-pawn-move ${name.toLowerCase()}`,
    });
}

function drawBoard() {
    if (!game) return;
    const { state, record } = game;
    const names = seatOrders[state.players];
    const lastAction = record.at(-1);
    board.replaceChildren();
    drawGrid(state.size, names);
    drawLastPawnMove(state, names, record);
    for (const wall of state.placed || []) {
        svg(board, "rect", {
            ...wallRect(wall, state.size),
            rx: 3,
            class:
                wall === lastAction ? "placed-wall last-wall" : "placed-wall",
        });
    }
    drawPawns(state, names);
    if (humanTurn()) {
        const legal = new Set(game.legal);
        drawDestinations(legal, state.size, names[state.to_move]);
        drawWallTargets(legal, state.size);
    }
    hintLayer = svg(board, "g", { class: "move-hints" });
    hintEntry = undefined;
    wallPreview = svg(board, "rect", {
        rx: 3,
        class: "preview",
        visibility: "hidden",
    });
}

function bestMoveEntry() {
    const { state, record } = game;
    const current = game.analysis?.at(-1);
    return $("show-best-move").checked &&
        humanTurn() &&
        current?.ply === record.length &&
        current.seat === state.to_move &&
        game.legal.includes(current.action)
        ? current
        : null;
}

function drawBestMove() {
    if (!hintLayer) return;
    const { state } = game;
    const entry = bestMoveEntry();
    $("pass").classList.toggle("suggested", entry?.action === "pass");
    const key = JSON.stringify([entry?.action, entry?.pv[1]]);
    if (key === hintEntry) return;
    hintEntry = key;
    hintLayer.replaceChildren();
    if (!entry) return;
    const names = seatOrders[state.players];
    drawHint(entry.action, state.size, names[entry.seat], false);
    drawHint(
        entry.pv[1],
        state.size,
        names[(entry.seat + 1) % state.players],
        true,
    );
}

function drawHint(action, size, name, reply) {
    if (!action) return;
    if (action === "pass") {
        if (reply) {
            svg(
                hintLayer,
                "text",
                {
                    x: (size * tile) / 2,
                    y: -15,
                    class: `pass-reply ${name.toLowerCase()}`,
                },
                `${name} would pass`,
            );
        }
        return;
    }
    const label = `${reply ? "Expected reply" : "Best move"} ${action}`;
    const className = `move-hint ${name.toLowerCase()}${reply ? " reply" : ""}`;
    const [x, y] = center(...coordinate(action), size);
    const shape =
        action.length === 2
            ? { x: x - 24, y: y - 24, width: 48, height: 48 }
            : wallRect(action, size);
    svg(hintLayer, "rect", {
        ...shape,
        rx: 5,
        class: className,
        role: "img",
        "aria-label": label,
    });
}

function previewWall(action) {
    if (!wallPreview) return;
    if (!action || !humanTurn() || busy) {
        wallPreview.setAttribute("visibility", "hidden");
        if (hint) showText("board-hint", hint);
        return;
    }
    const allowed = game.legal.includes(action);
    for (const [key, value] of Object.entries(
        wallRect(action, game.state.size),
    )) {
        wallPreview.setAttribute(key, value);
    }
    wallPreview.setAttribute("class", allowed ? "preview legal" : "preview");
    wallPreview.setAttribute("visibility", "visible");
    showText(
        "board-hint",
        allowed ? `Place wall ${action}.` : `Wall ${action} is unavailable.`,
    );
}

function drawSeats(state, names) {
    const seats = $("seats");
    seats.replaceChildren();
    names.forEach((name, index) => {
        const current = index === state.to_move;
        const seat = game.seats[index];
        const row = html(
            "li",
            undefined,
            `seat-row ${name.toLowerCase()}${current ? " current" : ""}`,
        );
        if (current) row.setAttribute("aria-current", "true");
        const details = html("div");
        const kind =
            seat.kind === "human" ? "Human" : `Engine / ${seat.player}`;
        details.append(
            html("div", name, "seat-name"),
            html("div", kind, "seat-kind"),
        );
        const walls = html("span", undefined, "wall-count");
        const count = state.walls_left[index];
        walls.append(html("strong", count), count === 1 ? " wall" : " walls");
        row.append(html("span", undefined, "seat-color"), details, walls);
        seats.append(row);
    });
}

function drawRecord(names) {
    const list = $("record");
    const entries = game.record.map((action, index) => {
        const name = names[index % names.length];
        const entry = html("li", undefined, name.toLowerCase());
        entry.append(html("span", name), html("code", action));
        return entry;
    });
    list.replaceChildren(...entries);
    list.hidden = entries.length === 0;
    $("empty-record").hidden = entries.length > 0;
    showText("move-count", entries.length ? String(entries.length) : "");
    list.scrollTop = list.scrollHeight;
}

function evaluation(info, name, player, players) {
    if (info.score === null) return "Unavailable";
    if (info.score_type === "cp") {
        if (player === "network") {
            // The network reports win minus loss with two players and its
            // outcome share above an even 25% with four.
            const share =
                players === 4 ? info.score + 25 : (info.score + 100) / 2;
            return `${Math.round(share)}% expected for ${name}`;
        }
        return `${info.score > 0 ? "+" : ""}${(info.score / 100).toFixed(2)} steps for ${name}`;
    }
    return `mate in ${info.score} ${info.score_type === "win" ? "for" : "against"} ${name}`;
}

function updateAnalysis(names) {
    const { info, thinking, info_seat: infoSeat } = game;
    const seat = infoSeat ?? game.state.to_move;
    $("analysis-panel").hidden = !thinking && !info;
    showText("analysis-seat", names[seat] || "");
    showText("depth", info ? String(info.depth) : "-");
    showText(
        "score",
        info
            ? evaluation(
                  info,
                  names[seat],
                  game.seats[seat].player,
                  names.length,
              )
            : "-",
    );
    showText("pv", info?.pv.join(" ") || "-");
}

function updateChart(names) {
    const {
        id,
        record,
        analysis = [],
        analysis_pending: pending,
        analysis_error: error,
    } = game;
    const key = JSON.stringify([id, record, analysis, pending, error]);
    if (key === chartKey) return;
    chartKey = key;
    const points = analysis.filter((entry) => entry.win_probability);
    const legend = $("probability-legend");
    // SVG elements have no hidden property, so set the attribute directly.
    chart.toggleAttribute("hidden", points.length === 0);
    legend.hidden = points.length === 0;
    const details = error
        ? "Analysis unavailable."
        : pending
          ? "Analysing positions..."
          : points.length
            ? ""
            : "No win probabilities available.";
    showText("probability-detail", details);
    chart.replaceChildren();
    legend.replaceChildren();
    if (!points.length) return;
    const lastPly = record.length;
    const left = 38;
    const right = 295;
    const x = (ply) => left + ((right - left) * ply) / Math.max(lastPly, 1);
    const y = (probability) => 108 - 96 * probability;
    drawProbabilityAxes(left, right, lastPly, names.length === 2, y);
    const seats = names.length === 2 ? [0] : [0, 1, 2, 3];
    for (const seat of seats) {
        drawProbabilitySeries(points, seat, names[seat], x, y);
        legend.append(html("li", names[seat], names[seat].toLowerCase()));
    }
    drawProbabilityTargets(points, seats, names, record, x, details);
}

function drawProbabilityAxes(left, right, lastPly, showReference, y) {
    for (const probability of [0, 0.5, 1]) {
        const level = y(probability);
        const reference = probability === 0.5 && showReference;
        svg(chart, "line", {
            x1: left,
            x2: right,
            y1: level,
            y2: level,
            class: reference ? "probability-reference" : "probability-grid",
        });
        svg(
            chart,
            "text",
            { x: left - 5, y: level, "text-anchor": "end" },
            `${100 * probability}%`,
        );
    }
    svg(chart, "text", { x: left, y: 124, "text-anchor": "middle" }, "0");
    if (lastPly) {
        svg(chart, "text", { x: right, y: 124, "text-anchor": "end" }, lastPly);
    }
    svg(
        chart,
        "text",
        { x: (left + right) / 2, y: 124, "text-anchor": "middle" },
        "Ply",
    );
}

function drawProbabilitySeries(points, seat, name, x, y) {
    const color = name.toLowerCase();
    const path = points.map(({ ply, win_probability: probability }, index) => {
        const connect = points[index - 1]?.ply === ply - 1;
        return `${connect ? "L" : "M"} ${x(ply)} ${y(probability[seat])}`;
    });
    svg(chart, "path", {
        d: path.join(" "),
        class: `probability-line ${color}`,
        "aria-label": name,
    });
    for (const { ply, win_probability: probability } of points) {
        svg(chart, "circle", {
            cx: x(ply),
            cy: y(probability[seat]),
            r: 2.5,
            class: `probability-point ${color}`,
        });
    }
}

function drawProbabilityTargets(points, seats, names, record, x, fallback) {
    points.forEach(({ ply, win_probability: probability }, index) => {
        const middle = x(ply);
        const left = index
            ? (middle + x(points[index - 1].ply)) / 2
            : middle - 8;
        const right =
            index + 1 < points.length
                ? (middle + x(points[index + 1].ply)) / 2
                : middle + 8;
        const action = ply ? record[ply - 1] : "Start";
        const chances = seats.map(
            (seat) => `${names[seat]} ${(100 * probability[seat]).toFixed(1)}%`,
        );
        const detail = `Ply ${ply} / ${action} / ${chances.join(" / ")}`;
        const target = svg(chart, "rect", {
            x: left,
            y: 5,
            width: right - left,
            height: 110,
            class: "probability-target",
            tabindex: 0,
            role: "img",
            "aria-label": detail,
            "data-ply": ply,
        });
        svg(target, "title", {}, detail);
        for (const event of ["pointerenter", "focus"]) {
            target.addEventListener(event, () =>
                showText("probability-detail", detail),
            );
        }
        for (const event of ["pointerleave", "blur"]) {
            target.addEventListener(event, () =>
                showText("probability-detail", fallback),
            );
        }
    });
}

function updateTurn(state, names) {
    const name = names[state.winner ?? state.to_move];
    const finished = state.result !== "ongoing";
    const color = name?.toLowerCase() ?? "";
    const overlay = $("game-over");
    overlay.hidden = !finished;
    $("turn-panel").className = [
        "panel",
        "turn-panel",
        color,
        game.thinking ? "thinking" : "",
        finished ? "finished" : "",
    ]
        .filter(Boolean)
        .join(" ");
    if (finished) {
        showResult(state.result, name, color);
    } else if (game.error) {
        showText("turn", "Game paused");
        showText("turn-detail", `${name} to move`);
        hint = "Start a new game to continue.";
    } else if (game.thinking) {
        showText("turn", `${name} is thinking`);
        showText("turn-detail", "Engine turn");
        hint = "Waiting for the engine to move.";
    } else {
        showText("turn", `${name} to move`);
        showText("turn-detail", "Human turn");
        hint = game.legal.includes("pass")
            ? "Pass to end your turn."
            : "Choose a highlighted square or hover over a groove to place a wall.";
    }
    showText("board-hint", hint);
}

function showResult(outcome, name, color) {
    const result = outcome === "draw" ? "Draw" : `${name} wins`;
    showText("turn", result);
    showText("board-result", result);
    $("board-result").className = color;
    showText("turn-detail", "Game over");
    hint = "Start a new game or undo to keep playing.";
}

function updateControls() {
    $("undo").disabled = busy || !game?.can_undo;
    $("pass").hidden = !humanTurn() || !game.legal.includes("pass");
    $("pass").disabled = busy;
    $("start-game").disabled = busy;
    $("cancel-setup").disabled = busy;
}

function render() {
    const { state } = game;
    const names = seatOrders[state.players];
    showText(
        "board-spec",
        `${state.size} x ${state.size} / ${state.players} players`,
    );
    updateTurn(state, names);
    updateControls();
    updateAnalysis(names);
    updateChart(names);
    showError("error", game.error);

    const key = JSON.stringify([
        game.id,
        game.record,
        state.to_move,
        state.result,
        game.error,
        game.thinking,
    ]);
    if (boardKey !== key) {
        boardKey = key;
        drawBoard();
        drawSeats(state, names);
        drawRecord(names);
    }
    drawBestMove();
}

async function request(path, body) {
    const options =
        body === undefined
            ? {}
            : {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify(body),
              };
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result;
}

function gamePath(suffix = "") {
    return `/api/games/${game.id}${suffix}`;
}

function schedulePoll() {
    clearTimeout(pollTimer);
    if (!busy && (game?.thinking || game?.analysis_pending)) {
        pollTimer = setTimeout(poll, 150);
    }
}

async function poll() {
    const version = generation;
    try {
        const snapshot = await request(gamePath());
        if (version !== generation) return;
        game = snapshot;
        render();
    } catch (error) {
        if (version !== generation) return;
        showError("error", error.message);
    }
    schedulePoll();
}

async function submit(path, body, errorId = "error") {
    if (busy) return false;
    busy = true;
    generation++;
    clearTimeout(pollTimer);
    updateControls();
    previewWall();
    showError(errorId, "");
    try {
        game = await request(path, body);
        render();
        return true;
    } catch (error) {
        showError(errorId, error.message);
        return false;
    } finally {
        busy = false;
        updateControls();
        schedulePoll();
    }
}

function move(action) {
    if (humanTurn() && game.legal.includes(action)) {
        submit(gamePath("/actions"), { action });
    }
}

function undo() {
    if (game?.can_undo) submit(gamePath("/undo"), {});
}

function seatFields(name) {
    const fieldset = html("fieldset", undefined, name.toLowerCase());
    const fields = html("div", undefined, "seat-fields");
    const kind = html("select");
    kind.name = `${name}-kind`;
    kind.add(new Option("Human", "human"));
    kind.add(new Option("Engine", "engine"));
    kind.value = seatDefaults[name].kind;

    const player = html("select");
    player.name = `${name}-player`;
    for (const option of enginePlayers) {
        player.add(
            new Option(option[0].toUpperCase() + option.slice(1), option),
        );
    }
    player.value = seatDefaults[name].player;

    const time = html("input");
    Object.assign(time, {
        name: `${name}-movetime`,
        type: "number",
        min: 1,
        max: 60000,
        value: seatDefaults[name].movetime_ms,
        required: true,
    });
    const kindLabel = html("label", "Controlled by");
    const playerLabel = html("label", "Engine player");
    const timeLabel = html("label", "Time per move (ms)");
    kindLabel.append(kind);
    playerLabel.append(player);
    timeLabel.append(time);
    const refresh = () => {
        const human = kind.value === "human";
        playerLabel.hidden = timeLabel.hidden = human;
        player.disabled = time.disabled = human;
    };
    refresh();
    kind.addEventListener("change", refresh);
    fields.append(kindLabel, playerLabel, timeLabel);
    fieldset.append(html("legend", name), fields);
    return fieldset;
}

function updateSeatSettings() {
    const seats = $("seat-settings");
    const names = seatOrders[form.elements.players.value];
    const existing = new Map(
        [...seats.children].map((node) => [node.className, node]),
    );
    seats.replaceChildren(
        ...names.map(
            (name) => existing.get(name.toLowerCase()) || seatFields(name),
        ),
    );
}

function readSettings() {
    const fields = new FormData(form);
    const players = Number(fields.get("players"));
    return {
        size: Number(fields.get("size")),
        players,
        walls: Number(fields.get("walls")),
        seats: seatOrders[players].map((name) => {
            const kind = fields.get(`${name}-kind`);
            return kind === "human"
                ? { kind }
                : {
                      kind,
                      player: fields.get(`${name}-player`),
                      movetime_ms: Number(fields.get(`${name}-movetime`)),
                  };
        }),
    };
}

function newGame() {
    if (!enginePlayers || setup.open) return;
    showError("setup-error", "");
    setup.showModal();
}

board.addEventListener("click", (event) => {
    const action =
        pointerWall(event) ||
        event.target.closest("[data-action]")?.dataset.action;
    if (action) move(action);
});
board.addEventListener("pointermove", (event) => {
    const action = pointerWall(event);
    if (action) {
        const legal = humanTurn() && !busy && game.legal.includes(action);
        event.target.classList.toggle("legal", legal);
    }
    previewWall(action);
});
board.addEventListener("pointerleave", () => previewWall());
board.addEventListener("focusin", (event) =>
    previewWall(event.target.dataset.wall),
);
board.addEventListener("focusout", () => previewWall());
board.addEventListener("keydown", (event) => {
    if (["Enter", " "].includes(event.key) && event.target.dataset.action) {
        event.preventDefault();
        move(event.target.dataset.action);
    }
});

$("show-best-move").addEventListener("change", drawBestMove);
$("new-game").addEventListener("click", newGame);
$("board-new-game").addEventListener("click", newGame);
$("undo").addEventListener("click", undo);
$("pass").addEventListener("click", () => move("pass"));
$("cancel-setup").addEventListener("click", () => setup.close());
setup.addEventListener("cancel", (event) => {
    if (busy) event.preventDefault();
});
form.elements.players.addEventListener("change", () => {
    const walls = form.elements.walls;
    if (
        Number(walls.value) === (form.elements.players.value === "4" ? 10 : 5)
    ) {
        walls.value = form.elements.players.value === "4" ? 5 : 10;
    }
    updateSeatSettings();
});
form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy) return;
    const settings = readSettings();
    if (settings.seats.some((seat) => seat.player === "network")) {
        showText("setup-status", "Starting network engine...");
    }
    const started = await submit("/api/games", settings, "setup-error");
    showText("setup-status", "");
    if (started) setup.close();
});
document.addEventListener("keydown", (event) => {
    if (
        setup.open ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        event.repeat
    )
        return;
    if (event.target.closest("input, select, textarea, [contenteditable]"))
        return;
    if (event.key.toLowerCase() === "n") newGame();
    if (event.key.toLowerCase() === "u") undo();
});

async function initialize() {
    try {
        ({ engine_players: enginePlayers } = await request("/api/options"));
        updateSeatSettings();
        $("new-game").disabled = false;
        if (!(await submit("/api/games", readSettings()))) {
            showText("turn", "Game unavailable");
            showText("board-hint", "Open New game to try again.");
        }
    } catch (error) {
        showError("error", error.message);
        showText("turn", "Game unavailable");
        showText("board-hint", "Reload this page to try again.");
    }
}

initialize();
