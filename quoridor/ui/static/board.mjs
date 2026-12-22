import { coordinate, squareName, startSquares } from "./replay.mjs";

const tile = 64;
const inset = 6;
const margin = 30;

export function createBoard(view, window, move) {
    const { $, html, svg, showText } = view;
    const board = $("board");
    let hintLayer;
    let hintKey;
    let wallPreview;
    let position;
    let legal;
    let interactive;
    let hint;
    let busy;
    let tap;
    let tappedWall;

    function sizeLabels(width) {
        if (!position || !width) return;
        const units = position.size * tile + 2 * margin;
        board.style.setProperty(
            "--board-label-size",
            `${Math.max(13, (12 * units) / width)}px`,
        );
    }

    new window.ResizeObserver(([entry]) =>
        sizeLabels(entry.contentRect.width),
    ).observe(board);

    function center(x, y, size) {
        return [(x + 0.5) * tile, (size - y - 0.5) * tile];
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
        const goalEdges = {
            South: [4, -3, edge - 4, -3],
            West: [edge + 3, 4, edge + 3, edge - 4],
            North: [4, edge + 3, edge - 4, edge + 3],
            East: [-3, 4, -3, edge - 4],
        };
        for (const name of names) {
            const [x1, y1, x2, y2] = goalEdges[name];
            svg(board, "line", {
                x1,
                y1,
                x2,
                y2,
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
                    class: (x + y) % 2 ? "square alt" : "square",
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
            svg(marker, "circle", { r: 16, class: "pawn" });
            svg(
                marker,
                "text",
                { class: "pawn-initial", "aria-hidden": true },
                names[seat][0],
            );
            if (seat === state.to_move)
                svg(marker, "circle", { r: 21, class: "pawn-ring" });
        });
    }

    function drawDestinations(actions, size, name) {
        for (const action of actions) {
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

    function drawWallTargets(actions, size) {
        for (let y = 0; y < size - 1; y++) {
            for (let x = 0; x < size - 1; x++) {
                const anchor = squareName(x, y);
                drawWallTarget(x, y, size, anchor);
                for (const direction of ["h", "v"]) {
                    const action = anchor + direction;
                    if (!actions.has(action)) continue;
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
        const point = new window.DOMPoint(event.clientX, event.clientY);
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
        previous ??= coordinate(startSquares(state.size, state.players)[seat]);
        const [cx, cy] = center(...previous, state.size);
        svg(board, "circle", {
            cx,
            cy,
            r: 20,
            class: `last-pawn-move ${name.toLowerCase()}`,
        });
    }

    function drawBoard(state, names, record, actions) {
        position = state;
        interactive = actions !== null;
        legal = new Set(actions);
        tappedWall = undefined;
        const lastAction = record.at(-1);
        const focusedAction = window.document.activeElement?.dataset.action;
        board.replaceChildren();
        drawGrid(state.size, names);
        sizeLabels(board.clientWidth);
        drawLastPawnMove(state, names, record);
        for (const wall of state.placed || []) {
            svg(board, "rect", {
                ...wallRect(wall, state.size),
                rx: 3,
                class:
                    wall === lastAction
                        ? "placed-wall last-wall"
                        : "placed-wall",
            });
        }
        drawPawns(state, names);
        if (interactive) {
            drawDestinations(legal, state.size, names[state.to_move]);
            drawWallTargets(legal, state.size);
        }
        hintLayer = svg(board, "g", { class: "move-hints" });
        hintKey = undefined;
        wallPreview = svg(board, "rect", {
            rx: 3,
            class: "preview",
            visibility: "hidden",
        });
        showText("board-hint", hint ?? "");
        if (focusedAction) board.focus({ preventScroll: true });
    }

    function drawBestMove(entry, next, names, label) {
        if (!hintLayer) return;
        const { action, pv = [] } = entry ?? {};
        $("pass").classList.toggle(
            "suggested",
            action === "pass" && legal.has("pass"),
        );
        const key = JSON.stringify([action, pv[1], next, label]);
        if (key === hintKey) return;
        hintKey = key;
        hintLayer.replaceChildren();
        const seat = position.to_move;
        const hints = [
            [action, names[seat], label, "best"],
            [
                pv[1],
                names[(seat + 1) % names.length],
                "Expected reply",
                "reply",
            ],
            [next, names[seat], "Played next", "played"],
        ];
        for (const [hintAction, name, text, kind] of hints) {
            if (hintAction && hintAction !== "pass")
                drawHint(hintAction, name, text, kind);
        }
        const passes = hints.filter(
            ([hintAction, , , kind]) =>
                hintAction === "pass" && !(interactive && kind === "best"),
        );
        showPasses(passes);
    }

    function showPasses(passes) {
        const labels = {
            best: (name) => `${name} should pass`,
            reply: (name) => `${name} would pass`,
            played: (name) => `${name} passed`,
        };
        showText(
            "pass-hints",
            passes.map(([, name, , kind]) => labels[kind](name)).join(" / "),
        );
        $("pass-hints").hidden = !passes.length;
    }

    function drawHint(action, name, label, kind) {
        const { size } = position;
        const [x, y] = center(...coordinate(action), size);
        const shape =
            action.length === 2
                ? { x: x - 24, y: y - 24, width: 48, height: 48 }
                : wallRect(action, size);
        svg(hintLayer, "rect", {
            ...shape,
            rx: 5,
            class: `move-hint ${name.toLowerCase()} ${kind === "best" ? "" : kind}`.trim(),
            role: "img",
            "aria-label": `${label} ${action}`,
        });
    }

    function previewWall(action) {
        if (!wallPreview) return;
        if (!action || !interactive || busy) {
            wallPreview.setAttribute("visibility", "hidden");
            showText("board-hint", hint);
            return;
        }
        const allowed = legal.has(action);
        for (const [key, value] of Object.entries(
            wallRect(action, position.size),
        )) {
            wallPreview.setAttribute(key, value);
        }
        wallPreview.setAttribute(
            "class",
            allowed ? "preview legal" : "preview",
        );
        wallPreview.setAttribute("visibility", "visible");
        showText(
            "board-hint",
            allowed
                ? `${tap ? "Tap again to place" : "Place wall"} ${action}.`
                : `Wall ${action} is unavailable.`,
        );
    }

    function updateHint(message, locked) {
        if (hint !== message || busy !== locked) {
            hint = message;
            busy = locked;
            tappedWall = undefined;
            previewWall();
        }
    }

    function drawSeats(state, names, controls) {
        const seats = $("seats");
        seats.replaceChildren();
        names.forEach((name, index) => {
            const current = index === state.to_move;
            const seat = controls[index];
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
            walls.append(
                html("strong", count),
                count === 1 ? " wall" : " walls",
            );
            const badge = html("span", name[0], "seat-color");
            badge.setAttribute("aria-hidden", "true");
            row.append(badge, details, walls);
            seats.append(row);
        });
    }

    board.addEventListener("pointerdown", (event) => {
        tap = ["touch", "pen"].includes(event.pointerType);
    });
    board.addEventListener("pointercancel", () => {
        tap = false;
        tappedWall = undefined;
        previewWall();
    });
    board.addEventListener("click", (event) => {
        const wall = pointerWall(event);
        if (tap && wall && wall !== tappedWall) {
            tappedWall = wall;
            previewWall(wall);
            return;
        }
        if (tap) {
            tappedWall = undefined;
            previewWall();
        }
        const action =
            wall || event.target.closest("[data-action]")?.dataset.action;
        if (action) move(action);
    });
    board.addEventListener("pointermove", (event) => {
        if (["touch", "pen"].includes(event.pointerType)) return;
        tap = false;
        tappedWall = undefined;
        const action = pointerWall(event);
        if (action) {
            event.target.classList.toggle("legal", !busy && legal.has(action));
        }
        previewWall(action);
    });
    board.addEventListener("pointerleave", () => {
        if (!tap) previewWall();
    });
    board.addEventListener("focusin", (event) => {
        const { wall } = event.target.dataset;
        if (wall) {
            tap = false;
            tappedWall = undefined;
            previewWall(wall);
        }
    });
    board.addEventListener("focusout", (event) => {
        if (event.target.dataset.wall) previewWall();
    });
    board.addEventListener("keydown", (event) => {
        tap = false;
        tappedWall = undefined;
        previewWall(event.target.dataset.wall);
        if (["Enter", " "].includes(event.key) && event.target.dataset.action) {
            event.preventDefault();
            move(event.target.dataset.action);
        }
    });

    return { drawBoard, drawSeats, drawBestMove, updateHint };
}
