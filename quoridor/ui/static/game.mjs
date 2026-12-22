import { createAnalysis, createRecommendations } from "./analysis.mjs";
import { createBoard } from "./board.mjs";
import { createView } from "./dom.mjs";
import { rebuildPosition, seatOrders } from "./replay.mjs";
import { createSetup } from "./setup.mjs";

function turnStatus(game, state, names, past) {
    const name = names[state.winner ?? state.to_move];
    const color = name?.toLowerCase() ?? "";
    if (past) {
        return {
            title: `Viewing move ${state.ply} of ${game.record.length}`,
            detail: `${name} to move`,
            hint: `Played next: ${game.record[state.ply]}.`,
            color,
        };
    }
    if (state.result !== "ongoing") {
        return {
            title: state.result === "draw" ? "Draw" : `${name} wins`,
            detail: "Game over",
            hint: "Start a new game or undo to keep playing.",
            color,
            finished: true,
        };
    }
    if (game.error) {
        return {
            title: "Game paused",
            detail: `${name} to move`,
            hint: "Start a new game to continue.",
            color,
        };
    }
    if (game.thinking) {
        return {
            title: `${name} is thinking`,
            detail: "Engine turn",
            hint: "Waiting for the engine to move.",
            color,
        };
    }
    return {
        title: `${name} to move`,
        detail: "Human turn",
        hint: game.legal.includes("pass")
            ? "Pass to end your turn."
            : "Choose a square or preview a wall in a groove.",
        color,
    };
}

function navigationPly(key, ply, last, onChart) {
    if (key === "ArrowLeft" || (onChart && key === "ArrowDown")) return ply - 1;
    if (key === "ArrowRight" || (onChart && key === "ArrowUp")) return ply + 1;
    if (key === "Home") return 0;
    if (key === "End" || key === "Escape") return last;
    return undefined;
}

export function start(window) {
    const { document } = window;
    const view = createView(document);
    const { $, showText, showError } = view;
    const board = createBoard(view, window, move);
    const analysis = createAnalysis(view, window, selectPly);
    const recommendations = createRecommendations(view, drawHints);
    const setup = createSetup(view, window, submit, () => busy);
    let game;
    let selectedPly = null;
    let busy = false;
    let generation = 0;
    let pollTimer;
    let boardKey;
    let position;
    let hintEntry;

    function humanTurn() {
        return (
            selectedPly === null &&
            game &&
            game.state.to_move !== null &&
            !game.thinking &&
            !game.error
        );
    }

    function updateControls() {
        $("undo").disabled = busy || !game?.can_undo;
        $("pass").hidden = !humanTurn() || !game.legal.includes("pass");
        $("pass").disabled = busy;
        $("start-game").disabled = busy;
        $("cancel-setup").disabled = busy;
    }

    function updateTurn(state, names) {
        const status = turnStatus(game, state, names, selectedPly !== null);
        const { title, detail, hint, color, finished } = status;
        const back = $("back-to-live");
        showText("turn", title);
        showText("turn-detail", detail);
        if (selectedPly === null && document.activeElement === back) {
            const chart = $("probability-chart");
            (chart.hasAttribute("hidden") ? $("board") : chart).focus({
                preventScroll: true,
            });
        }
        back.hidden = selectedPly === null;
        $("game-over").hidden = !finished;
        $("turn-panel").className = [
            "panel",
            "turn-panel",
            color,
            finished && "finished",
        ]
            .filter(Boolean)
            .join(" ");
        if (finished) {
            showText("board-result", title);
            $("board-result").className = color;
        }
        board.updateHint(hint, busy);
    }

    function bestMoveHint(ply) {
        if (!$("show-best-move").checked) return null;
        const entry = game.analysis[ply];
        if (selectedPly !== null) return entry;
        return humanTurn() && game.legal.includes(entry?.action) ? entry : null;
    }

    function updateHints() {
        if (!position) return;
        const ply = selectedPly ?? game.record.length;
        hintEntry = bestMoveHint(ply);
        recommendations.update(
            game.seats[position.to_move]?.kind === "human" ? hintEntry : null,
            game.record[ply],
            position.to_move,
            boardKey,
        );
        drawHints();
    }

    function drawHints() {
        const ply = selectedPly ?? game.record.length;
        const candidate = recommendations.selected() ?? hintEntry;
        const label =
            candidate?.action === game.analysis[ply]?.action
                ? "Best move"
                : "Recommended move";
        board.drawBestMove(
            candidate,
            game.record[ply],
            seatOrders[position.players],
            label,
        );
    }

    function renderBoard(names) {
        const { id, record, state, thinking, error } = game;
        const past = selectedPly !== null;
        const key = JSON.stringify(
            past
                ? [id, selectedPly]
                : [id, record, thinking, error, state.result, game.legal],
        );
        if (key !== boardKey) {
            boardKey = key;
            position = past
                ? rebuildPosition(state, record, selectedPly)
                : state;
            board.drawBoard(
                position,
                names,
                past ? record.slice(0, selectedPly) : record,
                humanTurn() ? game.legal : null,
            );
            board.drawSeats(position, names, game.seats);
        }
        updateHints();
        updateTurn(position, names);
    }

    function render(snapshot) {
        if (
            game?.id !== snapshot.id ||
            game.record.length > snapshot.record.length
        )
            selectedPly = null;
        game = snapshot;
        const { state } = game;
        const names = seatOrders[state.players];
        showText(
            "board-spec",
            `${state.size} x ${state.size} / ${state.players} players`,
        );
        updateControls();
        analysis.update(game, names, selectedPly);
        renderBoard(names);
        showError("error", game.error);
    }

    function selectPly(requested) {
        if (!game) return;
        const last = game.record.length;
        const ply = Math.max(0, Math.min(requested, last));
        const selected = ply === last ? null : ply;
        if (selected === selectedPly) return;
        selectedPly = selected;
        render(game);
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
        const response = await window.fetch(path, options);
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        return result;
    }

    function gamePath(suffix = "") {
        return `/api/games/${game.id}${suffix}`;
    }

    function schedulePoll() {
        window.clearTimeout(pollTimer);
        if (!busy && (game?.thinking || game?.analysis_pending)) {
            pollTimer = window.setTimeout(poll, 150);
        }
    }

    async function poll() {
        const version = generation;
        try {
            const snapshot = await request(gamePath());
            if (version !== generation) return;
            render(snapshot);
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
        window.clearTimeout(pollTimer);
        updateControls();
        if (position) updateTurn(position, seatOrders[position.players]);
        showError(errorId, "");
        try {
            render(await request(path, body));
            return true;
        } catch (error) {
            showError(errorId, error.message);
            return false;
        } finally {
            busy = false;
            updateControls();
            if (position) updateTurn(position, seatOrders[position.players]);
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

    function backToLive() {
        if (game) selectPly(game.record.length);
    }

    function handleKey(event) {
        if (
            [
                event.defaultPrevented,
                event.altKey,
                event.ctrlKey,
                event.metaKey,
            ].some(Boolean)
        )
            return;
        if (
            event.target.closest(
                "dialog, input:not([type=checkbox]), select, textarea, [contenteditable]",
            )
        )
            return;
        if (game) {
            const last = game.record.length;
            const next = navigationPly(
                event.key,
                selectedPly ?? last,
                last,
                event.target === $("probability-chart"),
            );
            if (next !== undefined) {
                event.preventDefault();
                selectPly(next);
                return;
            }
        }
        if (event.repeat) return;
        if (event.key.toLowerCase() === "n") setup.newGame();
        if (event.key.toLowerCase() === "u") undo();
    }

    $("show-best-move").addEventListener("change", updateHints);
    $("new-game").addEventListener("click", setup.newGame);
    $("board-new-game").addEventListener("click", setup.newGame);
    $("back-to-live").addEventListener("click", backToLive);
    $("undo").addEventListener("click", undo);
    $("pass").addEventListener("click", () => move("pass"));
    document.addEventListener("keydown", handleKey);

    async function initialize() {
        try {
            const { engine_players: players } = await request("/api/options");
            setup.setPlayers(players);
            if (!(await submit("/api/games", setup.readSettings()))) {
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
    return render;
}
