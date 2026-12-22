"use strict";

const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { performance } = require("node:perf_hooks");
const { createInterface } = require("node:readline");
const vm = require("node:vm");
const { Worker, isMainThread, parentPort } = require("node:worker_threads");

const SIZE = 9;
const COLUMNS = "abcdefghi";
const SUFFIXES = ["", "h", "v"];
const DEFAULT_SIMULATIONS = 7500;
const MAX_SIMULATIONS = 200000;
const MAX_SEED = 2147483647;
const UCT_CONSTANT = 0.2;
const MAX_TIMER_MS = 2147483647;

function loadExternal() {
    const directory = process.env.QUORIDOR_GORISANSON_DIR;
    if (!directory) {
        throw new Error("set QUORIDOR_GORISANSON_DIR to the external checkout");
    }
    const context = vm.createContext({ console: { log() {} } });
    for (const name of ["game.js", "ai.js"]) {
        const filename = join(directory, "src", "js", name);
        vm.runInContext(readFileSync(filename, "utf8"), context, { filename });
    }
    return vm.runInContext("({Game, AI, Math, MonteCarloTreeSearch})", context);
}

function seededRandom(seed) {
    // Mulberry32 uses 32-bit arithmetic and accepts zero as a seed.
    let state = seed;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let mixed = Math.imul(state ^ (state >>> 15), state | 1);
        mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
        return ((mixed ^ (mixed >>> 14)) >>> 0) / 0x100000000;
    };
}

function notation(row, col, kind = 0) {
    // A wall's QTP anchor is one square south of its upstream array row.
    const rank = SIZE - row - Number(kind !== 0);
    return `${COLUMNS[col]}${rank}${SUFFIXES[kind]}`;
}

function toExternal(action) {
    if (!/^(?:[a-i][1-9]|[a-h][1-8][hv])$/.test(action)) {
        return null;
    }
    const kind = SUFFIXES.indexOf(action.slice(2));
    const row = SIZE - Number(action[1]) - Number(kind !== 0);
    const move = [null, null, null];
    move[kind] = [row, COLUMNS.indexOf(action[0])];
    return move;
}

function fromExternal(move) {
    const kind = move.findIndex((coordinates) => coordinates !== null);
    return notation(...move[kind], kind);
}

function canPlay(game, move) {
    if (move[0]) {
        const [row, col] = move[0];
        return game.validNextPositions[row][col];
    }
    const horizontal = move[1] !== null;
    const [row, col] = move[horizontal ? 1 : 2];
    const grid = game.validNextWalls[horizontal ? "horizontal" : "vertical"];
    return (
        game.pawnOfTurn.numberOfLeftWalls > 0 &&
        grid[row][col] &&
        game.isPossibleNextMove(move)
    );
}

function legalActions(game) {
    const actions = game
        .getArrOfValidNextPositionTuples()
        .map(([row, col]) => notation(row, col));
    if (game.pawnOfTurn.numberOfLeftWalls > 0) {
        for (let row = 0; row < SIZE - 1; row++) {
            for (let col = 0; col < SIZE - 1; col++) {
                const horizontal = [null, [row, col], null];
                const vertical = [null, null, [row, col]];
                if (canPlay(game, horizontal))
                    actions.push(fromExternal(horizontal));
                if (canPlay(game, vertical))
                    actions.push(fromExternal(vertical));
            }
        }
    }
    return actions.sort();
}

function newGame(Game, walls) {
    const game = new Game(true);
    for (const pawn of game.board.pawns) {
        pawn.numberOfLeftWalls = walls;
    }
    return game;
}

function terminal(game, maxPlies) {
    return game.winner !== null || (maxPlies > 0n && game.turn >= maxPlies);
}

function play(game, maxPlies, action) {
    const move = toExternal(action);
    if (move === null || terminal(game, maxPlies) || !canPlay(game, move)) {
        return false;
    }
    game.doMove(move);
    return true;
}

function greedyMove(AI, game) {
    const positions = AI.chooseShortestPathNextPawnPositionsThoroughly(game);
    return positions.map(({ row, col }) => notation(row, col)).sort()[0];
}

function show(game, send) {
    const occupied = new Map(
        game.board.pawns.map(({ index, position }) => [
            notation(position.row, position.col),
            String(index),
        ]),
    );
    for (let row = 0; row < SIZE; row++) {
        let squares = `# ${SIZE - row} `;
        let walls = "#   ";
        for (let col = 0; col < SIZE; col++) {
            squares += occupied.get(notation(row, col)) ?? ".";
            walls += game.openWays.upDown[row]?.[col] === false ? "-" : " ";
            if (col < SIZE - 1) {
                squares += game.openWays.leftRight[row][col] ? " " : "|";
                walls += "+";
            }
        }
        send(squares);
        if (row < SIZE - 1) send(walls.trimEnd());
    }
    send(`#   ${[...COLUMNS].join(" ")}`);
}

function keyValues(args, allowed) {
    const values = new Map();
    for (const argument of args) {
        const [key, value, extra] = argument.split("=");
        if (
            !allowed.includes(key) ||
            !value ||
            extra !== undefined ||
            values.has(key)
        ) {
            throw new Error(`bad argument ${argument}`);
        }
        values.set(key, value);
    }
    return values;
}

function unsigned(key, value) {
    if (!/^\d+$/.test(value)) throw new Error(`bad ${key}`);
    return BigInt(value);
}

function integer(key, value, min, max = Number.MAX_SAFE_INTEGER) {
    const number = unsigned(key, value);
    if (number < min || number > max) throw new Error(`bad ${key}`);
    return Number(number);
}

function configuration(args) {
    const values = keyValues(args, ["size", "players", "walls", "max_plies"]);
    const size = integer("size", values.get("size") ?? "9", 3, 9);
    const players = integer("players", values.get("players") ?? "2", 2, 4);
    if (players === 3) throw new Error("bad players");
    const walls = integer("walls", values.get("walls") ?? "10", 0, 20);
    const maxPlies = unsigned("max_plies", values.get("max_plies") ?? "0");
    if (size !== SIZE || players !== 2)
        throw new Error("unsupported configuration");
    return { walls, maxPlies };
}

function searchLimits(args, simulations, started) {
    const values = keyValues(args, ["depth", "nodes", "movetime"]);
    const limit = (key) =>
        values.has(key) ? integer(key, values.get(key), 0) : Infinity;
    return {
        nodes: Math.min(simulations, limit("nodes")),
        depth: limit("depth"),
        deadline: started + limit("movetime"),
    };
}

function runWorker({ Game, AI, Math: externalMath, MonteCarloTreeSearch }) {
    const prototype = MonteCarloTreeSearch.prototype;
    const { search, rollout } = prototype;
    parentPort.on("message", ({ position, seed, limits, cancellation }) => {
        const game = Game.clone(position);
        externalMath.random = seededRandom(seed);
        let depth = 0;
        let nodes = 0;
        let tree;
        const incomplete = Symbol("search stopped before expanding the root");

        prototype.rollout = function (node) {
            let ply = 0;
            for (
                let parent = node.parent;
                parent !== null;
                parent = parent.parent
            ) {
                ply++;
            }
            depth = Math.max(depth, ply);
            rollout.call(this, node);
        };
        // Let the upstream AI choose and post-process the result of its own tree.
        // Its search returns to the root after each rollout, so splitting the
        // call preserves the search and gives us a place to check the limits.
        prototype.search = function (count) {
            tree = this;
            while (
                nodes < count &&
                depth < limits.depth &&
                performance.now() < limits.deadline - 5 &&
                Atomics.load(cancellation, 0) === 0
            ) {
                search.call(this, 1);
                nodes = this.totalNumOfSimulations;
            }
            if (depth === 0) throw incomplete;
        };

        let action;
        try {
            const move = new AI(limits.nodes, UCT_CONSTANT).chooseNextMove(
                game,
            );
            if (canPlay(game, move)) {
                action = fromExternal(move);
            } else if (tree) {
                // The upstream opening book can suggest an unavailable wall.
                action = fromExternal(tree.selectBestMove().move);
            }
        } catch (error) {
            if (error !== incomplete)
                console.error(`gorisanson search: ${error}`);
        } finally {
            prototype.search = search;
            prototype.rollout = rollout;
        }
        parentPort.postMessage({ action, depth: Math.max(1, depth), nodes });
    });
}

function runEngine({ Game, AI }) {
    const input = createInterface({
        input: process.stdin,
        crlfDelay: Infinity,
    });
    const send = (line) => process.stdout.write(`${line}\n`);
    const pending = [];
    let config = configuration([]);
    let game = newGame(Game, config.walls);
    let history = [];
    let simulations = DEFAULT_SIMULATIONS;
    let player = "search";
    let seed = 0;
    let random = seededRandom(seed);
    let worker;
    let active;
    let ended = false;
    let quitting = false;

    function replay(record) {
        const next = newGame(Game, config.walls);
        for (const [ply, action] of record.entries()) {
            if (!play(next, config.maxPlies, action)) {
                throw new Error(`illegal action ${action} at ply ${ply}`);
            }
        }
        game = next;
        history = record;
    }

    function state() {
        const winner = game.winner?.index ?? "-";
        const over = terminal(game, config.maxPlies);
        const result = game.winner !== null ? "win" : over ? "draw" : "ongoing";
        const pawns = game.board.pawns.map(({ position }) =>
            notation(position.row, position.col),
        );
        const wallsLeft = game.board.pawns.map(
            ({ numberOfLeftWalls }) => numberOfLeftWalls,
        );
        const distances = game.board.pawns.map((pawn) =>
            Math.min(
                ...AI.getShortestDistanceToEveryPosition(pawn, game)[
                    pawn.goalRow
                ],
            ),
        );
        return [
            `size=9 players=2 walls=${config.walls} max_plies=${config.maxPlies}`,
            `ply=${history.length} to_move=${over ? "-" : game.pawnIndexOfTurn}`,
            `result=${result} winner=${winner} pawns=${pawns} walls_left=${wallsLeft}`,
            `distances=${distances} placed=${history.filter((action) => action.length === 3).join(",") || "-"}`,
            `record=${history.join(",") || "-"}`,
        ].join(" ");
    }

    function closeWorker() {
        if (worker) {
            const previous = worker;
            worker = undefined;
            void previous.terminate();
        }
    }

    function finishSearch(result = {}) {
        const { started, fallback, timer } = active;
        clearTimeout(timer);
        active = undefined;
        const move = result.action && toExternal(result.action);
        const action = move && canPlay(game, move) ? result.action : fallback;
        const nodes =
            result.nodes === undefined ? "" : ` nodes ${result.nodes}`;
        const time = Math.floor(performance.now() - started);
        send(
            `info depth ${result.depth ?? 1}${nodes} time ${time} pv ${action}`,
        );
        send(`bestmove ${action}`);
        drain();
    }

    function startWorker() {
        const next = new Worker(__filename);
        next.on("message", (result) => {
            if (worker === next && active) finishSearch(result);
        });
        next.on("error", (error) => {
            if (worker === next)
                console.error(`gorisanson worker: ${error.message}`);
        });
        next.on("exit", () => {
            if (worker !== next) return;
            worker = undefined;
            if (active) finishSearch();
        });
        worker = next;
    }

    function setDeadline(deadline) {
        active.deadline = deadline;
        clearTimeout(active.timer);
        const delay = deadline - performance.now();
        if (delay <= MAX_TIMER_MS) {
            active.timer = setTimeout(
                () => {
                    closeWorker();
                    finishSearch();
                },
                Math.max(0, Math.ceil(delay)),
            );
        }
    }

    function go(args) {
        const started = performance.now();
        const limits = searchLimits(args, simulations, started);
        if (terminal(game, config.maxPlies)) throw new Error("game over");
        if (player !== "search") {
            const actions =
                player === "random" ? legalActions(game) : undefined;
            const action = actions
                ? actions[Math.floor(random() * actions.length)]
                : greedyMove(AI, game);
            send(`bestmove ${action}`);
            return;
        }
        const fallback = greedyMove(AI, game);
        const cancellation = new Int32Array(new SharedArrayBuffer(4));
        if (!worker) startWorker();
        active = { started, fallback, cancellation };
        setDeadline(limits.deadline);
        worker.postMessage({
            position: game,
            seed: Math.floor(random() * 0x100000000),
            limits,
            cancellation,
        });
    }

    function setOption(args) {
        if (args.length !== 1) throw new Error("expected one option");
        const values = keyValues(args, ["simulations", "player", "seed"]);
        if (values.has("simulations")) {
            simulations = integer(
                "simulations",
                values.get("simulations"),
                100,
                MAX_SIMULATIONS,
            );
        } else if (values.has("seed")) {
            seed = integer("seed", values.get("seed"), 0, MAX_SEED);
            random = seededRandom(seed);
        } else {
            const value = values.get("player");
            if (!["search", "greedy", "random"].includes(value))
                throw new Error("bad player");
            player = value;
        }
    }

    const responseCommands = new Map([
        [
            "legal",
            () => {
                const actions = terminal(game, config.maxPlies)
                    ? []
                    : legalActions(game);
                send(["ok", ...actions].join(" "));
            },
        ],
        ["state", () => send(`ok ${state()}`)],
        ["go", go],
    ]);

    const commands = new Map([
        [
            "qtp",
            () => {
                send("id name gorisanson-quoridor-ai");
                send("id version 0.1.0");
                send(
                    "option name player type combo default search var search var greedy var random",
                );
                send(
                    `option name seed type spin default 0 min 0 max ${MAX_SEED}`,
                );
                send(
                    `option name simulations type spin default ${DEFAULT_SIMULATIONS} min 100 max ${MAX_SIMULATIONS}`,
                );
            },
        ],
        [
            "newgame",
            (args) => {
                config = configuration(args);
                replay([]);
                random = seededRandom(seed);
            },
        ],
        ["setoption", setOption],
        ["position", replay],
        [
            "play",
            (args) => {
                if (args.length !== 1) throw new Error("expected one action");
                if (!play(game, config.maxPlies, args[0]))
                    throw new Error(`illegal action ${args[0]}`);
                history.push(args[0]);
            },
        ],
        [
            "undo",
            () => {
                if (!history.length) throw new Error("nothing to undo");
                replay(history.slice(0, -1));
            },
        ],
        ["stop", () => {}],
        ["show", () => show(game, send)],
    ]);

    function run(line) {
        if (!/^[!-~]+(?: [!-~]+)*$/.test(line))
            throw new Error("bad command line");
        const [command, ...args] = line.split(" ");
        if (
            args.length &&
            ["qtp", "undo", "legal", "state", "stop", "show", "quit"].includes(
                command,
            )
        ) {
            throw new Error(`unexpected arguments to ${command}`);
        }
        const respond = responseCommands.get(command);
        if (respond) {
            respond(args);
            return;
        }
        const handle = commands.get(command);
        if (!handle) throw new Error(`unknown command ${command}`);
        handle(args);
        send("ok");
    }

    function drain() {
        while (!active && !quitting && pending.length) {
            try {
                run(pending.shift());
            } catch (error) {
                send(`error ${error.message}`);
            }
        }
        if (ended && !active) closeWorker();
    }

    input.on("line", (line) => {
        if (quitting || !line) return;
        if (line === "quit") {
            quitting = true;
            if (active) clearTimeout(active.timer);
            closeWorker();
            input.close();
            process.stdin.destroy();
            return;
        }
        if (line === "stop" && active) {
            Atomics.store(active.cancellation, 0, 1);
            setDeadline(Math.min(active.deadline, performance.now() + 25));
            return;
        }
        pending.push(line);
        drain();
    });
    input.on("close", () => {
        ended = true;
        drain();
    });
}

try {
    const external = loadExternal();
    if (isMainThread) runEngine(external);
    else runWorker(external);
} catch (error) {
    console.error(`gorisanson adapter: ${error.message}`);
    process.exitCode = 1;
}
