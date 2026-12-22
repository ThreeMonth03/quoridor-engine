export const seatOrders = {
    2: ["South", "North"],
    4: ["South", "West", "North", "East"],
};

export function coordinate(notation) {
    return [notation.charCodeAt(0) - 97, Number(notation[1]) - 1];
}

export function squareName(x, y) {
    return String.fromCharCode(97 + x) + (y + 1);
}

export function startSquares(size, players) {
    const middle = Math.floor(size / 2);
    const last = size - 1;
    const squares = {
        South: [middle, 0],
        West: [0, last - middle],
        North: [last - middle, last],
        East: [last, middle],
    };
    return seatOrders[players].map((name) => squareName(...squares[name]));
}

function reachedGoal(square, size, name) {
    const [x, y] = coordinate(square);
    return {
        South: y === size - 1,
        West: x === size - 1,
        North: y === 0,
        East: x === 0,
    }[name];
}

export function rebuildPosition(config, record, ply) {
    const { size, players, walls, max_plies } = config;
    const actions = record.slice(0, ply);
    const pawns = startSquares(size, players);
    const placed = [];
    const wallsLeft = Array(players).fill(walls);
    actions.forEach((action, index) => {
        const seat = index % players;
        if (action === "pass") return;
        if (action.length === 2) {
            pawns[seat] = action;
        } else {
            placed.push(action);
            wallsLeft[seat]--;
        }
    });
    const lastSeat = (ply - 1) % players;
    const won =
        ply > 0 &&
        reachedGoal(pawns[lastSeat], size, seatOrders[players][lastSeat]);
    const result = won
        ? "win"
        : max_plies > 0 && ply >= max_plies
          ? "draw"
          : "ongoing";
    return {
        size,
        players,
        walls,
        max_plies,
        ply,
        pawns,
        result,
        walls_left: wallsLeft,
        placed: placed.length ? placed : null,
        record: ply ? actions : null,
        winner: won ? lastSeat : null,
        to_move: result === "ongoing" ? ply % players : null,
    };
}

export function mistake(action, seat, before, after) {
    const { action: better, win_probability: previousValues } = before ?? {};
    const currentValues = after?.win_probability;
    if (!better || better === action || !previousValues || !currentValues)
        return null;
    const previous = previousValues[seat];
    const current = currentValues[seat];
    // Allow for roundoff from subtracting two probabilities and scaling to points.
    const drop = (previous - current) * 100 + 100 * Number.EPSILON;
    const threshold = [30, 20, 10].find((points) => drop >= points);
    if (!threshold) return null;
    return {
        symbol: { 10: "?!", 20: "?", 30: "??" }[threshold],
        better,
        previous,
    };
}

export function percent(probability) {
    return `${Math.round(100 * probability)}%`;
}

// While the live position is being analysed, show the last known values.
export function shownProbabilities(analysis, ply, pending) {
    const known = analysis[ply]?.win_probability;
    if (known || !pending) return known;
    return analysis.findLast((entry) => entry?.win_probability)
        ?.win_probability;
}

function lastChange(analysis, ply, names) {
    const [previous, current] = [ply - 1, ply].map(
        (index) => analysis[index]?.win_probability,
    );
    if (!current) return " (analysing)";
    if (!previous) return "";
    const seat = names.length === 2 ? 0 : (ply - 1) % names.length;
    const delta = Math.round(100 * (current[seat] - previous[seat]));
    const signed = delta > 0 ? `+${delta}` : String(delta);
    const mover = names.length === 2 ? "" : `${names[seat]} `;
    return ` (${mover}${signed} on the last move)`;
}

export function probabilityHeadline(analysis, ply, names, pending = false) {
    const values = shownProbabilities(analysis, ply, pending);
    if (!values) return "Unavailable";
    const shown = names.length === 2 ? names.slice(0, 1) : names;
    const shares = shown.map(
        (name, seat) => `${name} ${percent(values[seat])}`,
    );
    return shares.join(" / ") + lastChange(analysis, ply, names);
}
