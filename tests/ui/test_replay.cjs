"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");

const replay = import("../../quoridor/ui/static/replay.mjs");

function entry(action, win_probability) {
    return { action, win_probability };
}

test("mistake boundaries use percentage points without rounding near misses", async () => {
    const { mistake } = await replay;
    const before = entry("c3", [0.7, 0.3]);
    for (const [after, symbol] of [
        [0.600001, null],
        [0.6, "?!"],
        [0.599999, "?!"],
        [0.500001, "?!"],
        [0.5, "?"],
        [0.499999, "?"],
        [0.400001, "?"],
        [0.4, "??"],
        [0.399999, "??"],
    ]) {
        const mark = mistake("b2", 0, before, entry(null, [after, 1 - after]));
        assert.equal(
            mark?.symbol ?? null,
            symbol,
            `After probability ${after}`,
        );
        if (mark)
            assert.deepEqual(mark, { symbol, better: "c3", previous: 0.7 });
    }
});

test("mistakes use the mover's seat and require both scores and another recommendation", async () => {
    const { mistake } = await replay;
    const before = entry("c3", [0.1, 0.1, 0.7, 0.1]);
    const after = entry("b3", [0.3, 0.1, 0.4, 0.2]);
    assert.equal(mistake("b2", 2, before, after).symbol, "??");
    assert.equal(mistake("b2", 0, before, after), null);
    assert.equal(mistake("c3", 2, before, after), null);
    assert.equal(mistake("b2", 2, undefined, after), null);
    assert.equal(mistake("b2", 2, before, undefined), null);
    assert.equal(mistake("b2", 2, entry("c3", null), after), null);
    assert.equal(mistake("b2", 2, before, entry("b3", null)), null);
    assert.equal(
        mistake("b2", 2, entry(null, before.win_probability), after),
        null,
    );
});

test("terminal probabilities can mark a mistake, including a draw", async () => {
    const { mistake } = await replay;
    const before = entry("c3", [0.2, 0.8]);
    assert.equal(mistake("b2", 1, before, entry(null, [0, 1])), null);
    assert.equal(mistake("b2", 0, before, entry(null, [0, 1])).symbol, "?");
    assert.equal(mistake("b2", 1, before, entry(null, [0, 0])).symbol, "??");
});

test("the headline shows the selected ply and reports missing scores", async () => {
    const { probabilityHeadline, seatOrders } = await replay;
    const analysis = [entry("e5", [0.55, 0.45]), entry("e6", [0.32, 0.68])];
    assert.equal(probabilityHeadline(analysis, 0, seatOrders[2]), "South 55%");
    assert.equal(
        probabilityHeadline(analysis, 1, seatOrders[2]),
        "South 32% (-23 on the last move)",
    );
    assert.equal(
        probabilityHeadline(analysis, 2, seatOrders[2]),
        "Unavailable",
    );
    assert.equal(
        probabilityHeadline([analysis[0], null, analysis[1]], 2, seatOrders[2]),
        "South 32%",
    );
    const four = [
        entry("c2", [0.38, 0.22, 0.2, 0.2]),
        entry("b3", [0.25, 0.25, 0.25, 0.25]),
    ];
    assert.equal(
        probabilityHeadline(four, 1, seatOrders[4]),
        "South 25% / West 25% / North 25% / East 25% (South -13 on the last move)",
    );
});

test("the headline keeps the last known value while analysis is pending", async () => {
    const { probabilityHeadline, seatOrders, shownProbabilities } =
        await replay;
    const analysis = [entry("e5", [0.55, 0.45]), entry("e6", [0.32, 0.68])];
    assert.equal(
        probabilityHeadline(analysis, 3, seatOrders[2], true),
        "South 32% (analysing)",
    );
    assert.equal(
        probabilityHeadline(analysis, 0, seatOrders[2], true),
        "South 55%",
    );
    assert.equal(
        probabilityHeadline([], 0, seatOrders[2], true),
        "Unavailable",
    );
    assert.deepEqual(
        shownProbabilities([analysis[0], null], 1, true),
        [0.55, 0.45],
    );
    assert.equal(shownProbabilities([analysis[0], null], 1, false), undefined);
});

test("the replay ends at the ply limit and gives a goal priority", async () => {
    const { rebuildPosition } = await replay;
    const config = { size: 3, players: 2, walls: 1, max_plies: 2 };
    const win = rebuildPosition(config, ["b2", "b1"], 2);
    assert.equal(win.winner, 1);
    assert.equal(win.result, "win");
    assert.equal(win.to_move, null);
    const draw = rebuildPosition(config, ["a1", "a3"], 2);
    assert.equal(draw.winner, null);
    assert.equal(draw.result, "draw");
    assert.equal(draw.to_move, null);
});
