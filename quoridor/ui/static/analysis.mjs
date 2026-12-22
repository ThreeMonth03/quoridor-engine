import {
    mistake,
    percent,
    probabilityChange,
    shownProbabilities,
} from "./replay.mjs";

const left = 47;
const top = 15;
const bottom = 123;
const height = 156;
const chartY = (probability) => bottom - (bottom - top) * probability;

function recommendation(mark) {
    return `${mark.symbol} Best was ${mark.better} (${percent(mark.previous)})`;
}

function chartStatus(error, pending, hasPoints) {
    if (error) return "Analysis unavailable.";
    if (pending) return "Analysing positions...";
    return hasPoints ? "" : "No win probabilities available.";
}

export function createAnalysis(view, window, selectPly) {
    const { $, html, svg, showText } = view;
    const chart = $("probability-chart");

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

    function updateAnalysis(game, names) {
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

    const bar = $("probability-bar");
    const headline = $("probability-headline");
    const list = $("record");
    let series = [];
    let marks = [];
    let names = [];
    let record = [];
    let active = 0;
    let hover;
    let drag;
    let fallback;
    let chartKey;
    let barKey;
    let headlineKey;
    let gameId;
    let rows = [];
    let selectedLine;
    let markLayer;
    let markedPly;
    let points = [];
    let width = 340;

    const right = () => width - (names.length === 4 ? 60 : 17);
    const chartX = (ply) =>
        left + ((right() - left) * ply) / Math.max(record.length, 1);

    function plyDetail(ply) {
        const action = ply ? record[ply - 1] : "Start";
        const values = series[ply]?.win_probability;
        const chances = values?.map(
            (value, seat) => `${names[seat]} ${(100 * value).toFixed(1)}%`,
        );
        const mark = marks[ply];
        return [
            `Ply ${ply}`,
            action,
            chances?.join(" / "),
            mark && recommendation(mark),
        ]
            .filter(Boolean)
            .join(" / ");
    }

    function updateDetail() {
        const detail = plyDetail(active);
        chart.setAttribute("aria-valuetext", detail);
        const shown =
            hover ??
            (active !== record.length || chart === window.document.activeElement
                ? active
                : undefined);
        drawMarks(shown);
        showText(
            "probability-detail",
            shown === undefined ? fallback : plyDetail(shown),
        );
    }

    function drawAxes(last) {
        for (const probability of [0, 0.5, 1]) {
            const y = chartY(probability);
            const reference = probability === 0.5 && names.length === 2;
            svg(chart, "line", {
                x1: left,
                x2: right(),
                y1: y,
                y2: y,
                class: reference ? "probability-reference" : "probability-grid",
            });
            svg(
                chart,
                "text",
                { x: left - 5, y, "text-anchor": "end" },
                percent(probability),
            );
        }
        svg(chart, "text", { x: left, y: 142, "text-anchor": "middle" }, "0");
        if (last)
            svg(
                chart,
                "text",
                { x: right(), y: 142, "text-anchor": "middle" },
                last,
            );
        svg(
            chart,
            "text",
            { x: (left + right()) / 2, y: 142, "text-anchor": "middle" },
            "Ply",
        );
    }

    function drawSeries(name, seat) {
        const color = name.toLowerCase();
        const path = points.map(({ ply, win_probability: values }, index) => {
            const connect = points[index - 1]?.ply === ply - 1;
            return `${connect ? "L" : "M"} ${chartX(ply)} ${chartY(values[seat])}`;
        });
        svg(chart, "path", {
            d: path.join(" "),
            class: `probability-line ${color}`,
        });
        for (const { ply, win_probability: values } of points) {
            svg(chart, "circle", {
                cx: chartX(ply),
                cy: chartY(values[seat]),
                r: 2.5,
                class: `probability-point ${color}`,
            });
        }
    }

    function drawLabels() {
        const { ply, win_probability: values } = points.at(-1);
        const x = chartX(ply);
        const gap = 16;
        const labels = names
            .map((name, seat) => ({ name, y: chartY(values[seat]) }))
            .sort((first, second) => first.y - second.y);
        let next = bottom;
        for (let index = labels.length - 1; index >= 0; index--) {
            const { name, y } = labels[index];
            const labelY = Math.min(next, Math.max(y, top + index * gap));
            next = labelY - gap;
            const color = name.toLowerCase();
            svg(chart, "line", {
                x1: x,
                x2: x + 12,
                y1: y,
                y2: labelY,
                class: `probability-leader ${color}`,
            });
            svg(
                chart,
                "text",
                {
                    x: x + 15,
                    y: labelY,
                    class: `probability-label ${color}`,
                },
                name,
            );
        }
    }

    function drawMarks(highlight) {
        if (!markLayer || highlight === markedPly) return;
        markedPly = highlight;
        markLayer.replaceChildren();
        const occupied = [];
        function drawMark(mark, ply) {
            if (!mark) return;
            const seat = names.length === 2 ? 0 : (ply - 1) % names.length;
            const x = chartX(ply);
            const y = chartY(series[ply].win_probability[seat]);
            if (
                occupied.some(
                    ([otherX, otherY]) =>
                        Math.abs(x - otherX) < 18 && Math.abs(y - otherY) < 15,
                )
            )
                return;
            occupied.push([x, y]);
            const marker = svg(
                markLayer,
                "text",
                {
                    x,
                    y,
                    class: "probability-mark",
                    "text-anchor": "middle",
                },
                mark.symbol,
            );
            svg(marker, "title", {}, recommendation(mark));
        }
        drawMark(marks[highlight], highlight);
        marks.forEach(drawMark);
    }

    function syncChart() {
        const x = chartX(active);
        selectedLine?.setAttribute("x1", x);
        selectedLine?.setAttribute("x2", x);
        selectedLine?.toggleAttribute("hidden", active === record.length);
        chart.setAttribute("aria-valuenow", active);
        updateDetail();
    }

    function drawChart() {
        const last = record.length;
        chart.toggleAttribute("hidden", !last && !points.length);
        width = chart.clientWidth || width;
        chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
        chart.setAttribute("aria-valuemax", last);
        chart.replaceChildren();
        drawAxes(last);
        if (points.length) {
            const shown = names.length === 2 ? names.slice(0, 1) : names;
            shown.forEach(drawSeries);
            if (names.length === 4) drawLabels();
        }
        selectedLine = svg(chart, "line", {
            y1: top,
            y2: bottom,
            class: "probability-selection",
        });
        markLayer = svg(chart, "g", { class: "probability-marks" });
        markedPly = null;
        svg(chart, "rect", {
            x: left - 4,
            y: 0,
            width: right() - left + 8,
            height,
            class: "probability-target",
        });
    }

    new window.ResizeObserver(() => {
        if (!chart.hasAttribute("hidden") && chart.clientWidth !== width) {
            drawChart();
            syncChart();
        }
    }).observe(chart);

    function updateSummary(values, pending) {
        const shown = names.length === 2 ? names.slice(0, 1) : names;
        const key = JSON.stringify([shown, values]);
        if (key !== headlineKey) {
            headlineKey = key;
            headline.replaceChildren();
            if (!values) headline.append(html("li", "Unavailable"));
            else
                shown.forEach((name, seat) => {
                    const label = html("li", `${name} `, name.toLowerCase());
                    label.append(html("strong", percent(values[seat])));
                    headline.append(label);
                });
        }
        showText(
            "probability-change",
            probabilityChange(series, active, names, pending),
        );
    }

    function updateBar(values) {
        const key = JSON.stringify([names, values]);
        if (key === barKey) return;
        barKey = key;
        bar.replaceChildren();
        const label = values
            ? names
                  .map((name, seat) => `${name} ${percent(values[seat])}`)
                  .join(", ")
            : "Unavailable";
        bar.setAttribute("aria-label", `Win probability: ${label}`);
        bar.title = label;
        values?.forEach((value, seat) => {
            const segment = html("span", undefined, names[seat].toLowerCase());
            segment.style.flexBasis = `${100 * value}%`;
            bar.append(segment);
        });
    }

    function addRow(action, name, ply) {
        const row = html("li", undefined, name.toLowerCase());
        const button = html("button");
        button.type = "button";
        button.append(
            html("span", `${ply}.`, "move-number"),
            html("span", name),
            html("code", action),
        );
        const detail = html("span", undefined, "move-mark");
        button.append(detail);
        button.addEventListener("click", () => selectPly(ply));
        row.append(button);
        list.append(row);
        return { row, button, detail };
    }

    function scrollToMove(row) {
        if (!row) return;
        const start = row.offsetTop;
        const end = start + row.offsetHeight;
        if (start < list.scrollTop) list.scrollTop = start;
        else if (end > list.scrollTop + list.clientHeight)
            list.scrollTop = end - list.clientHeight;
    }

    function updateRecord(previousPly) {
        while (rows.length > record.length) rows.pop().row.remove();
        record.forEach((action, index) => {
            const ply = index + 1;
            rows[index] ??= addRow(action, names[index % names.length], ply);
            const { button, detail } = rows[index];
            button.setAttribute(
                "aria-current",
                ply === active ? "true" : "false",
            );
            const text = marks[ply] ? recommendation(marks[ply]) : "";
            if (detail.textContent !== text) detail.textContent = text;
        });
        list.hidden = !record.length;
        $("empty-record").hidden = !!record.length;
        showText("move-count", record.length ? String(record.length) : "");
        if (previousPly !== active) scrollToMove(rows[active - 1]?.row);
    }

    function update(game, gameNames, selected) {
        if (gameId !== game.id) {
            rows = [];
            list.replaceChildren();
            gameId = game.id;
            hover = undefined;
        }
        const previousPly = active;
        names = gameNames;
        record = game.record;
        active = selected ?? record.length;
        const pending = game.analysis_pending && active === record.length;
        const key = JSON.stringify([gameId, record, game.analysis]);
        if (chartKey !== key) {
            chartKey = key;
            series = [];
            for (const entry of game.analysis || []) series[entry.ply] = entry;
            marks = record.map((action, index) =>
                mistake(
                    action,
                    index % names.length,
                    series[index],
                    series[index + 1],
                ),
            );
            marks.unshift(null);
            points = series.filter((entry) => entry?.win_probability);
            drawChart();
        }
        if (hover > record.length) hover = undefined;
        fallback = chartStatus(
            game.analysis_error,
            game.analysis_pending,
            points.length > 0,
        );
        const values = shownProbabilities(series, active, pending);
        updateSummary(values, pending);
        updateBar(values);
        updateRecord(previousPly);
        syncChart();
        updateAnalysis(game, names);
    }

    function pointerPly(event) {
        const point = new window.DOMPoint(event.clientX, event.clientY);
        const { x } = point.matrixTransform(chart.getScreenCTM().inverse());
        const ply = Math.round(((x - left) * record.length) / (right() - left));
        return Math.max(0, Math.min(record.length, ply));
    }

    chart.addEventListener("pointerdown", (event) => {
        if (
            event.button !== 0 ||
            !event.target.classList.contains("probability-target")
        )
            return;
        chart.focus({ preventScroll: true });
        chart.setPointerCapture(event.pointerId);
        drag = event.pointerId;
        hover = pointerPly(event);
        selectPly(hover);
        updateDetail();
    });
    chart.addEventListener("pointermove", (event) => {
        const dragging = drag === event.pointerId;
        hover =
            dragging || event.target.classList.contains("probability-target")
                ? pointerPly(event)
                : undefined;
        if (dragging) selectPly(hover);
        updateDetail();
    });
    chart.addEventListener("lostpointercapture", () => {
        drag = undefined;
        hover = undefined;
        updateDetail();
    });
    chart.addEventListener("pointerleave", () => {
        hover = undefined;
        updateDetail();
    });
    chart.addEventListener("focus", updateDetail);
    chart.addEventListener("blur", updateDetail);

    return { update };
}

function playedComparison(moves, played, seat) {
    const best = moves[0]?.win_probability?.[seat];
    const chosen = moves.find((move) => move.action === played)
        ?.win_probability?.[seat];
    if (!Number.isFinite(best) || !Number.isFinite(chosen)) return "";
    const points = Math.round(100 * (chosen - best));
    if (points === 0) return `Played ${played} has the same chance to win.`;
    const direction = points < 0 ? "lower" : "higher";
    return `Played ${played} has a ${Math.abs(points)} pp ${direction} chance to win.`;
}

export function createRecommendations(view, draw) {
    const { $, html, showText } = view;
    const panel = $("recommendations");
    const list = $("recommended-moves");
    const comparison = $("recommendation-change");
    let key;
    let moves = [];
    let buttons = [];
    let pointer;
    let focus;
    let pinned;

    function selected() {
        return moves[pointer ?? focus ?? pinned ?? 0];
    }

    function createRow(move, index, seat) {
        const row = html("li");
        const button = html("button");
        const chance = move.win_probability?.[seat];
        button.type = "button";
        button.setAttribute("aria-pressed", "false");
        button.append(
            html("span", move.action),
            html(
                "span",
                Number.isFinite(chance) ? percent(chance) : "Unavailable",
            ),
        );
        button.addEventListener("pointerenter", (event) => {
            if (event.pointerType === "touch") return;
            pointer = index;
            draw();
        });
        button.addEventListener("pointerleave", () => {
            pointer = undefined;
            draw();
        });
        button.addEventListener("focus", () => {
            focus = index;
            draw();
        });
        button.addEventListener("blur", () => {
            focus = undefined;
            draw();
        });
        button.addEventListener("click", () => {
            pinned = pinned === index ? undefined : index;
            buttons.forEach((item, rank) => {
                item.setAttribute("aria-pressed", String(rank === pinned));
            });
            draw();
        });
        row.append(button);
        buttons.push(button);
        return row;
    }

    function update(entry, played, seat, positionKey) {
        const candidates = entry?.candidates?.length
            ? entry.candidates.slice(0, 3)
            : entry?.action
              ? [entry]
              : [];
        const nextKey = JSON.stringify([positionKey, played, candidates]);
        if (nextKey === key) return;
        key = nextKey;
        moves = candidates;
        buttons = [];
        pointer = focus = pinned = undefined;
        list.replaceChildren(
            ...moves.map((move, index) => createRow(move, index, seat)),
        );
        const detail = playedComparison(moves, played, seat);
        showText("recommendation-change", detail);
        comparison.hidden = !detail;
        panel.hidden = !moves.length;
    }

    return { selected, update };
}
