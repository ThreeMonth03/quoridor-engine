import {
    mistake,
    percent,
    probabilityHeadline,
    shownProbabilities,
} from "./replay.mjs";

const left = 38;
const right = 295;
const chartX = (ply, last) => left + ((right - left) * ply) / Math.max(last, 1);
const chartY = (probability) => 108 - 96 * probability;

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
    const legend = $("probability-legend");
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
    let gameId;
    let rows = [];
    let selectedLine;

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
                x2: right,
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
        svg(chart, "text", { x: left, y: 128, "text-anchor": "middle" }, "0");
        if (last)
            svg(
                chart,
                "text",
                { x: right, y: 128, "text-anchor": "end" },
                last,
            );
        svg(
            chart,
            "text",
            { x: (left + right) / 2, y: 128, "text-anchor": "middle" },
            "Ply",
        );
    }

    function drawSeries(points, seat, name) {
        const color = name.toLowerCase();
        const x = (ply) => chartX(ply, record.length);
        const path = points.map(({ ply, win_probability: values }, index) => {
            const connect = points[index - 1]?.ply === ply - 1;
            return `${connect ? "L" : "M"} ${x(ply)} ${chartY(values[seat])}`;
        });
        svg(chart, "path", {
            d: path.join(" "),
            class: `probability-line ${color}`,
        });
        for (const { ply, win_probability: values } of points) {
            svg(chart, "circle", {
                cx: x(ply),
                cy: chartY(values[seat]),
                r: 2.5,
                class: `probability-point ${color}`,
            });
        }
    }

    function drawMarks(last) {
        marks.forEach((mark, ply) => {
            if (!mark) return;
            const marker = svg(
                chart,
                "text",
                {
                    x: chartX(ply, last),
                    y: 117,
                    class: "probability-mark",
                    "text-anchor": "middle",
                },
                mark.symbol,
            );
            svg(marker, "title", {}, recommendation(mark));
        });
    }

    function syncChart() {
        const x = chartX(active, record.length);
        selectedLine?.setAttribute("x1", x);
        selectedLine?.setAttribute("x2", x);
        selectedLine?.toggleAttribute("hidden", active === record.length);
        chart.setAttribute("aria-valuenow", active);
        updateDetail();
    }

    function drawChart(points) {
        const last = record.length;
        chart.toggleAttribute("hidden", !last && !points.length);
        chart.setAttribute("aria-valuemax", last);
        legend.hidden = !points.length;
        chart.replaceChildren();
        legend.replaceChildren();
        drawAxes(last);
        if (points.length) {
            const shown = names.length === 2 ? names.slice(0, 1) : names;
            shown.forEach((name, seat) => {
                drawSeries(points, seat, name);
                legend.append(html("li", name, name.toLowerCase()));
            });
        }
        selectedLine = svg(chart, "line", {
            y1: 7,
            y2: 120,
            class: "probability-selection",
        });
        drawMarks(last);
        svg(chart, "rect", {
            x: left - 4,
            y: 0,
            width: right - left + 8,
            height: 123,
            class: "probability-target",
        });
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
        const top = row.offsetTop;
        const bottom = top + row.offsetHeight;
        if (top < list.scrollTop) list.scrollTop = top;
        else if (bottom > list.scrollTop + list.clientHeight)
            list.scrollTop = bottom - list.clientHeight;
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
            const points = series.filter((entry) => entry?.win_probability);
            drawChart(points);
        }
        if (hover > record.length) hover = undefined;
        fallback = chartStatus(
            game.analysis_error,
            game.analysis_pending,
            series.some((entry) => entry?.win_probability),
        );
        showText(
            "probability-headline",
            probabilityHeadline(series, active, names, pending),
        );
        updateBar(shownProbabilities(series, active, pending));
        updateRecord(previousPly);
        syncChart();
        updateAnalysis(game, names);
    }

    function pointerPly(event) {
        const point = new window.DOMPoint(event.clientX, event.clientY);
        const { x } = point.matrixTransform(chart.getScreenCTM().inverse());
        const ply = Math.round(((x - left) * record.length) / (right - left));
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
