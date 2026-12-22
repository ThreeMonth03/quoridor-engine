import { seatOrders } from "./replay.mjs";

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

export function createSetup(view, window, submit, isBusy) {
    const { $, html, showError, showText } = view;
    const setup = $("setup");
    const form = $("setup-form");
    let enginePlayers;

    function seatFields(name) {
        const fieldset = html("fieldset", undefined, name.toLowerCase());
        const fields = html("div", undefined, "seat-fields");
        const kind = html("select");
        kind.name = `${name}-kind`;
        kind.add(new window.Option("Human", "human"));
        kind.add(new window.Option("Engine", "engine"));
        kind.value = seatDefaults[name].kind;

        const player = html("select");
        player.name = `${name}-player`;
        for (const option of enginePlayers) {
            player.add(
                new window.Option(
                    option[0].toUpperCase() + option.slice(1),
                    option,
                ),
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
        const fields = new window.FormData(form);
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

    $("cancel-setup").addEventListener("click", () => setup.close());
    setup.addEventListener("cancel", (event) => {
        if (isBusy()) event.preventDefault();
    });
    form.elements.players.addEventListener("change", () => {
        const walls = form.elements.walls;
        if (
            Number(walls.value) ===
            (form.elements.players.value === "4" ? 10 : 5)
        ) {
            walls.value = form.elements.players.value === "4" ? 5 : 10;
        }
        updateSeatSettings();
    });
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (isBusy()) return;
        const settings = readSettings();
        if (settings.seats.some((seat) => seat.player === "network")) {
            showText("setup-status", "Starting network engine...");
        }
        const started = await submit("/api/games", settings, "setup-error");
        showText("setup-status", "");
        if (started) setup.close();
    });
    function setPlayers(players) {
        enginePlayers = players;
        updateSeatSettings();
        $("new-game").disabled = false;
    }

    return { newGame, readSettings, setPlayers };
}
