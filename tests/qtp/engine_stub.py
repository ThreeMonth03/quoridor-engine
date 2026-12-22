"""Provide controlled QTP transport behavior for client and arena tests."""

import sys
from time import sleep


def emit(*lines):
    print(*lines, sep="\n", flush=True)


def handshake():
    emit(
        "id name test engine",
        "id version 1",
        "option name seed type spin default 0 min 0 max 2147483647",
        "option name log type string default quiet",
        "ok",
    )


def search(mode):
    if mode == "crash":
        sys.exit(4)
    if mode == "hang":
        sleep(60)
    elif mode == "illegal":
        emit("bestmove z9")
    elif mode == "ranked":
        emit(
            "info depth 1 multipv 1 score cp 30 pv e2",
            "info depth 1 multipv 2 score cp 10 pv d1",
            "info depth 2 multipv 1 score cp 25 pv e2 e8",
            "info depth 2 multipv 2 score cp -10 pv d1 e8",
            "bestmove e2",
        )
    elif mode == "bad_rank":
        emit("info depth 1 multipv 0 pv e2", "bestmove e2")
    else:
        emit(
            "info depth 1 score cp -5 nodes 6 nps 2000 time 3 pv e2 e8",
            "info depth 2 score win 7 pv e2",
            "info depth 3 score loss 8",
        )
        if mode == "late":
            emit("bestmove e2")


def run(mode):
    for line in sys.stdin:
        command = line.split()[0]
        match command:
            case "qtp":
                handshake()
                if mode == "no_read":
                    sleep(60)
            case "go":
                search(mode)
            case "stop" if mode == "active":
                emit("bestmove e2")
            case "state":
                emit(
                    "ok size=9 players=2 walls=10 max_plies=0 ply=0 to_move=0"
                    " result=ongoing winner=- pawns=e1,e9 walls_left=10,10"
                    " distances=8,8 placed=- record=-"
                )
            case "quit":
                emit("ok")
                return
            case _:
                emit("ok")


if __name__ == "__main__":
    run(sys.argv[1])
