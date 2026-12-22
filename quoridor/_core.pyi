from collections.abc import Callable
from typing import (
    ClassVar,
    Never,
    NotRequired,
    SupportsFloat,
    SupportsIndex,
    TypedDict,
)

import numpy as np
from numpy.typing import NDArray

type _FloatArray = NDArray[np.float32]
type _ByteArray = NDArray[np.uint8]
type _Mask = NDArray[np.bool_] | _ByteArray
type _Evaluation = tuple[_FloatArray, _FloatArray]
type _Evaluator = Callable[[_FloatArray, _ByteArray], _Evaluation]

class _SearchLine(TypedDict):
    pv: list[str]
    value: _FloatArray | None
    visits: int

class _SearchProgress(TypedDict):
    depth: int
    visits: int
    value: _FloatArray
    pv: list[str]
    time_ms: int
    lines: NotRequired[list[_SearchLine]]

class _Sample(TypedDict):
    features: _FloatArray
    legal_mask: _ByteArray
    policy: _FloatArray
    opponent_policy: _FloatArray | None
    opponent_legal_mask: _ByteArray | None
    moves_left: float
    value_category: int
    # Five probabilities in value_category order. For two players, a relative
    # value v gives ((1+v)/2, (1-v)/2, 0, 0, 0). For four, the four relative
    # shares are followed by zero.
    root_value: _FloatArray
    players: int
    full_search: bool
    game_id: int
    ply: int

class _GameResult(TypedDict):
    game_id: int
    plies: int
    winner: int | None
    samples: list[_Sample]

class ActionKind:
    MOVE: ClassVar[ActionKind]
    HWALL: ClassVar[ActionKind]
    VWALL: ClassVar[ActionKind]
    PASS: ClassVar[ActionKind]
    __members__: ClassVar[dict[str, ActionKind]]
    def __init__(self, value: SupportsIndex) -> None: ...
    def __int__(self, /) -> int: ...
    def __index__(self, /) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Action:
    # Create an action with parse_action.
    def __new__(cls, _unavailable: Never, /) -> Action: ...
    @property
    def kind(self) -> ActionKind: ...
    @property
    def square(self) -> int: ...

class GameState:
    def __init__(
        self,
        size: SupportsIndex,
        players: SupportsIndex,
        walls: SupportsIndex,
        max_plies: SupportsIndex = 0,
    ) -> None: ...
    def legal_actions(self) -> list[str]: ...
    def apply(self, notation: str) -> None: ...
    def copy(self) -> GameState: ...
    @property
    def current_player(self) -> int: ...
    @property
    def winner(self) -> int | None: ...
    @property
    def is_terminal(self) -> bool: ...
    @property
    def ply(self) -> int: ...
    @property
    def pawns(self) -> list[str]: ...
    @property
    def walls_left(self) -> list[int]: ...
    def distance_to_goal(self, seat: SupportsIndex) -> int: ...
    def perft(self, depth: SupportsIndex) -> int: ...
    def features(self) -> _FloatArray: ...
    def policy_mask(self) -> NDArray[np.bool_]: ...
    def action_index(self, notation: str) -> int: ...
    def action_from_index(self, index: SupportsIndex) -> str: ...

class SelfPlayConfig:
    def __init__(
        self,
        size: SupportsIndex = 9,
        players: SupportsIndex = 2,
        walls: SupportsIndex | None = None,
        max_plies: SupportsIndex = 512,
        *,
        full_visits: SupportsIndex = 200,
        fast_visits: SupportsIndex | None = None,
        full_probability: SupportsFloat = 0.25,
        temperature_plies: SupportsIndex = 15,
        c_puct: SupportsFloat = 1.5,
        fpu_reduction: SupportsFloat = 0.25,
        root: str = "puct",
        gumbel_actions: SupportsIndex = 16,
        solve_races: bool = False,
        opening_plies: SupportsIndex = 0,
    ) -> None: ...

class SelfPlayPool:
    def __init__(
        self, config: SelfPlayConfig, games: SupportsIndex, seed: SupportsIndex
    ) -> None: ...
    def collect(self, features_out: _FloatArray, mask_out: _Mask) -> int: ...
    def submit(
        self, policy_logits: _FloatArray, value_probs: _FloatArray
    ) -> None: ...
    def done(self) -> bool: ...
    def take_samples(self) -> list[_Sample]: ...
    def take_results(self) -> list[_GameResult]: ...

class SearchStop:
    def __init__(self) -> None: ...
    def set(self) -> None: ...
    def clear(self) -> None: ...
    def is_set(self) -> bool: ...

def parse_square(
    notation: str | bytes | bytearray, size: SupportsIndex
) -> int: ...
def format_square(square: SupportsIndex, size: SupportsIndex) -> str: ...
def parse_action(notation: str, size: SupportsIndex) -> Action: ...
def format_action(action: Action, size: SupportsIndex) -> str: ...
def action_to_index(state: GameState, action: Action) -> int: ...
def index_to_action(state: GameState, index: SupportsIndex) -> Action: ...
def value_index(state: GameState, winner: SupportsIndex | None) -> int: ...
def encode_batch(
    states: list[GameState], features: _FloatArray, legal_mask: _Mask
) -> None: ...
def mirror_features(features: _FloatArray) -> _FloatArray: ...
def mirror_policy[DType: np.generic](
    policy: NDArray[DType], n: SupportsIndex
) -> NDArray[DType]: ...
def mirror_value[DType: np.generic](
    value: NDArray[DType], players: SupportsIndex
) -> NDArray[DType]: ...
def search(
    state: GameState,
    evaluator: _Evaluator,
    *,
    simulations: SupportsIndex | None = None,
    time_ms: SupportsIndex | None = None,
    batch_size: SupportsIndex = 8,
    c_puct: SupportsFloat = 1.5,
    fpu_reduction: SupportsFloat = 0.25,
    depth: SupportsIndex | None = None,
    stop: SearchStop | None = None,
    on_progress: Callable[[_SearchProgress], object] | None = None,
    progress_ms: SupportsIndex = 100,
    virtual_loss: SupportsFloat = 1.0,
    collision_limit: SupportsIndex = -1,
    batch_visit_divisor: SupportsIndex = 0,
    lines: SupportsIndex = 0,
) -> tuple[str | None, NDArray[np.intc], _FloatArray, list[str]]: ...
