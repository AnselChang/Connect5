from dataclasses import dataclass
from enum import Enum


class Player(Enum):
    """Defines the two players in the game."""

    WHITE = 1
    BLACK = 2


class CellState(Enum):
    """Defines the possible state at a single (x,y)"""

    EMPTY = 0
    WHITE = 1
    BLACK = 2


def player_to_cell_state(player: Player) -> CellState:
    """Convert a Player enum to the corresponding CellState enum."""
    if player == Player.WHITE:
        return CellState.WHITE
    elif player == Player.BLACK:
        return CellState.BLACK
    else:
        raise ValueError(f"Invalid player: {player}")


def cell_state_to_player(state: CellState) -> Player:
    """Convert a CellState enum to the corresponding Player enum."""
    if state == CellState.WHITE:
        return Player.WHITE
    elif state == CellState.BLACK:
        return Player.BLACK
    else:
        raise ValueError(f"Invalid cell state: {state}. Must be WHITE or BLACK.")


def cell_to_char(state: CellState) -> str:
    """Give string representation of each cell."""
    return {
        CellState.EMPTY: ".",
        CellState.WHITE: "W",
        CellState.BLACK: "B",
    }[state]


def cell_to_str(state: CellState) -> str:
    """Give string representation of each cell."""
    return {
        CellState.EMPTY: "empty",
        CellState.WHITE: "white",
        CellState.BLACK: "black",
    }[state]


@dataclass(frozen=True)
class Position:
    """The grid's coordinate system. (0,0) represents the top-left corner of the board."""

    x: int
    y: int

    def __str__(self) -> str:
        """(x,y) string representation of the position."""
        return f"({self.x},{self.y})"


@dataclass(frozen=True, kw_only=True)
class Move:
    """A move is defined by a position and the state of the piece placed at that position."""

    pos: Position
    player: Player

    # Duration in seconds it took to make the move.
    duration: float | None = None

    def __str__(self) -> str:
        """String representation of the move."""
        return f"{self.player.name} {self.pos}"


@dataclass(frozen=True, kw_only=True)
class BoardConfig:
    width: int
    height: int


DEFAULT_BOARD_SIZE = 15
DEFAULT_BOARD_CONFIG = BoardConfig(width=DEFAULT_BOARD_SIZE, height=DEFAULT_BOARD_SIZE)

DEFAULT_ROLLOUT_DIRECTORY = "/Users/anselchang/Documents/github/Connect5/data/rollouts"