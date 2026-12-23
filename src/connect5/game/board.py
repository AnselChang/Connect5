"""
We define a board as a grid given a width and height. At each (x,y), the cell may have be empty, white, or black.
"""

from connect5.game.utils import (
    CellState,
    Position,
    Move,
    BoardConfig,
    Player,
    DEFAULT_BOARD_CONFIG,
    player_to_cell_state,
    cell_to_char,
)

import numpy as np


class Board:
    def __init__(self, config: BoardConfig | None = None):
        """Define an empty board given board configuration. Note that white goes first."""
        self._config: BoardConfig = config or DEFAULT_BOARD_CONFIG
        self._grid: np.ndarray[CellState] = np.full(
            (self._config.height, self._config.width), CellState.EMPTY
        )

        # Track the last move made on the board
        self._last_move: Move | None = None

    def copy(self) -> Board:
        """Return a deep copy of the Board object."""
        new_board = Board(self._config)
        new_board._grid = np.copy(self._grid)
        new_board._last_move = self._last_move
        return new_board

    def width(self) -> int:
        """Return the width of the board."""
        return self._config.width

    def height(self) -> int:
        """Return the height of the board."""
        return self._config.height

    def inside(self, pos: Position) -> bool:
        """Whether a given Position is inside the valid boundaries of the board."""
        return (
            pos.x >= 0
            and pos.y >= 0
            and pos.x < self._config.width
            and pos.y < self._config.height
        )

    def at(self, pos: Position) -> CellState:
        """Get the state of the board at the given position."""
        if not self.inside(pos):
            raise IndexError(f"Position {pos} is out of bounds!")
        return self._grid[pos.y][pos.x]

    def place(self, pos: Position, player: Player) -> Move:
        """Place a piece of the given state at the given position, and return the Move object representing this action."""
        if not self.inside(pos):
            raise IndexError(f"Position {pos} is out of bounds!")
        if self.at(pos) != CellState.EMPTY:
            raise ValueError(f"Position {pos} is already occupied!")

        self._grid[pos.y][pos.x] = player_to_cell_state(player)
        self._last_move = Move(pos=pos, player=player)
        return self._last_move

    def winner(self) -> CellState | None:
        """
        Return the winner of the game if there is one, EMPTY if there is a draw, otherwise None.

        Use efficient algorithm to check for a winner by only checking the last move made and its surrounding cells.
        """
        if self._last_move is None:
            # No moves made yet.
            return None

        last_pos = self._last_move.pos
        last_player = self._last_move.player
        last_state = player_to_cell_state(last_player)

        # Directions to check.
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]

        for dx, dy in directions:
            # Count the last move itself.
            count = 1

            # Check in the positive direction.
            for step in range(1, 5):
                new_x = last_pos.x + step * dx
                new_y = last_pos.y + step * dy
                new_pos = Position(new_x, new_y)
                if self.inside(new_pos) and self.at(new_pos) == last_state:
                    count += 1
                else:
                    break

            # Check in the negative direction.
            for step in range(1, 5):
                new_x = last_pos.x - step * dx
                new_y = last_pos.y - step * dy
                new_pos = Position(new_x, new_y)
                if self.inside(new_pos) and self.at(new_pos) == last_state:
                    count += 1
                else:
                    break

            if count >= 5:
                return last_state

        # Check for draw (no empty cells left).
        if not np.any(self._grid == CellState.EMPTY):
            return CellState.EMPTY

        # No winner yet.
        return None

    def current_player(self) -> Player:
        """Return the player whose turn it is to play next."""
        if self._last_move is None:
            # White goes first by default.
            return Player.WHITE
        return Player.BLACK if self._last_move.player == Player.WHITE else Player.WHITE

    def legal_moves(self) -> list[Move]:
        """Return a list of all legal moves (empty positions) on the board."""
        return [
            Move(
                pos=Position(x, y),
                player=self.current_player(),
            )
            for y in range(self._config.height)
            for x in range(self._config.width)
            if self._grid[y][x] == CellState.EMPTY
        ]

    def get_last_move(self) -> Move | None:
        """Return the last move made on the board, or None if no moves have been made."""
        return self._last_move

    def to_compact_string(self) -> str:
        """Return a compact string representation of the board state, encoding the full board state, delimiting rows with a semicolon and cells with a comma. It is prefixed with the last move then a colon, if any."""
        board_str = ";".join(
            ",".join(cell_to_char(self._grid[y][x]) for x in range(self._config.width))
            for y in range(self._config.height)
        )
        last_move_str = (
            f"{self._last_move.player.name} {self._last_move.pos}"
            if self._last_move
            else ""
        )
        return f"{last_move_str}:{board_str}"

    @classmethod
    def from_compact_string(cls, compact_str: str) -> Board:
        """Create a Board object from a compact string representation."""
        last_move_str, board_str = compact_str.split(":", 1)
        rows = board_str.split(";")
        height = len(rows)
        width = len(rows[0].split(",")) if height > 0 else 0

        board = cls(BoardConfig(width=width, height=height))

        for y, row in enumerate(rows):
            cells = row.split(",")
            for x, cell_char in enumerate(cells):
                cell_state = {
                    ".": CellState.EMPTY,
                    "W": CellState.WHITE,
                    "B": CellState.BLACK,
                }[cell_char]
                board._grid[y][x] = cell_state

        if last_move_str:
            player_name, pos_str = last_move_str.split(" ", 1)
            player = Player[player_name]
            x, y = map(int, pos_str.strip("()").split(","))
            board._last_move = Move(pos=Position(x, y), player=player)

        return board

    def __str__(self):
        """Visual representation of the board as ASCII."""
        result = ""
        for row in self._grid:
            for cell in row:
                result += cell_to_char(cell) + " "
            result += "\n"
        return result
