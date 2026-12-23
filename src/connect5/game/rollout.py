"""
Play a rollout of a game given two policies for the two players, and an optional starting board state
and max number of moves to play. The rollout will return the final board state and the winner of the game.
"""

from uuid import uuid4

from connect5.game.board import Board, Move, CellState, Position, Player
from connect5.game.policy import Policy
from connect5.game.utils import DEFAULT_ROLLOUT_DIRECTORY

import json
import os
import time
from datetime import datetime

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class RolloutConfig:
    """Configuration for a rollout of a game."""

    max_moves: int | None = None
    starting_board: Board | None = None
    player1_policy: Policy
    player2_policy: Policy
    player1_seed: int | None = None
    player2_seed: int | None = None


@dataclass(frozen=True, kw_only=True)
class RolloutStats:
    """Statistics for a rollout of a game. They are derivable from RolloutResult."""

    num_moves: int
    winner: CellState | None
    final_board: Board


@dataclass(kw_only=True)
class RolloutResult:
    """Result of a rollout of a game."""

    stats: RolloutStats
    moves: list[Move]
    starting_board: Board | None = None

    # Optional file path to save the rollout result
    save_path: str | None = None


    def to_dict(self) -> dict:
        """Convert the RolloutResult to a compact normalized dictionary representation (no derived stats). Moves are stored as lists of tuples, assuming alteernating players."""
        return {
            "starting_board": self.starting_board.to_compact_string()
            if self.starting_board
            else None,
            "moves": [(move.pos.x, move.pos.y, move.duration) for move in self.moves],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RolloutResult":
        """Create a RolloutResult from a compact normalized dictionary representation (no derived stats). Moves are stored as lists of tuples, assuming alternating players."""
        starting_board = (
            Board.from_compact_string(data["starting_board"])
            if data["starting_board"]
            else None
        )
        moves = []
        current_player = (
            starting_board.current_player() if starting_board else Player.WHITE
        )
        for pos_tuple in data["moves"]:
            pos = Position(pos_tuple[0], pos_tuple[1])

            moves.append(Move(pos=pos, player=current_player, duration=pos_tuple[2]))
            current_player = (
                Player.BLACK if current_player == Player.WHITE else Player.WHITE
            )
        # Reconstruct the final board state after applying all moves.
        final_board = starting_board.copy() if starting_board else Board()
        for move in moves:
            final_board.place(move.pos, move.player)
        return cls(
            starting_board=starting_board,
            moves=moves,
            stats=RolloutStats(
                num_moves=len(moves),
                winner=final_board.winner(),
                final_board=final_board,
            ),
        )

    def save_to_file(
        self,
        filename: str | None = None,
        directory: str | None = None,
    ) -> str:
        """Save the RolloutResult to a JSON file. If filename is None, a default filename will be generated based on the current timestamp and random id. Returns the path to the saved file."""

        if directory is None:
            directory = DEFAULT_ROLLOUT_DIRECTORY
        os.makedirs(directory, exist_ok=True)

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rollout_{timestamp}_{uuid4()}.json"

        # Save the RolloutResult to a JSON file.
        filepath = os.path.join(directory, filename)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f)

        return filepath


    @classmethod
    def load_from_file(cls, filepath: str) -> "RolloutResult":
        """Load a RolloutResult from a JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


def rollout(
    config: RolloutConfig, on_move: callable[[Move], None] | None = None, rollout_save_directory: str | None = None
) -> RolloutResult:
    """Play a rollout of a game given two policies for the two players, and an optional starting board state
    and max number of moves to play. The rollout will return the final board state and the winner of the game.
    """
    config.player1_policy.init_with_seed(config.player1_seed)
    config.player2_policy.init_with_seed(config.player2_seed)

    board = config.starting_board.copy() if config.starting_board else Board()
    moves: list[Move] = []

    current_player_policy = config.player1_policy
    move_count = 0

    while True:
        if config.max_moves is not None and move_count >= config.max_moves:
            break

        try:
            start = time.perf_counter()
            move = current_player_policy.select_move(board)
            move = Move(
                pos=move.pos,
                player=move.player,
                duration=time.perf_counter() - start,
            )
        except ValueError:
            # No legal moves available, game is a draw.
            break

        board.place(move.pos, move.player)
        moves.append(move)
        move_count += 1

        if on_move:
            on_move(move)

        winner = board.winner()
        if winner is not None:
            break

        # Switch to the other player's policy for the next turn.
        current_player_policy = (
            config.player2_policy
            if current_player_policy == config.player1_policy
            else config.player1_policy
        )

    result = RolloutResult(
        starting_board=config.starting_board,
        stats=RolloutStats(
            num_moves=move_count,
            winner=board.winner(),
            final_board=board,
        ),
        moves=moves,
    )

    # Save the rollout result to a file if a directory is provided.
    if rollout_save_directory is not None:
        result.save_path = result.save_to_file(directory=rollout_save_directory)

    return result


@dataclass(frozen=True, kw_only=True)
class RolloutsConfig:
    """Configuration for multiple rollouts of a game to gather statistics."""

    num_rollouts: int
    player1_policy: Policy
    player2_policy: Policy


@dataclass(frozen=True, kw_only=True)
class RolloutsResult:
    """Result of multiple rollouts of a game."""

    stats: list[RolloutStats]

    @property
    def white_wins(self) -> int:
        """Return the number of rollouts won by the white player."""
        return sum(1 for stat in self.stats if stat.winner == CellState.WHITE)

    @property
    def black_wins(self) -> int:
        """Return the number of rollouts won by the black player."""
        return sum(1 for stat in self.stats if stat.winner == CellState.BLACK)

    @property
    def draws(self) -> int:
        """Return the number of rollouts that ended in a draw."""
        return sum(1 for stat in self.stats if stat.winner == CellState.EMPTY)


def rollouts(config: RolloutsConfig, rollout_save_directory: str | None) -> RolloutsResult:
    """Play multiple rollouts of a game given two policies for the two players, and return statistics."""
    stats = []
    for _ in range(config.num_rollouts):
        rollout_result = rollout(
            RolloutConfig(
                max_moves=None,
                starting_board=None,
                player1_policy=config.player1_policy,
                player2_policy=config.player2_policy,
            ),
            rollout_save_directory=rollout_save_directory,
        )
        stats.append(rollout_result.stats)
    return RolloutsResult(stats=stats)
