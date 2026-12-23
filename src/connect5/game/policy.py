"""
Generic policy for playing a rollout of a game. Also defines an example random policy that selects a random move.
"""

from abc import ABC, abstractmethod

from connect5.game.utils import Move
from connect5.game.board import Board

import random


class Policy(ABC):
    """Abstract base class for a policy that selects moves in a game."""

    def init_with_seed(self, seed: int | None = None):
        """Initialize the policy with an optional random seed."""
        self._seed = seed

    @abstractmethod
    def select_move(self, board: Board) -> Move:
        """Select a move given the current board state."""
        pass


class RandomPolicy(Policy):
    """A policy that selects a random legal move."""

    def init_with_seed(self, seed: int | None = None):
        """Initialize the random policy with an optional random seed."""
        super().init_with_seed(seed)
        self._random = random.Random(seed)

    def select_move(self, board: Board) -> Move:
        """Select a random legal move from the current board state."""
        legal_moves = board.legal_moves()
        if not legal_moves:
            raise ValueError("No legal moves available.")

        return self._random.choice(legal_moves)
