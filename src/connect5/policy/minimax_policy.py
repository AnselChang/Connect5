"""Minimax policy with alpha-beta pruning for Connect5."""

import time
from dataclasses import dataclass, replace

from connect5.game.board import Board
from connect5.game.policy import Policy
from connect5.game.utils import CellState, Move, Player, Position, player_to_cell_state

# Larger than any heuristic total, so a forced win always outranks a static score.
_WIN = 1_000_000_000
_INF = _WIN + 1
# Score for a 5-cell window containing 0..5 stones of one color and none of the other.
_LINE_SCORE = (0, 1, 10, 80, 800, 8_000)
_SPAN = 5
_DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


@dataclass(frozen=True, kw_only=True)
class MinimaxPolicyConfig:
    """Tunable parameters for MinimaxPolicy.

    depth: plies to search. 1 scores the position after each candidate move.
    radius: empty cells farther than this Chebyshev distance from a stone are ignored.
        On an empty board the center cell is the only candidate.
    """

    depth: int = 2
    radius: int = 2


class MinimaxPolicy(Policy):
    """Pick a move by depth-limited minimax with alpha-beta pruning."""

    def __init__(self, config: MinimaxPolicyConfig | None = None):
        super().__init__()
        self.config = config or MinimaxPolicyConfig()

    def select_move(self, board: Board) -> Move:
        """Select the move with the best alpha-beta score for the player to move."""
        started = time.perf_counter()
        moves = self._ordered_candidates(board)
        if not moves:
            raise ValueError("No legal moves available.")

        alpha = -_INF
        beta = _INF
        best_move = moves[0]
        best_score = -_INF
        for move in moves:
            child = board.copy()
            child.place(move.pos, move.player)
            score = -self._negamax(child, self.config.depth - 1, -beta, -alpha)
            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if best_score >= _WIN:
                break
        return replace(best_move, duration=time.perf_counter() - started)

    def _negamax(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        """Score `board` for the player about to move. Higher is better for that player."""
        winner = board.winner()
        if winner == CellState.EMPTY:
            return 0
        if winner is not None:
            # The player who just moved won, so the player to move has lost.
            return -_WIN
        if depth <= 0:
            return _heuristic(board)

        best = -_INF
        for move in self._ordered_candidates(board):
            child = board.copy()
            child.place(move.pos, move.player)
            score = -self._negamax(child, depth - 1, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta or best >= _WIN:
                break
        return best

    def _ordered_candidates(self, board: Board) -> list[Move]:
        """Candidate moves, winning moves first, then moves nearer the last stone."""
        moves = self._candidates(board)
        player = board.current_player()
        own = player_to_cell_state(player)
        last = board.get_last_move()

        def sort_key(move: Move) -> tuple[int, int]:
            trial = board.copy()
            trial.place(move.pos, player)
            won = 0 if trial.winner() == own else 1
            if last is None:
                distance = 0
            else:
                distance = abs(move.pos.x - last.pos.x) + abs(move.pos.y - last.pos.y)
            return (won, distance)

        moves.sort(key=sort_key)
        return moves

    def _candidates(self, board: Board) -> list[Move]:
        player = board.current_player()
        width = board.width()
        height = board.height()
        occupied = [
            (x, y)
            for y in range(height)
            for x in range(width)
            if board.at(Position(x, y)) != CellState.EMPTY
        ]
        if not occupied:
            return [Move(pos=Position(width // 2, height // 2), player=player)]

        radius = self.config.radius
        found: list[Move] = []
        seen: set[tuple[int, int]] = set()
        for sx, sy in occupied:
            for dy in range(-radius, radius + 1):
                y = sy + dy
                for dx in range(-radius, radius + 1):
                    x = sx + dx
                    if (x, y) in seen or not board.inside(Position(x, y)):
                        continue
                    if board.at(Position(x, y)) != CellState.EMPTY:
                        continue
                    seen.add((x, y))
                    found.append(Move(pos=Position(x, y), player=player))
        if not found:
            return board.legal_moves()
        return found


def _heuristic(board: Board) -> int:
    """Static score for the player to move, from overlapping windows of five cells."""
    me = player_to_cell_state(board.current_player())
    them = CellState.BLACK if me == CellState.WHITE else CellState.WHITE
    width = board.width()
    height = board.height()
    score = 0
    for dx, dy in _DIRECTIONS:
        for y in range(height):
            for x in range(width):
                end = Position(x + (_SPAN - 1) * dx, y + (_SPAN - 1) * dy)
                if not board.inside(end):
                    continue
                own = 0
                opp = 0
                for step in range(_SPAN):
                    state = board.at(Position(x + step * dx, y + step * dy))
                    if state == me:
                        own += 1
                    elif state == them:
                        opp += 1
                if own and opp:
                    continue
                if own:
                    score += _LINE_SCORE[own]
                else:
                    score -= _LINE_SCORE[opp]
    return score
