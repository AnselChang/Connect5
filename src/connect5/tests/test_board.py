"""Tests for the Board class."""

from connect5.game.board import Board, Player, Position, CellState, BoardConfig


def test_board_initialization():
    """Test that the board initializes correctly."""
    board = Board()
    for y in range(board._config.height):
        for x in range(board._config.width):
            assert board.at(Position(x, y)) == CellState.EMPTY


def test_place_piece():
    """Test placing a piece on the board."""
    board = Board(BoardConfig(width=5, height=10))
    placements = [
        (Position(0, 0), Player.WHITE),
        (Position(4, 9), Player.BLACK),
    ]
    for pos, player in placements:
        move = board.place(pos, player)
        assert (
            board.at(pos) == CellState.WHITE
            if player == Player.WHITE
            else CellState.BLACK
        )
        assert move.pos == pos
        assert move.player == player


def test_place_piece_out_of_bounds():
    """Test placing a piece out of bounds raises an error."""
    board = Board(BoardConfig(width=5, height=10))
    try:
        board.place(Position(5, 0), Player.WHITE)
        assert False, "Expected IndexError for out-of-bounds position"
    except IndexError:
        pass


def test_place_piece_on_occupied_position():
    """Test placing a piece on an occupied position raises an error."""
    board = Board()
    pos = Position(0, 0)
    board.place(pos, Player.WHITE)
    try:
        board.place(pos, Player.BLACK)
        assert False, "Expected ValueError for occupied position"
    except ValueError:
        pass


def test_legal_moves():
    """Test that legal_moves returns all empty positions."""
    board = Board(BoardConfig(width=3, height=3))
    # Initially, all positions should be legal.
    initial_legal_moves = board.legal_moves()
    assert len(initial_legal_moves) == 9

    # Place a piece and check that the position is no longer legal.
    board.place(Position(1, 1), Player.WHITE)
    updated_legal_moves = board.legal_moves()
    assert len(updated_legal_moves) == 8
    assert Position(1, 1) not in [move.pos for move in updated_legal_moves]
