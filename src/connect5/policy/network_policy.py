import torch
import torch.nn as nn
import torch.nn.functional as functional

from connect5.game.board import Board, Move, Position, CellState, player_to_cell_state
from connect5.game.policy import Policy

from dataclasses import dataclass

class MoveNetwork(nn.Module):
    """A convolutional neural network that takes a board state as input and outputs a probability distribution over legal moves."""
    
    def __init__(self, board_size: int):
        super().__init__()
        self.board_size = board_size

        # Define the convolutional layers.
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=8, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1, stride=1)
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1, stride=1)

        # Define the fully connected layers.
        self.fc1 = nn.Linear(32 * board_size * board_size, 256)
        self.fc2 = nn.Linear(256, board_size * board_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = functional.relu(self.conv1(x))
        x = functional.relu(self.conv2(x))
        x = functional.relu(self.conv3(x))

        # Flatten the tensor for the fully connected layers.
        x = torch.flatten(x, 1)
        x = functional.relu(self.fc1(x))
        x = self.fc2(x)

        return x


def predict_move_raw(model: MoveNetwork, board_tensor: torch.Tensor) -> torch.Tensor:
    """
    Given a board state tensor, predict the next move using the policy network.
    
    Shape of board_tensor: (batch_size, 3, board_size, board_size)
    Returns shape: (batch_size, board_size * board_size) representing the probability distribution over moves.
    """
    model.eval()  # Set the model to evaluation mode.
    with torch.no_grad():
        logits = model(board_tensor)
        probabilities = functional.softmax(logits, dim=1)
    return probabilities


def board_to_tensor(board: Board) -> torch.Tensor:
    """
    Convert a Board object to a tensor representation suitable for the policy network. Assume that it is the policy's turn.
    
    The tensor has shape (2, board_size, board_size):
    - Channel 0: Policy player's pieces (1 if present, else 0)
    - Channel 1: Policy player's opponent's pieces (1 if present, else 0)
    """
    board_size = board.width()
    tensor = torch.zeros((2, board_size, board_size), dtype=torch.float32)

    for y in range(board.height()):
        for x in range(board.width()):
            pos = Position(x, y)
            cell_state = board.at(pos)
            if cell_state == player_to_cell_state(board.current_player()):
                # Policy player's piece.
                tensor[0, y, x] = 1.0
            elif cell_state != CellState.EMPTY:
                # Policy player's opponent's piece.
                tensor[1, y, x] = 1.0

    return tensor

def predict_move(model: MoveNetwork, board: Board) -> list[tuple[Move, float]]:
    """
    Given a Board object, return the predicted moves and their probabilities.
    Returns a list of tuples: (Move, probability)
    """
    # Convert the board to a tensor representation: (batch_size, channels, y, x) = (1, 2, 15, 15)
    board_tensor = board_to_tensor(board).unsqueeze(0)

    # Get the predicted probabilities for each move: single dimension (15*15)
    probabilities = predict_move_raw(model, board_tensor).squeeze(0)

    # Get legal moves and their corresponding probabilities.
    legal_moves = board.legal_moves()
    move_probabilities = []
    for move in legal_moves:
        index = move.pos.y * board.width() + move.pos.x
        prob = probabilities[index].item()
        move_probabilities.append((move, prob))

    return move_probabilities


class NetworkPolicy(Policy):

    def __init__(self):
        super().__init__()
        self.model = MoveNetwork(15).to(device="cpu")

    def select_move(self, board: Board) -> Move:
        """Select move from policy network."""
        move_logprobs: list[tuple[Move, float]] = predict_move(self.model, board)
        print("============\n\nProbabilities:", "\n".join([str(logprob) for logprob in move_logprobs]))

        # Find the highest-probability move and return it
        best_move_logprob: tuple[Move, float] | None = None
        for move_logprob in move_logprobs:
            if not best_move_logprob or best_move_logprob[1] < move_logprob[1]:
                best_move_logprob = move_logprob

        if not best_move_logprob:
            raise ValueError("no legal moves found!")
        return best_move_logprob[0]