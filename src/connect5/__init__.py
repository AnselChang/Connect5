from connect5.game.rollout import rollouts, RolloutsConfig, rollout, RolloutConfig
from connect5.game.utils import DEFAULT_ROLLOUT_DIRECTORY

from connect5.game.policy import RandomPolicy
from connect5.policy.network_policy import NetworkPolicy
from connect5.policy.minimax_policy import MinimaxPolicy

import os




def main() -> None:
    """Run a simple rollout of a game using random policies for both players."""

    # result = rollouts(
    #     RolloutsConfig(
    #         num_rollouts=1,
    #         player1_policy=policy,
    #         player2_policy=RandomPolicy(),
    #     ),
    #     rollout_save_directory=os.path.join(DEFAULT_ROLLOUT_DIRECTORY, "test"),
    # )
    result = rollout(
        RolloutConfig(
            max_moves=20,
            player1_policy=MinimaxPolicy(),
            player2_policy=MinimaxPolicy(),
        ),
        rollout_save_directory=os.path.join(DEFAULT_ROLLOUT_DIRECTORY, "test"),
    )

    # print(f"White wins: {result.white_wins}")
    # print(f"Black wins: {result.black_wins}")
    # print(f"Draws: {result.draws}")
