from valm.config import EnvConfig
from valm.env.arithmetic import ArithmeticGame
from valm.env.base import Env, TextEnv
from valm.env.wordle import WordleGame


def make_env(settings: EnvConfig, num_agents: int, group_size: int, seed: int) -> Env:
    match settings.name:
        case "arithmetic":
            game_cls = ArithmeticGame
            max_turns = ArithmeticGame.MAX_TURNS
            new_game = lambda: ArithmeticGame(settings)
        case "wordle":
            game_cls = WordleGame
            # one turn per guess; the limit comes from the config
            max_turns = settings.max_guesses
            new_game = lambda: WordleGame(settings)

    return TextEnv(
        new_game,
        max_turns,
        game_cls.INSTRUCTIONS,
        num_agents,
        group_size,
        seed,
    )
