import select
from typing import Literal
from pydantic import BaseModel, ConfigDict
import random
import re
from collections import Counter
from functools import cache
from pathlib import Path

from valm.env.base import Game

WORDS_PATH = Path("env_assets/wordle_words.txt")
GUESS_RE = re.compile(r"\b[a-z]{5}\b", re.IGNORECASE)

# shaping reward for each position the first time it turns yellow-or-green,
# and again the first time it turns green
POSITION_REWARD = 0.025
SOLVED_REWARD = 0.75

class WordleEnvConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: Literal["wordle"] = "wordle"
    max_guesses: int

@cache
def load_words() -> list[str]:
    return WORDS_PATH.read_text().split()


def score_guess(guess: str, secret: str) -> list[str]:
    """Wordle feedback per position: G (right spot), Y (wrong spot), X (absent)."""
    feedback = ["G" if g == s else "X" for g, s in zip(guess, secret)]
    unmatched = Counter(s for g, s in zip(guess, secret) if g != s)
    for i, g in enumerate(guess):
        if feedback[i] == "X" and unmatched[g] > 0:
            unmatched[g] -= 1
            feedback[i] = "Y"
    return feedback

def counts_set(s: str) -> set[str]:
    return {f"{k}{i}" for k, v in Counter(s).items() for i in range(v)}


WORD_LEN = 5

class WordleGame(Game):
    INSTRUCTIONS = "You are playing Wordle. Guess the secret 5-letter word. After each guess you will see a feedback row above your guess, with one symbol per letter position: G = correct letter in the correct position, Y = letter is in the word but in the wrong position, X = letter is not in the word. Think very briefly (2-3 sentences) then respond with your next guess. The last 5-letter word (a-z) that appears in your response is taken as your guess, so do not write other 5-letter words after it."

    def __init__(self, config: WordleEnvConfig):
        self.config = config

    def reset(self, rng: random.Random) -> tuple[str, dict[str, float]]:
        self.secret = rng.choice(load_words())
        self.guesses = 0
        self.yellow_set = counts_set(self.secret)
        self.got_green = [False] * WORD_LEN
        return "Make your first guess now", {"word_found": 0.0}

    def step(self, action: str) -> tuple[str, float, bool, dict[str, float]]:
        guesses = GUESS_RE.findall(action)
        self.guesses += 1

        if guesses:
            guess = guesses[-1].upper()
            feedback = score_guess(guess, self.secret)
            reward = self._shaping_reward(guess, feedback)
            word_found = guess == self.secret
            if word_found:
                reward += SOLVED_REWARD
            obs = (
                "Your feedback is:\n"
                + "".join(f"{f} " for f in feedback)
                + "\n"
                + "".join(f"{g} " for g in guess)
                + "\n"
            )
        else:
            obs, reward, word_found = "No guess was found", 0.0, False

        remaining = self.config.max_guesses - self.guesses
        obs += f"\nYou have {remaining} {'guesses' if remaining > 1 else 'guess'} left"
        done = word_found or self.guesses >= self.config.max_guesses
        return obs, reward, done, {"word_found": float(word_found)}

    def _shaping_reward(self, guess: str, feedback: list[str]) -> float:
        reward = 0.0
        for i, f in enumerate(feedback):
            if f == "G" and not self.got_green[i]:
                self.got_green[i] = True
                reward += POSITION_REWARD

        for g in counts_set(guess):
            if g in self.yellow_set:
                self.yellow_set.remove(g)
                reward += POSITION_REWARD

        return reward
