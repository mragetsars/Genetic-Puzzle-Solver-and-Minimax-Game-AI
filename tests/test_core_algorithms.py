from pathlib import Path
import random

import numpy as np
from PIL import Image

from src.ai_ca2 import (
    Crossover,
    GeneticAlgorithm,
    ImageAnalysis,
    Individual,
    make_initial_state,
    MinimaxAgent,
    tournament_selection,
    crossover,
)


def make_quadrant_image() -> Image.Image:
    image = Image.new("RGB", (4, 4))
    pixels = image.load()
    colors = {
        (0, 0): (255, 0, 0),
        (0, 1): (0, 255, 0),
        (1, 0): (0, 0, 255),
        (1, 1): (255, 255, 0),
    }
    for row in range(2):
        for col in range(2):
            for y in range(row * 2, row * 2 + 2):
                for x in range(col * 2, col * 2 + 2):
                    pixels[x, y] = colors[(row, col)]
    return image


def test_image_analysis_splits_expected_number_of_pieces():
    analysis = ImageAnalysis(make_quadrant_image(), rows=2, columns=2)
    assert len(analysis.pieces) == 4
    assert all(piece.image.size == (2, 2) for piece in analysis.pieces.values())


def test_individual_requires_valid_permutation():
    analysis = ImageAnalysis(make_quadrant_image(), rows=2, columns=2)
    valid = Individual(analysis.pieces, 2, 2, analysis, initial_state=[0, 1, 2, 3])
    assert valid.chromosome.shape == (2, 2)
    try:
        Individual(analysis.pieces, 2, 2, analysis, initial_state=[0, 1, 1, 3])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate piece identifiers must be rejected")


def test_crossover_returns_valid_child_permutation():
    random.seed(1)
    np.random.seed(1)
    analysis = ImageAnalysis(make_quadrant_image(), rows=2, columns=2)
    parent_1 = Individual(analysis.pieces, 2, 2, analysis, initial_state=[0, 1, 2, 3])
    parent_2 = Individual(analysis.pieces, 2, 2, analysis, initial_state=[0, 1, 2, 3])
    child = Crossover(parent_1, parent_2, analysis).run()
    assert sorted(child.chromosome.flatten().tolist()) == [0, 1, 2, 3]


def test_minimax_completes_available_box():
    state = make_initial_state(2, player1_starts=False)
    state.apply_move("row", [0, 0])
    state.apply_move("row", [0, 1])
    state.apply_move("col", [0, 0])
    state.player1_turn = False

    agent = MinimaxAgent(isPlayer1=False)
    move_type, position, value = agent.choose_move(state, max_depth=1)

    assert move_type == "col"
    assert position == [1, 0]
    assert value > 0


def test_minimax_vs_random_game_terminates():
    from src.ai_ca2 import play_minimax_vs_random

    result = play_minimax_vs_random(number_of_dots=3, max_depth=1, seed=7)
    assert result["moves_played"] > 0
    assert result["result"] in {"win", "loss", "draw"}
