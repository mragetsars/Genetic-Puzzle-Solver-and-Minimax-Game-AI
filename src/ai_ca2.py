"""Core algorithms for AI Computer Assignment 2.

This module contains the testable, non-GUI implementation of two assignment
parts:

1. A genetic algorithm for square-tile jigsaw reconstruction.
2. A Minimax agent with alpha-beta pruning for Dots and Boxes.

The implementation intentionally avoids notebook-only state so that it can be
imported from tests, scripts, and the standardized notebook.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
import math
from pathlib import Path
import random
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm


@dataclass(frozen=True)
class Piece:
    """Wrapper for a uniquely identified puzzle tile."""

    id: int
    image: Image.Image


class ImageAnalysis:
    """Split an image into puzzle pieces and precompute edge dissimilarities."""

    def __init__(self, image: Image.Image, rows: int, columns: int):
        if rows <= 0 or columns <= 0:
            raise ValueError("rows and columns must be positive integers")

        self._image = image.convert("RGB")
        self._rows = rows
        self._columns = columns
        self._pieces = self._split_image()
        self._dissimilarity_matrix = self._calculate_dissimilarity_matrix()

    @property
    def pieces(self) -> Dict[int, Piece]:
        return self._pieces

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def columns(self) -> int:
        return self._columns

    def get_dissimilarity(self, ids: Tuple[int, int], orientation: str) -> float:
        """Return the precomputed SSD score for two adjacent pieces.

        Parameters
        ----------
        ids:
            Pair of piece identifiers.
        orientation:
            ``"L-R"`` means the first piece is left of the second one.
            ``"T-D"`` means the first piece is above the second one.
        """

        return self._dissimilarity_matrix[ids][orientation]

    def _split_image(self) -> Dict[int, Piece]:
        width, height = self._image.size
        piece_width = width // self._columns
        piece_height = height // self._rows

        pieces: Dict[int, Piece] = {}
        piece_id = 0
        for row in range(self._rows):
            for column in range(self._columns):
                left = column * piece_width
                top = row * piece_height
                right = left + piece_width
                bottom = top + piece_height
                pieces[piece_id] = Piece(piece_id, self._image.crop((left, top, right, bottom)))
                piece_id += 1
        return pieces

    def _calculate_dissimilarity_matrix(self) -> Dict[Tuple[int, int], Dict[str, float]]:
        matrix: Dict[Tuple[int, int], Dict[str, float]] = {}
        total = self._rows * self._columns
        for i in range(total):
            for j in range(total):
                if i == j:
                    continue
                piece_1 = self._pieces[i].image
                piece_2 = self._pieces[j].image
                matrix[(i, j)] = {
                    "L-R": self._dissimilarity_measure(piece_1, piece_2, "L-R"),
                    "T-D": self._dissimilarity_measure(piece_1, piece_2, "T-D"),
                }
        return matrix

    @staticmethod
    def _dissimilarity_measure(piece_1: Image.Image, piece_2: Image.Image, orientation: str) -> float:
        """Compute normalized edge SSD for two candidate neighboring pieces."""

        array_1 = np.asarray(piece_1.convert("RGB"), dtype=np.float32)
        array_2 = np.asarray(piece_2.convert("RGB"), dtype=np.float32)

        if orientation == "L-R":
            edge_1 = array_1[:, -1, :]
            edge_2 = array_2[:, 0, :]
        elif orientation == "T-D":
            edge_1 = array_1[-1, :, :]
            edge_2 = array_2[0, :, :]
        else:
            raise ValueError(f"unknown orientation: {orientation!r}")

        difference = edge_1 - edge_2
        return float(np.mean(difference * difference))


class Individual:
    """Permutation-based candidate solution for the jigsaw puzzle."""

    def __init__(
        self,
        pieces: Dict[int, Piece],
        rows: int,
        columns: int,
        analysis: ImageAnalysis,
        initial_state: Optional[Sequence[int]] = None,
    ):
        self._pieces = pieces
        self._rows = rows
        self._columns = columns
        self._analysis = analysis

        total = rows * columns
        if len(pieces) != total:
            raise ValueError("number of pieces must match rows * columns")

        if initial_state is None:
            permutation = list(range(total))
            np.random.shuffle(permutation)
        else:
            permutation = [int(value) for value in initial_state]
            if len(permutation) != total:
                raise ValueError("initial_state length must match rows * columns")
            if sorted(permutation) != list(range(total)):
                raise ValueError("initial_state must be a valid permutation of piece identifiers")

        self._chromosome = np.array(permutation, dtype=int).reshape(rows, columns)
        self._fitness_cache: Optional[float] = None

    @property
    def chromosome(self) -> np.ndarray:
        return self._chromosome.copy()

    @property
    def fitness(self) -> float:
        """Fitness is the inverse of the average dissimilarity over all borders."""

        if self._fitness_cache is not None:
            return self._fitness_cache

        total = 0.0
        for row in range(self._rows):
            for column in range(self._columns - 1):
                left_id = int(self._chromosome[row, column])
                right_id = int(self._chromosome[row, column + 1])
                total += self._analysis.get_dissimilarity((left_id, right_id), "L-R")

        for row in range(self._rows - 1):
            for column in range(self._columns):
                top_id = int(self._chromosome[row, column])
                bottom_id = int(self._chromosome[row + 1, column])
                total += self._analysis.get_dissimilarity((top_id, bottom_id), "T-D")

        number_of_edges = (self._rows * (self._columns - 1)) + (self._columns * (self._rows - 1))
        average_dissimilarity = total / max(1, number_of_edges)
        self._fitness_cache = 1.0 / (1e-8 + average_dissimilarity)
        return self._fitness_cache

    def piece_size(self) -> Tuple[int, int]:
        first_piece = next(iter(self._pieces.values()))
        return first_piece.image.size

    def piece_by_id(self, piece_id: int) -> Image.Image:
        return self._pieces[int(piece_id)].image

    def to_image(self) -> Image.Image:
        """Reassemble the chromosome into an RGB image."""

        piece_width, piece_height = self.piece_size()
        canvas = Image.new("RGB", (self._columns * piece_width, self._rows * piece_height))

        for row in range(self._rows):
            for column in range(self._columns):
                piece_id = int(self._chromosome[row, column])
                canvas.paste(self.piece_by_id(piece_id), (column * piece_width, row * piece_height))
        return canvas

    def __getitem__(self, key):
        return self._chromosome[key]

    def __repr__(self) -> str:
        return f"Individual(fitness={self.fitness:.6g})"


def roulette_selection(population: List[Individual], elite_size: int) -> List[Tuple[Individual, Individual]]:
    """Choose parent pairs using roulette-wheel selection."""

    sorted_population = sorted(population, key=lambda individual: individual.fitness, reverse=True)
    pool = sorted_population[elite_size:]
    if not pool:
        return []

    fitnesses = np.array([individual.fitness for individual in pool], dtype=np.float64)
    total_fitness = float(np.sum(fitnesses))
    weights = fitnesses / total_fitness if total_fitness > 0 else np.ones(len(pool)) / len(pool)
    cumulative_weights = list(accumulate(weights))

    pairs: List[Tuple[Individual, Individual]] = []
    for _ in range((len(population) - elite_size) // 2):
        index_1 = bisect_left(cumulative_weights, random.uniform(0, cumulative_weights[-1]))
        index_2 = bisect_left(cumulative_weights, random.uniform(0, cumulative_weights[-1]))
        pairs.append((pool[index_1], pool[index_2]))
    return pairs


def tournament_selection(
    population: List[Individual], elite_size: int, tournament_size: int = 3
) -> List[Tuple[Individual, Individual]]:
    """Choose parent pairs using tournament selection."""

    sorted_population = sorted(population, key=lambda individual: individual.fitness, reverse=True)
    pool = sorted_population[elite_size:]
    if not pool:
        return []

    actual_size = min(tournament_size, len(pool))
    pairs: List[Tuple[Individual, Individual]] = []
    for _ in range((len(population) - elite_size) // 2):
        group_1 = random.sample(pool, k=actual_size)
        group_2 = random.sample(pool, k=actual_size)
        pairs.append((max(group_1, key=lambda x: x.fitness), max(group_2, key=lambda x: x.fitness)))
    return pairs


def _edge_dissimilarity(analysis: ImageAnalysis, anchor_id: int, candidate_id: int, orientation: str) -> float:
    """Score candidate placement relative to an anchor piece.

    ``orientation`` is the candidate position with respect to the anchor:
    ``R`` means candidate is to the right of anchor, ``L`` to the left,
    ``D`` below, and ``T`` above.
    """

    if orientation == "R":
        return analysis.get_dissimilarity((anchor_id, candidate_id), "L-R")
    if orientation == "L":
        return analysis.get_dissimilarity((candidate_id, anchor_id), "L-R")
    if orientation == "D":
        return analysis.get_dissimilarity((anchor_id, candidate_id), "T-D")
    if orientation == "T":
        return analysis.get_dissimilarity((candidate_id, anchor_id), "T-D")
    raise ValueError(f"unknown orientation: {orientation!r}")


def complementary_orientation(orientation: str) -> str:
    return {"T": "D", "R": "L", "D": "T", "L": "R"}[orientation]


class Crossover:
    """Heuristic crossover that preserves shared and visually plausible adjacency."""

    SHARED_PIECE_PRIORITY = -10.0
    BUDDY_PIECE_PRIORITY = -1.0

    def __init__(self, parent_1: Individual, parent_2: Individual, analysis: ImageAnalysis):
        self._parents = (parent_1, parent_2)
        self._analysis = analysis
        self._pieces_length = len(parent_1._pieces)
        self._child_rows = parent_1._rows
        self._child_columns = parent_1._columns
        self._kernel: Dict[int, Tuple[int, int]] = {}
        self._taken_positions: set[Tuple[int, int]] = set()
        self._candidate_pieces: List[Tuple[float, Tuple[Tuple[int, int], int], Tuple[Optional[int], Optional[str]]]] = []
        self._min_row = 0
        self._max_row = 0
        self._min_column = 0
        self._max_column = 0

        self._position_indices: List[Dict[int, Tuple[int, int]]] = []
        for parent in self._parents:
            index = {
                int(parent._chromosome[row, column]): (row, column)
                for row in range(parent._rows)
                for column in range(parent._columns)
            }
            self._position_indices.append(index)

    def run(self) -> Individual:
        self._initialize_kernel()

        while not self._is_kernel_full():
            if not self._candidate_pieces:
                for piece_id, position in list(self._kernel.items()):
                    self._update_candidate_pieces(piece_id, position)

                if not self._candidate_pieces:
                    remaining = [piece_id for piece_id in range(self._pieces_length) if piece_id not in self._kernel]
                    if not remaining:
                        break
                    for _, position in self._available_boundaries((0, 0)):
                        self._add_candidate_to_heap(0.0, remaining[0], position, (None, None))
                        break

            if not self._candidate_pieces:
                # A disconnected kernel can occasionally have no valid boundary within
                # the target rectangle. The child() method fills the remaining slots
                # with unused pieces while preserving permutation validity.
                break

            _, (position, piece_id), _ = heapq.heappop(self._candidate_pieces)
            if not self._is_valid_piece(piece_id) or position in self._taken_positions:
                continue
            self._put_piece_to_kernel(piece_id, position)

        return self.child()

    def child(self) -> Individual:
        """Assemble a valid child chromosome from the placed kernel.

        The original notebook accidentally created a new random individual here;
        this version preserves the kernel layout by passing ``initial_state``.
        """

        ordered_piece_ids: List[Optional[int]] = [None] * self._pieces_length
        for piece_id, (row, column) in self._kernel.items():
            index = (row - self._min_row) * self._child_columns + (column - self._min_column)
            if 0 <= index < self._pieces_length:
                ordered_piece_ids[index] = piece_id

        used_piece_ids = {piece_id for piece_id in ordered_piece_ids if piece_id is not None}
        unused_piece_ids = [piece_id for piece_id in range(self._pieces_length) if piece_id not in used_piece_ids]
        for index in range(self._pieces_length):
            if ordered_piece_ids[index] is None:
                ordered_piece_ids[index] = unused_piece_ids.pop(0)

        return Individual(
            self._parents[0]._pieces,
            self._child_rows,
            self._child_columns,
            self._analysis,
            initial_state=[int(piece_id) for piece_id in ordered_piece_ids],
        )

    def _initialize_kernel(self) -> None:
        self._put_piece_to_kernel(random.randrange(self._pieces_length), (0, 0))

    def _put_piece_to_kernel(self, piece_id: int, position: Tuple[int, int]) -> None:
        self._kernel[piece_id] = position
        self._taken_positions.add(position)
        self._update_kernel_boundaries(position)
        self._update_candidate_pieces(piece_id, position)

    def _update_candidate_pieces(self, piece_id: int, position: Tuple[int, int]) -> None:
        for orientation, candidate_position in self._available_boundaries(position):
            self.add_piece_candidate(piece_id, orientation, candidate_position)

    def add_piece_candidate(self, piece_id: int, orientation: str, position: Tuple[int, int]) -> None:
        shared_piece = self._get_shared_piece(piece_id, orientation)
        if self._is_valid_piece(shared_piece):
            self._add_candidate_to_heap(self.SHARED_PIECE_PRIORITY, shared_piece, position, (piece_id, orientation))
            return

        buddy_piece = self._get_buddy_piece(piece_id, orientation)
        if self._is_valid_piece(buddy_piece):
            self._add_candidate_to_heap(self.BUDDY_PIECE_PRIORITY, buddy_piece, position, (piece_id, orientation))
            return

        best_id, best_score = self._get_best_match_piece(piece_id, orientation)
        if self._is_valid_piece(best_id):
            self._add_candidate_to_heap(best_score, best_id, position, (piece_id, orientation))

    def _get_shared_piece(self, piece_id: int, orientation: str) -> Optional[int]:
        neighbor_ids: List[Optional[int]] = []
        for parent, index in zip(self._parents, self._position_indices):
            row, column = index[piece_id]
            if orientation == "T":
                candidate_position = (row - 1, column)
            elif orientation == "R":
                candidate_position = (row, column + 1)
            elif orientation == "D":
                candidate_position = (row + 1, column)
            elif orientation == "L":
                candidate_position = (row, column - 1)
            else:
                raise ValueError(f"unknown orientation: {orientation!r}")

            candidate_row, candidate_column = candidate_position
            if 0 <= candidate_row < parent._rows and 0 <= candidate_column < parent._columns:
                neighbor_ids.append(int(parent._chromosome[candidate_row, candidate_column]))
            else:
                neighbor_ids.append(None)

        if neighbor_ids[0] is not None and neighbor_ids[0] == neighbor_ids[1]:
            return neighbor_ids[0]
        return None

    def _get_buddy_piece(self, piece_id: int, orientation: str) -> Optional[int]:
        best_id, _ = self._get_best_match_piece(piece_id, orientation)
        if best_id is None:
            return None

        reverse_orientation = complementary_orientation(orientation)
        reverse_best_id, _ = self._get_best_match_piece(best_id, reverse_orientation, allow_piece_id=piece_id)
        return best_id if reverse_best_id == piece_id else None

    def _get_best_match_piece(
        self,
        piece_id: int,
        orientation: str,
        allow_piece_id: Optional[int] = None,
    ) -> Tuple[Optional[int], float]:
        remaining = [candidate_id for candidate_id in range(self._pieces_length) if candidate_id != piece_id]
        if allow_piece_id is None:
            remaining = [candidate_id for candidate_id in remaining if candidate_id not in self._kernel]
        else:
            remaining = [
                candidate_id
                for candidate_id in remaining
                if candidate_id == allow_piece_id or candidate_id not in self._kernel
            ]

        if not remaining:
            return None, math.inf

        scored_candidates = [
            (candidate_id, _edge_dissimilarity(self._analysis, piece_id, candidate_id, orientation))
            for candidate_id in remaining
        ]
        return min(scored_candidates, key=lambda item: item[1])

    def _add_candidate_to_heap(
        self,
        priority: float,
        piece_id: int,
        position: Tuple[int, int],
        relative_piece: Tuple[Optional[int], Optional[str]],
    ) -> None:
        heapq.heappush(self._candidate_pieces, (float(priority), (position, int(piece_id)), relative_piece))

    def _available_boundaries(self, row_and_column: Tuple[int, int]) -> List[Tuple[str, Tuple[int, int]]]:
        row, column = row_and_column
        boundaries: List[Tuple[str, Tuple[int, int]]] = []
        if self._is_kernel_full():
            return boundaries

        positions = {"T": (row - 1, column), "R": (row, column + 1), "D": (row + 1, column), "L": (row, column - 1)}
        for orientation, position in positions.items():
            if position not in self._taken_positions and self._is_in_range(position):
                boundaries.append((orientation, position))
        return boundaries

    def _is_kernel_full(self) -> bool:
        return len(self._kernel) == self._pieces_length

    def _is_in_range(self, position: Tuple[int, int]) -> bool:
        return self._is_row_in_range(position[0]) and self._is_column_in_range(position[1])

    def _is_row_in_range(self, row: int) -> bool:
        return abs(min(self._min_row, row)) + abs(max(self._max_row, row)) < self._child_rows

    def _is_column_in_range(self, column: int) -> bool:
        return abs(min(self._min_column, column)) + abs(max(self._max_column, column)) < self._child_columns

    def _update_kernel_boundaries(self, position: Tuple[int, int]) -> None:
        self._min_row = min(self._min_row, position[0])
        self._max_row = max(self._max_row, position[0])
        self._min_column = min(self._min_column, position[1])
        self._max_column = max(self._max_column, position[1])

    def _is_valid_piece(self, piece_id: Optional[int]) -> bool:
        return piece_id is not None and piece_id not in self._kernel


def crossover(parent_1: Individual, parent_2: Individual, analysis: ImageAnalysis) -> Individual:
    return Crossover(parent_1, parent_2, analysis).run()


def mutation(individual: Individual, mutation_rate: float = 0.02) -> Individual:
    """Apply swap mutation while preserving permutation validity."""

    rows, columns = individual._rows, individual._columns
    chromosome = individual._chromosome.copy()
    for row in range(rows):
        for column in range(columns):
            if random.random() < mutation_rate:
                swap_row = random.randrange(rows)
                swap_column = random.randrange(columns)
                chromosome[row, column], chromosome[swap_row, swap_column] = (
                    chromosome[swap_row, swap_column],
                    chromosome[row, column],
                )
    return Individual(individual._pieces, rows, columns, individual._analysis, initial_state=chromosome.flatten())


@dataclass
class GeneticAlgorithm:
    image_path: str | Path
    population_size: int
    generations: int
    elite_size: int
    mutation_rate: float
    selection_method: Callable[[List[Individual], int], List[Tuple[Individual, Individual]]]
    crossover_method: Callable[[Individual, Individual, ImageAnalysis], Individual]
    seed: Optional[int] = None

    def run(self, rows: int, columns: int, progress: bool = True) -> Tuple[Individual, List[Image.Image], List[float]]:
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

        image = Image.open(self.image_path).convert("RGB")
        analysis = ImageAnalysis(image, rows, columns)
        pieces = analysis.pieces
        population = [Individual(pieces, rows, columns, analysis) for _ in range(self.population_size)]

        snapshots: List[Image.Image] = []
        best_fitness_history: List[float] = []
        best_so_far: Optional[Individual] = None
        best_fitness = -math.inf

        for _ in tqdm(range(self.generations), desc="Evolving", disable=not progress):
            population.sort(key=lambda individual: individual.fitness, reverse=True)
            elites = population[: self.elite_size]
            parent_pairs = self.selection_method(population, self.elite_size)

            children: List[Individual] = []
            for parent_1, parent_2 in parent_pairs:
                child = self.crossover_method(parent_1, parent_2, analysis)
                children.append(mutation(child, self.mutation_rate))

            next_population = elites + children
            while len(next_population) < self.population_size:
                next_population.append(Individual(pieces, rows, columns, analysis))
            population = next_population[: self.population_size]

            current_best = max(population, key=lambda individual: individual.fitness)
            if current_best.fitness > best_fitness:
                best_fitness = current_best.fitness
                best_so_far = current_best
                snapshots.append(current_best.to_image())
            best_fitness_history.append(best_fitness)

        if best_so_far is None:
            best_so_far = max(population, key=lambda individual: individual.fitness)
        return best_so_far, snapshots, best_fitness_history


def crop_image_to_piece_size(image: Image.Image, piece_size: int) -> Tuple[Image.Image, int, int]:
    """Crop an image to a multiple of ``piece_size`` and return grid dimensions."""

    if piece_size <= 0:
        raise ValueError("piece_size must be positive")
    image = image.convert("RGB")
    width, height = image.size
    columns = width // piece_size
    rows = height // piece_size
    if rows <= 0 or columns <= 0:
        raise ValueError("piece_size is larger than the image dimensions")
    cropped = image.crop((0, 0, columns * piece_size, rows * piece_size))
    return cropped, rows, columns


def save_cropped_image_for_piece_size(image_path: str | Path, output_path: str | Path, piece_size: int) -> Tuple[int, int]:
    image = Image.open(image_path).convert("RGB")
    cropped, rows, columns = crop_image_to_piece_size(image, piece_size)
    cropped.save(output_path)
    return rows, columns


@dataclass
class GameState:
    """Immutable-by-convention state container for Dots and Boxes search."""

    board_status: np.ndarray
    row_status: np.ndarray
    col_status: np.ndarray
    player1_turn: bool

    def clone(self) -> "GameState":
        return GameState(
            board_status=self.board_status.copy(),
            row_status=self.row_status.copy(),
            col_status=self.col_status.copy(),
            player1_turn=self.player1_turn,
        )

    def get_dimensions(self) -> int:
        return int(self.row_status.shape[0])

    def is_gameover(self) -> bool:
        return bool((self.row_status == 1).all() and (self.col_status == 1).all())

    def get_scores(self) -> Tuple[int, int]:
        player_1_score = int(np.count_nonzero(self.board_status == -4))
        player_2_score = int(np.count_nonzero(self.board_status == 4))
        return player_1_score, player_2_score

    def available_moves(self) -> List[Tuple[str, List[int]]]:
        moves: List[Tuple[str, List[int]]] = []
        for column in range(self.row_status.shape[0]):
            for row in range(self.row_status.shape[1]):
                if self.row_status[column, row] == 0:
                    moves.append(("row", [row, column]))

        for column in range(self.col_status.shape[0]):
            for row in range(self.col_status.shape[1]):
                if self.col_status[column, row] == 0:
                    moves.append(("col", [row, column]))
        return moves

    def apply_move(self, move_type: str, logical_position: Sequence[int]) -> bool:
        """Apply a legal move and return whether a box was completed."""

        row = int(logical_position[0])
        column = int(logical_position[1])
        player_modifier = -1 if self.player1_turn else 1
        scored = False
        number_of_dots = self.get_dimensions()

        if move_type == "row":
            if self.row_status[column, row] == 1:
                raise ValueError("row edge is already occupied")
            self.row_status[column, row] = 1
            adjacent_boxes = []
            if column < number_of_dots - 1:
                adjacent_boxes.append((column, row))
            if column >= 1:
                adjacent_boxes.append((column - 1, row))
        elif move_type == "col":
            if self.col_status[column, row] == 1:
                raise ValueError("column edge is already occupied")
            self.col_status[column, row] = 1
            adjacent_boxes = []
            if column < number_of_dots - 1 and row < number_of_dots - 1:
                adjacent_boxes.append((column, row))
            if row >= 1:
                adjacent_boxes.append((column, row - 1))
        else:
            raise ValueError("move_type must be either 'row' or 'col'")

        for box_column, box_row in adjacent_boxes:
            current = abs(self.board_status[box_column, box_row]) + 1
            self.board_status[box_column, box_row] = current * player_modifier
            if current == 4:
                scored = True
        return scored


def make_initial_state(number_of_dots: int, player1_starts: bool = True) -> GameState:
    if number_of_dots < 2:
        raise ValueError("number_of_dots must be at least 2")
    board_status = np.zeros((number_of_dots - 1, number_of_dots - 1), dtype=int)
    row_status = np.zeros((number_of_dots, number_of_dots - 1), dtype=int)
    col_status = np.zeros((number_of_dots - 1, number_of_dots), dtype=int)
    return GameState(board_status, row_status, col_status, player1_starts)


class MinimaxAgent:
    """Dots and Boxes Minimax agent with optional alpha-beta pruning."""

    def __init__(self, isPlayer1: bool = False):
        self.isPlayer1 = isPlayer1
        self.nodes_evaluated = 0

    @staticmethod
    def _evaluate(state: GameState, agentIsPlayer1: bool) -> float:
        if state.is_gameover():
            player_1_score, player_2_score = state.get_scores()
            score_difference = player_1_score - player_2_score
            return float(score_difference if agentIsPlayer1 else -score_difference)

        player_1_score, player_2_score = state.get_scores()
        score_difference = player_1_score - player_2_score
        if not agentIsPlayer1:
            score_difference = -score_difference

        boxes_with_three_edges = int(np.count_nonzero(np.abs(state.board_status) == 3))
        boxes_with_two_edges = int(np.count_nonzero(np.abs(state.board_status) == 2))
        agent_turn = (agentIsPlayer1 and state.player1_turn) or ((not agentIsPlayer1) and (not state.player1_turn))
        initiative_bonus = 0.15 if agent_turn else 0.0

        return float(score_difference - 0.6 * boxes_with_three_edges + 0.2 * boxes_with_two_edges + initiative_bonus)

    @staticmethod
    def _is_maximizing_turn(state: GameState, agentIsPlayer1: bool) -> bool:
        return (agentIsPlayer1 and state.player1_turn) or ((not agentIsPlayer1) and (not state.player1_turn))

    @staticmethod
    def _order_moves(state: GameState, moves: List[Tuple[str, List[int]]]) -> List[Tuple[str, List[int]]]:
        completing_moves: List[Tuple[str, List[int]]] = []
        safe_moves: List[Tuple[str, List[int]]] = []
        risky_moves: List[Tuple[str, List[int]]] = []
        previous_three_edge_boxes = int(np.count_nonzero(np.abs(state.board_status) == 3))

        for move_type, position in moves:
            test_state = state.clone()
            scored = test_state.apply_move(move_type, position)
            if scored:
                completing_moves.append((move_type, position))
                continue
            new_three_edge_boxes = int(np.count_nonzero(np.abs(test_state.board_status) == 3))
            if new_three_edge_boxes > previous_three_edge_boxes:
                risky_moves.append((move_type, position))
            else:
                safe_moves.append((move_type, position))

        return completing_moves + safe_moves + risky_moves

    def choose_move(
        self,
        state: GameState,
        max_depth: Optional[int] = None,
        use_alpha_beta: bool = True,
    ) -> Tuple[Optional[str], Optional[List[int]], float]:
        if max_depth is None:
            max_depth = 3

        self.nodes_evaluated = 0
        moves = state.available_moves()
        if not moves:
            return None, None, self._evaluate(state, self.isPlayer1)

        best_value = -math.inf
        best_move: Tuple[Optional[str], Optional[List[int]]] = (None, None)
        alpha = -math.inf
        beta = math.inf

        for move_type, position in self._order_moves(state, moves):
            next_state = state.clone()
            scored = next_state.apply_move(move_type, position)
            if not scored:
                next_state.player1_turn = not next_state.player1_turn

            value = self._minimax(
                next_state,
                depth=1,
                max_depth=max_depth,
                alpha=alpha,
                beta=beta,
                maximizing=self._is_maximizing_turn(next_state, self.isPlayer1),
                use_alpha_beta=use_alpha_beta,
            )
            if value > best_value:
                best_value = value
                best_move = (move_type, position)
            alpha = max(alpha, best_value)
            if use_alpha_beta and beta <= alpha:
                break

        return best_move[0], best_move[1], float(best_value)

    def _minimax(
        self,
        state: GameState,
        depth: int,
        max_depth: Optional[int],
        alpha: float,
        beta: float,
        maximizing: bool,
        use_alpha_beta: bool = True,
    ) -> float:
        self.nodes_evaluated += 1
        if state.is_gameover() or (max_depth is not None and depth >= max_depth):
            return self._evaluate(state, self.isPlayer1)

        moves = state.available_moves()
        if not moves:
            return self._evaluate(state, self.isPlayer1)

        ordered_moves = self._order_moves(state, moves)
        if maximizing:
            value = -math.inf
            for move_type, position in ordered_moves:
                next_state = state.clone()
                scored = next_state.apply_move(move_type, position)
                if not scored:
                    next_state.player1_turn = not next_state.player1_turn
                value = max(
                    value,
                    self._minimax(
                        next_state,
                        depth + 1,
                        max_depth,
                        alpha,
                        beta,
                        self._is_maximizing_turn(next_state, self.isPlayer1),
                        use_alpha_beta=use_alpha_beta,
                    ),
                )
                alpha = max(alpha, value)
                if use_alpha_beta and beta <= alpha:
                    break
            return float(value)

        value = math.inf
        for move_type, position in ordered_moves:
            next_state = state.clone()
            scored = next_state.apply_move(move_type, position)
            if not scored:
                next_state.player1_turn = not next_state.player1_turn
            value = min(
                value,
                self._minimax(
                    next_state,
                    depth + 1,
                    max_depth,
                    alpha,
                    beta,
                    self._is_maximizing_turn(next_state, self.isPlayer1),
                    use_alpha_beta=use_alpha_beta,
                ),
            )
            beta = min(beta, value)
            if use_alpha_beta and beta <= alpha:
                break
        return float(value)


def play_minimax_vs_random(
    number_of_dots: int = 3,
    max_depth: int = 2,
    ai_is_player1: bool = False,
    use_alpha_beta: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, float | int | str | Tuple[int, int]]:
    """Play one non-GUI game between Minimax and a random opponent."""

    rng = random.Random(seed)
    state = make_initial_state(number_of_dots, player1_starts=True)
    agent = MinimaxAgent(isPlayer1=ai_is_player1)
    total_nodes = 0
    moves_played = 0
    started_at = time.perf_counter()

    while not state.is_gameover():
        ai_turn = (ai_is_player1 and state.player1_turn) or ((not ai_is_player1) and (not state.player1_turn))
        if ai_turn:
            move_type, position, _ = agent.choose_move(state, max_depth=max_depth, use_alpha_beta=use_alpha_beta)
            total_nodes += agent.nodes_evaluated
        else:
            available = state.available_moves()
            move_type, position = rng.choice(available)

        if move_type is None or position is None:
            break
        scored = state.apply_move(move_type, position)
        moves_played += 1
        if not scored:
            state.player1_turn = not state.player1_turn

    elapsed = time.perf_counter() - started_at
    player_1_score, player_2_score = state.get_scores()
    ai_score = player_1_score if ai_is_player1 else player_2_score
    opponent_score = player_2_score if ai_is_player1 else player_1_score
    if ai_score > opponent_score:
        result = "win"
    elif ai_score < opponent_score:
        result = "loss"
    else:
        result = "draw"

    return {
        "result": result,
        "scores": (player_1_score, player_2_score),
        "nodes_evaluated": total_nodes,
        "moves_played": moves_played,
        "elapsed_seconds": elapsed,
    }


def benchmark_minimax(
    number_of_dots: int = 3,
    depths: Iterable[int] = (2, 4),
    repeats: int = 5,
    alpha_beta_options: Iterable[bool] = (False, True),
    seed: int = 42,
) -> List[Dict[str, float | int | str | bool]]:
    """Run a compact reproducible benchmark for Minimax vs a random player."""

    rows: List[Dict[str, float | int | str | bool]] = []
    for depth in depths:
        for use_alpha_beta in alpha_beta_options:
            outcomes = [
                play_minimax_vs_random(
                    number_of_dots=number_of_dots,
                    max_depth=depth,
                    ai_is_player1=False,
                    use_alpha_beta=use_alpha_beta,
                    seed=seed + run_index,
                )
                for run_index in range(repeats)
            ]
            wins = sum(1 for outcome in outcomes if outcome["result"] == "win")
            draws = sum(1 for outcome in outcomes if outcome["result"] == "draw")
            losses = sum(1 for outcome in outcomes if outcome["result"] == "loss")
            rows.append(
                {
                    "number_of_dots": number_of_dots,
                    "depth": depth,
                    "alpha_beta": use_alpha_beta,
                    "repeats": repeats,
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "win_rate": wins / repeats,
                    "avg_time_seconds": float(np.mean([outcome["elapsed_seconds"] for outcome in outcomes])),
                    "avg_nodes_evaluated": float(np.mean([outcome["nodes_evaluated"] for outcome in outcomes])),
                }
            )
    return rows


# heapq is intentionally imported late to keep the public import list tidy.
import heapq  # noqa: E402  pylint: disable=wrong-import-position
