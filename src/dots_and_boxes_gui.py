"""Optional Tkinter GUI for Dots and Boxes.

The GUI is intentionally isolated from the notebook and the core algorithms so
that automated tests and notebook execution do not open a window. Run this file
manually from a graphical Python environment to play against the Minimax agent.
"""

from __future__ import annotations

from tkinter import Canvas, Tk
from typing import List, Tuple

import numpy as np

try:  # Package import when used as ``python -m src.dots_and_boxes_gui``.
    from .ai_ca2 import GameState, MinimaxAgent
except ImportError:  # Direct script execution fallback.
    from ai_ca2 import GameState, MinimaxAgent  # type: ignore


MAX_AI_DEPTH = 2
size_of_board = 600
number_of_dots = int(size_of_board / 100)
symbol_size = (size_of_board / 3 - size_of_board / 8) / 2
symbol_thickness = 50
dot_color = "#303030"
player1_color = "#0492CF"
player1_color_light = "#67B0CF"
player2_color = "#EE4035"
player2_color_light = "#EE7E77"
text_color = "#303030"
dot_width = 0.25 * size_of_board / number_of_dots
edge_width = 0.1 * size_of_board / number_of_dots
distance_between_dots = size_of_board / number_of_dots


class DotsAndBoxesGUI:
    """Tkinter interface for playing Dots and Boxes against Minimax."""

    def __init__(self, ai_mode: bool = True, ai_max_depth: int = MAX_AI_DEPTH):
        self.window = Tk()
        self.window.title("Dots and Boxes")
        self.canvas = Canvas(self.window, width=size_of_board, height=size_of_board)
        self.canvas.pack()
        self.window.bind("<Button-1>", self.click)

        self.ai_mode = ai_mode
        self.ai_max_depth = ai_max_depth
        self.ai_agent = MinimaxAgent(isPlayer1=False)
        self.play_again()

    def play_again(self) -> None:
        self.refresh_board()
        self.board_status = np.zeros(shape=(number_of_dots - 1, number_of_dots - 1), dtype=int)
        self.row_status = np.zeros(shape=(number_of_dots, number_of_dots - 1), dtype=int)
        self.col_status = np.zeros(shape=(number_of_dots - 1, number_of_dots), dtype=int)
        self.player1_turn = True
        self.pointsScored = False
        self.reset_board = False
        self.turntext_handle: List[int] = []
        self.already_marked_boxes: List[List[int]] = []
        self.ai_agent.isPlayer1 = False
        self.display_turn_text()
        self.ai_move_if_needed()

    def mainloop(self) -> None:
        self.window.mainloop()

    def is_grid_occupied(self, logical_position: List[int], edge_type: str) -> bool:
        row = logical_position[0]
        column = logical_position[1]
        if edge_type == "row" and self.row_status[column][row] == 0:
            return False
        if edge_type == "col" and self.col_status[column][row] == 0:
            return False
        return True

    @staticmethod
    def convert_grid_to_logical_position(grid_position: Tuple[int, int]):
        grid_position_array = np.array(grid_position)
        position = (grid_position_array - distance_between_dots / 4) // (distance_between_dots / 2)

        edge_type = False
        logical_position: List[int] = []
        if position[1] % 2 == 0 and (position[0] - 1) % 2 == 0:
            row = int((position[0] - 1) // 2)
            column = int(position[1] // 2)
            logical_position = [row, column]
            edge_type = "row"
        elif position[0] % 2 == 0 and (position[1] - 1) % 2 == 0:
            column = int((position[1] - 1) // 2)
            row = int(position[0] // 2)
            logical_position = [row, column]
            edge_type = "col"

        return logical_position, edge_type

    def pointScored(self) -> None:  # Preserve original assignment API name.
        self.pointsScored = True

    def mark_box(self) -> None:
        boxes = np.argwhere(self.board_status == -4)
        for box in boxes:
            if tuple(box) not in [tuple(marked_box) for marked_box in self.already_marked_boxes]:
                self.already_marked_boxes.append(list(box))
                self.shade_box(box, player1_color_light)

        boxes = np.argwhere(self.board_status == 4)
        for box in boxes:
            if tuple(box) not in [tuple(marked_box) for marked_box in self.already_marked_boxes]:
                self.already_marked_boxes.append(list(box))
                self.shade_box(box, player2_color_light)

    def get_game_state_from_gui(self) -> GameState:
        return GameState(
            board_status=self.board_status.copy(),
            row_status=self.row_status.copy(),
            col_status=self.col_status.copy(),
            player1_turn=self.player1_turn,
        )

    def is_ai_turn(self) -> bool:
        return (not self.ai_agent.isPlayer1 and not self.player1_turn) or (
            self.ai_agent.isPlayer1 and self.player1_turn
        )

    def ai_move_if_needed(self) -> None:
        if self.reset_board or not self.ai_mode or not self.is_ai_turn():
            return

        while True:
            if self.is_gameover():
                break

            state = self.get_game_state_from_gui()
            move_type, position, _ = self.ai_agent.choose_move(state, max_depth=self.ai_max_depth)
            if move_type is None or position is None:
                break

            self.update_board(move_type, position)
            self.make_edge(move_type, position)
            self.mark_box()
            self.refresh_board()

            if not self.pointsScored:
                self.player1_turn = not self.player1_turn
            self.pointsScored = False

            if self.is_gameover():
                self.display_gameover()
                break
            if not self.is_ai_turn():
                self.display_turn_text()
                break

    def update_board(self, edge_type: str, logical_position: List[int]) -> None:
        row = logical_position[0]
        column = logical_position[1]
        player_modifier = -1 if self.player1_turn else 1

        if edge_type == "row":
            self.row_status[column][row] = 1
            adjacent_boxes = []
            if column < (number_of_dots - 1):
                adjacent_boxes.append((column, row))
            if column >= 1:
                adjacent_boxes.append((column - 1, row))
        elif edge_type == "col":
            self.col_status[column][row] = 1
            adjacent_boxes = []
            if column < (number_of_dots - 1) and row < (number_of_dots - 1):
                adjacent_boxes.append((column, row))
            if row >= 1:
                adjacent_boxes.append((column, row - 1))
        else:
            return

        for box_column, box_row in adjacent_boxes:
            value = abs(self.board_status[box_column][box_row]) + 1
            self.board_status[box_column][box_row] = value * player_modifier
            if value == 4:
                self.pointScored()

    def is_gameover(self) -> bool:
        return bool((self.row_status == 1).all() and (self.col_status == 1).all())

    def make_edge(self, edge_type: str, logical_position: List[int]) -> None:
        if edge_type == "row":
            start_x = distance_between_dots / 2 + logical_position[0] * distance_between_dots
            end_x = start_x + distance_between_dots
            start_y = distance_between_dots / 2 + logical_position[1] * distance_between_dots
            end_y = start_y
        elif edge_type == "col":
            start_y = distance_between_dots / 2 + logical_position[1] * distance_between_dots
            end_y = start_y + distance_between_dots
            start_x = distance_between_dots / 2 + logical_position[0] * distance_between_dots
            end_x = start_x
        else:
            return

        color = player1_color if self.player1_turn else player2_color
        self.canvas.create_line(start_x, start_y, end_x, end_y, fill=color, width=edge_width)

    def display_gameover(self) -> None:
        player1_score = len(np.argwhere(self.board_status == -4))
        player2_score = len(np.argwhere(self.board_status == 4))

        if player1_score > player2_score:
            text = "Winner:\nPlayer 1 \n"
            color = player1_color
        elif player2_score > player1_score:
            text = "Winner:\nPlayer 2 \n"
            color = player2_color
        else:
            text = "It's a tie"
            color = "gray"

        self.canvas.delete("all")
        self.canvas.create_text(size_of_board / 2, size_of_board / 3, font="cmr 60 bold", fill=color, text=text)
        self.canvas.create_text(
            size_of_board / 2,
            5 * size_of_board / 8,
            font="cmr 40 bold",
            fill=text_color,
            text="Scores \n",
        )
        score_text = f"Player 1 : {player1_score}\nPlayer 2 : {player2_score}\n"
        self.canvas.create_text(size_of_board / 2, 3 * size_of_board / 4, font="cmr 30 bold", fill=text_color, text=score_text)
        self.canvas.create_text(
            size_of_board / 2,
            15 * size_of_board / 16,
            font="cmr 20 bold",
            fill="gray",
            text="Click to play again \n",
        )
        self.reset_board = True

    def refresh_board(self) -> None:
        for i in range(number_of_dots):
            x = i * distance_between_dots + distance_between_dots / 2
            self.canvas.create_line(
                x,
                distance_between_dots / 2,
                x,
                size_of_board - distance_between_dots / 2,
                fill="gray",
                dash=(2, 2),
            )
            self.canvas.create_line(
                distance_between_dots / 2,
                x,
                size_of_board - distance_between_dots / 2,
                x,
                fill="gray",
                dash=(2, 2),
            )

        for i in range(number_of_dots):
            for j in range(number_of_dots):
                start_x = i * distance_between_dots + distance_between_dots / 2
                end_x = j * distance_between_dots + distance_between_dots / 2
                self.canvas.create_oval(
                    start_x - dot_width / 2,
                    end_x - dot_width / 2,
                    start_x + dot_width / 2,
                    end_x + dot_width / 2,
                    fill=dot_color,
                    outline=dot_color,
                )

    def display_turn_text(self) -> None:
        text = "Next turn: "
        if self.player1_turn:
            text += "Player1"
            color = player1_color
        else:
            text += "Player2"
            color = player2_color

        self.canvas.delete(self.turntext_handle)
        self.turntext_handle = self.canvas.create_text(
            size_of_board - 5 * len(text),
            size_of_board - distance_between_dots / 8,
            font="cmr 15 bold",
            text=text,
            fill=color,
        )

    def shade_box(self, box, color: str) -> None:
        start_x = distance_between_dots / 2 + box[1] * distance_between_dots + edge_width / 2
        start_y = distance_between_dots / 2 + box[0] * distance_between_dots + edge_width / 2
        end_x = start_x + distance_between_dots - edge_width
        end_y = start_y + distance_between_dots - edge_width
        self.canvas.create_rectangle(start_x, start_y, end_x, end_y, fill=color, outline="")

    def click(self, event) -> None:
        if not self.reset_board:
            grid_position = (event.x, event.y)
            logical_position, valid_input = self.convert_grid_to_logical_position(grid_position)
            if valid_input and not self.is_grid_occupied(logical_position, valid_input):
                self.update_board(valid_input, logical_position)
                self.make_edge(valid_input, logical_position)
                self.mark_box()
                self.refresh_board()

                if not self.pointsScored:
                    self.player1_turn = not self.player1_turn
                self.pointsScored = False

                if self.is_gameover():
                    self.display_gameover()
                else:
                    self.display_turn_text()
                    if self.ai_mode:
                        self.window.after(100, self.ai_move_if_needed)
        else:
            self.canvas.delete("all")
            self.play_again()
            self.reset_board = False


Dots_and_Boxes = DotsAndBoxesGUI  # Backward-compatible assignment class name.


if __name__ == "__main__":
    DotsAndBoxesGUI().mainloop()
