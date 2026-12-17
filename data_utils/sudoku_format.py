"""Shared s-flm/PUMA 180-token Sudoku serialization."""
import numpy as np

GRID_CELLS = 81
PACKED_LENGTH = 180
ROW_SEPARATOR_ID = 10
BOS_ID = 11


def pack_boards(puzzle, solution):
    """Return uint8 input_ids and answer-only attention_mask arrays."""
    puzzle, solution = np.asarray(puzzle), np.asarray(solution)
    if puzzle.ndim != 2 or puzzle.shape[1] != GRID_CELLS or solution.shape != puzzle.shape:
        raise ValueError('Expected matching (N,81) puzzle and solution arrays')
    packed = np.full((len(puzzle), PACKED_LENGTH), ROW_SEPARATOR_ID, dtype=np.uint8)
    packed[:, 0] = BOS_ID
    packed[:, 90] = BOS_ID
    cell_offsets = np.arange(GRID_CELLS) + np.arange(GRID_CELLS) // 9
    packed[:, 1 + cell_offsets] = puzzle
    packed[:, 91 + cell_offsets] = solution
    attention = np.zeros_like(packed)
    attention[:, 91:] = 1
    return {'input_ids': packed, 'attention_mask': attention}
