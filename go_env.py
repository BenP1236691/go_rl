"""
Gymnasium environment for the board game Go.

Observation:
    A dict with:
      "board"         : (N, N) int8 array  — 0=empty, 1=black, 2=white
      "current_player": int8               — 1=black, 2=white
      "ko_point"      : (2,) int8 array   — (-1,-1) when no ko, else (row, col)

Action space:
    Discrete(N*N + 1)
      0 .. N*N-1  → place stone at (action // N, action % N)
      N*N         → pass

Rewards:
    Every step (legal, non-terminal moves):
        territory_reward_weight × Δ(black_score − white_score)

    Terminal step (two consecutive passes):
        score_mode="winner" → +1 / -1 / 0 (from Black's perspective)
        score_mode="raw"    → black_score − white_score

    "score_diff" is always included in info so agents can observe it
    without relying on the reward signal.

    Illegal moves return reward=-1.0 with info["illegal"] set; the
    board and current player are unchanged.

Rules:
    • Chinese scoring (stones + territory + komi).
    • Simple ko (no super-ko).
    • Suicide is illegal (self-capture not allowed).
    • Game ends after two consecutive passes.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


EMPTY = 0
BLACK = 1
WHITE = 2
OPPONENT = {BLACK: WHITE, WHITE: BLACK}


class GoEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(
        self,
        board_size: int = 9,
        komi: float = 6.5,
        render_mode: Optional[str] = None,
        score_mode: str = "winner",              # "winner" | "raw"
        territory_reward_weight: float = 0.0,
    ):
        """
        Parameters
        ----------
        board_size : int
            Side length of the board (common: 9, 13, 19).
        komi : float
            Compensation given to White for going second.
        render_mode : str | None
            "human" prints to stdout; "ansi" returns a string.
        score_mode : str
            "winner" → terminal reward is +1 / -1 / 0 (draw) for Black.
            "raw"    → terminal reward is (black_score - white_score).
        territory_reward_weight : float
            Scale factor for the per-step territory shaping reward.
            Each step reward = territory_reward_weight × Δ(black − white score).
            0.0 (default) disables shaping; the only reward is at terminal.
            Typical small values: 0.01 – 0.1.
        """
        super().__init__()
        assert board_size >= 2, "board_size must be >= 2"
        assert score_mode in ("winner", "raw"), "score_mode must be 'winner' or 'raw'"

        self.N = board_size
        self.komi = komi
        self.render_mode = render_mode
        self.score_mode = score_mode
        self.territory_reward_weight = territory_reward_weight

        # ── spaces ──────────────────────────────────────────────────────────
        self.action_space = spaces.Discrete(self.N * self.N + 1)
        self.observation_space = spaces.Dict(
            {
                "board": spaces.Box(
                    low=0, high=2, shape=(self.N, self.N), dtype=np.int8
                ),
                "current_player": spaces.Discrete(3, start=1),   # 1 or 2
                "ko_point": spaces.Box(
                    low=-1, high=self.N - 1, shape=(2,), dtype=np.int8
                ),
            }
        )

        # state (initialised in reset)
        self.board: np.ndarray = np.zeros((self.N, self.N), dtype=np.int8)
        self.current_player: int = BLACK
        self.ko_point: Optional[tuple[int, int]] = None  # (row, col) or None
        self.consecutive_passes: int = 0
        self.done: bool = False
        self._prev_score_diff: float = 0.0

    # ── public API ──────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self.board = np.zeros((self.N, self.N), dtype=np.int8)
        self.current_player = BLACK
        self.ko_point = None
        self.consecutive_passes = 0
        self.done = False
        self._prev_score_diff = self._score_diff()
        return self._obs(), {"score_diff": self._prev_score_diff}

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        if self.done:
            raise RuntimeError("Episode is over; call reset() first.")

        N = self.N
        pass_action = N * N
        terminated = False
        reward = 0.0
        info: dict = {}

        if action == pass_action:
            self.consecutive_passes += 1
            self.ko_point = None
            if self.consecutive_passes >= 2:
                terminated = True
                reward = self._final_reward()
                info["scores"] = self._chinese_scores()
        else:
            row, col = divmod(action, N)
            legal, reason = self._is_legal(row, col, self.current_player)
            if not legal:
                # Illegal move → large negative reward, episode continues
                reward = -1.0
                info["illegal"] = reason
                info["score_diff"] = self._prev_score_diff
                return self._obs(), reward, False, False, info

            self.consecutive_passes = 0
            self._place_stone(row, col, self.current_player)

            # ── territory shaping reward ──────────────────────────────────
            if self.territory_reward_weight != 0.0:
                new_diff = self._score_diff()
                reward += self.territory_reward_weight * (new_diff - self._prev_score_diff)
                self._prev_score_diff = new_diff

        info["score_diff"] = self._score_diff()
        self.current_player = OPPONENT[self.current_player]
        self.done = terminated
        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, False, info

    def render(self) -> Optional[str]:
        board_str = self._render_str()
        if self.render_mode == "human":
            print(board_str)
            return None
        return board_str

    def action_masks(self) -> np.ndarray:
        """
        Boolean mask of shape (N*N + 1,).
        True  → action is legal for the current player.
        Always includes the pass action.
        """
        mask = np.zeros(self.N * self.N + 1, dtype=bool)
        mask[-1] = True  # pass is always legal
        for r in range(self.N):
            for c in range(self.N):
                legal, _ = self._is_legal(r, c, self.current_player)
                if legal:
                    mask[r * self.N + c] = True
        return mask

    # ── internals ───────────────────────────────────────────────────────────

    def _obs(self) -> dict:
        ko = np.array(self.ko_point if self.ko_point else (-1, -1), dtype=np.int8)
        return {
            "board": self.board.copy(),
            "current_player": np.int64(self.current_player),
            "ko_point": ko,
        }

    # ── legality ────────────────────────────────────────────────────────────

    def _is_legal(self, row: int, col: int, player: int) -> tuple[bool, str]:
        if not (0 <= row < self.N and 0 <= col < self.N):
            return False, "out of bounds"
        if self.board[row, col] != EMPTY:
            return False, "occupied"
        if self.ko_point == (row, col):
            return False, "ko"
        # Check suicide: simulate placement
        board_copy = self.board.copy()
        board_copy[row, col] = player
        captures = _find_captures(board_copy, OPPONENT[player])
        for r, c in captures:
            board_copy[r, c] = EMPTY
        group = _flood_fill(board_copy, row, col)
        if _count_liberties(board_copy, group) == 0:
            return False, "suicide"
        return True, ""

    # ── placement & capture ─────────────────────────────────────────────────

    def _place_stone(self, row: int, col: int, player: int) -> None:
        self.board[row, col] = player
        opponent = OPPONENT[player]
        captured = _find_captures(self.board, opponent)
        for r, c in captured:
            self.board[r, c] = EMPTY

        # Ko detection: exactly one stone captured and the played group has
        # exactly one stone with exactly one liberty → potential ko point.
        if len(captured) == 1:
            placed_group = _flood_fill(self.board, row, col)
            if len(placed_group) == 1 and _count_liberties(self.board, placed_group) == 1:
                self.ko_point = captured[0]
                return
        self.ko_point = None

    # ── scoring ─────────────────────────────────────────────────────────────

    def _score_diff(self) -> float:
        """Black score − White score (komi included). Positive favours Black."""
        s = self._chinese_scores()
        return s["black"] - s["white"]

    def _chinese_scores(self) -> dict[str, float]:
        """Chinese rules: count live stones + surrounded empty intersections."""
        black_stones = int(np.sum(self.board == BLACK))
        white_stones = int(np.sum(self.board == WHITE))
        black_territory, white_territory = self._count_territory()
        black_score = black_stones + black_territory
        white_score = white_stones + white_territory + self.komi
        return {"black": black_score, "white": white_score, "komi": self.komi}

    def _count_territory(self) -> tuple[int, int]:
        """
        Flood-fill empty regions; territory belongs to a player only if
        the region is bordered exclusively by that player's stones.
        """
        visited = np.zeros((self.N, self.N), dtype=bool)
        black_territory = 0
        white_territory = 0

        for r in range(self.N):
            for c in range(self.N):
                if self.board[r, c] == EMPTY and not visited[r, c]:
                    region, borders = _empty_region(self.board, r, c, self.N)
                    for pr, pc in region:
                        visited[pr, pc] = True
                    if borders == {BLACK}:
                        black_territory += len(region)
                    elif borders == {WHITE}:
                        white_territory += len(region)
                    # contested → neither player gets it
        return black_territory, white_territory

    def _final_reward(self) -> float:
        scores = self._chinese_scores()
        diff = scores["black"] - scores["white"]
        if self.score_mode == "winner":
            if diff > 0:
                return 1.0
            elif diff < 0:
                return -1.0
            return 0.0
        return float(diff)

    # ── rendering ───────────────────────────────────────────────────────────

    def _render_str(self) -> str:
        STONE = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        col_labels = "ABCDEFGHJKLMNOPQRST"  # standard Go column labels (no I)
        N = self.N
        lines = []
        header = "   " + " ".join(col_labels[:N])
        lines.append(header)
        for r in range(N):
            row_label = f"{N - r:2d}"
            row_str = " ".join(STONE[self.board[r, c]] for c in range(N))
            lines.append(f"{row_label} {row_str}")
        cp = "Black" if self.current_player == BLACK else "White"
        ko_str = str(self.ko_point) if self.ko_point else "None"
        lines.append(f"To play: {cp}   Ko: {ko_str}   Passes: {self.consecutive_passes}")
        return "\n".join(lines)


# ── standalone board utilities (module-level for speed) ─────────────────────

def _neighbors(row: int, col: int, N: int) -> list[tuple[int, int]]:
    result = []
    if row > 0:
        result.append((row - 1, col))
    if row < N - 1:
        result.append((row + 1, col))
    if col > 0:
        result.append((row, col - 1))
    if col < N - 1:
        result.append((row, col + 1))
    return result


def _flood_fill(board: np.ndarray, row: int, col: int) -> list[tuple[int, int]]:
    """Return all stones in the group containing (row, col)."""
    N = board.shape[0]
    color = board[row, col]
    visited: set[tuple[int, int]] = set()
    stack = [(row, col)]
    while stack:
        r, c = stack.pop()
        if (r, c) in visited:
            continue
        visited.add((r, c))
        for nr, nc in _neighbors(r, c, N):
            if (nr, nc) not in visited and board[nr, nc] == color:
                stack.append((nr, nc))
    return list(visited)


def _count_liberties(board: np.ndarray, group: list[tuple[int, int]]) -> int:
    N = board.shape[0]
    liberties: set[tuple[int, int]] = set()
    for r, c in group:
        for nr, nc in _neighbors(r, c, N):
            if board[nr, nc] == EMPTY:
                liberties.add((nr, nc))
    return len(liberties)


def _find_captures(board: np.ndarray, opponent: int) -> list[tuple[int, int]]:
    """
    Return all stones of `opponent` that have zero liberties.
    Operates on the board as-is (caller already placed the new stone).
    """
    N = board.shape[0]
    visited: set[tuple[int, int]] = set()
    captured: list[tuple[int, int]] = []

    for r in range(N):
        for c in range(N):
            if board[r, c] == opponent and (r, c) not in visited:
                group = _flood_fill(board, r, c)
                for stone in group:
                    visited.add(stone)
                if _count_liberties(board, group) == 0:
                    captured.extend(group)
    return captured


def _empty_region(
    board: np.ndarray, start_r: int, start_c: int, N: int
) -> tuple[list[tuple[int, int]], set[int]]:
    """
    Flood-fill an empty region starting from (start_r, start_c).
    Returns (region_cells, border_colors).
    """
    visited: set[tuple[int, int]] = set()
    borders: set[int] = set()
    stack = [(start_r, start_c)]
    while stack:
        r, c = stack.pop()
        if (r, c) in visited:
            continue
        visited.add((r, c))
        for nr, nc in _neighbors(r, c, N):
            cell = board[nr, nc]
            if cell == EMPTY and (nr, nc) not in visited:
                stack.append((nr, nc))
            elif cell != EMPTY:
                borders.add(int(cell))
    return list(visited), borders
