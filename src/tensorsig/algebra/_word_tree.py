"""Parent maps for multiplication on finite sets of tensor words."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import Tensor

from tensorsig.tensor_ops.series import _word_mult_restricted_exp


@dataclass(frozen=True, eq=False)
class WordTree:
    """One edge per nonempty word in a prefix- or suffix-closed basis.

    State zero is the empty word. The remaining states are ordered by degree,
    so every parent precedes its children. Left multiplication removes the
    first letter to find the parent, right multiplication removes the last.
    """

    parents: Tensor
    letters: Tensor
    stage_sizes: tuple[int, ...]

    @classmethod
    def compile(
        cls, positions: dict[tuple[int, ...], int], *, left: bool = False
    ) -> WordTree:
        parents, letters = [], []
        for word, index in positions.items():
            if not word:
                continue
            parent = positions[word[1:] if left else word[:-1]]
            if index != len(parents) + 1 or parent >= index:
                raise ValueError("Each word must follow its parent in state order.")
            parents.append(parent)
            letters.append(word[0] if left else word[-1])

        # Work backwards from the output. Each preceding Horner stage only
        # needs the initial interval through the largest referenced parent.
        largest = tuple(accumulate(parents, max))
        sizes = []
        end = len(parents)
        while end:
            sizes.append(end)
            end = largest[end - 1]
        return cls(
            torch.tensor(parents, dtype=torch.long),
            torch.tensor(letters, dtype=torch.long),
            tuple(reversed(sizes)),
        )

    def to(self, device: torch.device) -> WordTree:
        return WordTree(
            self.parents.to(device), self.letters.to(device), self.stage_sizes
        )

    def multiply(self, state: Tensor, segment: Tensor) -> Tensor:
        """Apply the indexed exponential product in the compiled orientation."""
        return _word_mult_restricted_exp(
            state, segment, self.parents, self.letters, self.stage_sizes
        )
