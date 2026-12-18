"""Reserved inference budget contract, independent of the SFT loss definition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceBudget:
    max_nfe: int | None = None
    max_optical_updates: int | None = None
    max_cg_iterations: int | None = None

    def __post_init__(self):
        for name in ("max_nfe", "max_optical_updates", "max_cg_iterations"):
            value = getattr(self, name)
            minimum = 1 if name == "max_nfe" else 0
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"{name} must be None or an integer >= {minimum}")
