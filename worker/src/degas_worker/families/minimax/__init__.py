"""MiniMax-H3-Image: the runner, the tabulated transformer it loads, and the script that made
Degas's int8 folder from MiniMax's bf16 release."""

from degas_worker.families.minimax.runner import MiniMaxRunner

__all__ = ["MiniMaxRunner"]
