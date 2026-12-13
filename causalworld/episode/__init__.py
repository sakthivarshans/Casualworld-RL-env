"""Episode engine, question generator and scoring (SPEC.md sections 4-7).

Wire schemas live in causalworld.episode.schemas. Engine is implemented in Parts 5-6.
Must not import causalworld.server, causalworld.mcp or any model SDK.
"""
from causalworld.episode.engine import CausalWorldEnv
__all__ = ['CausalWorldEnv']
