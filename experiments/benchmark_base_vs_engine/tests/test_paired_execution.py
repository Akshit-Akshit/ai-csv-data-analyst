"""Unit tests for Base Qwen isolation via AST import inspection."""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runners import run_base_qwen


def test_base_qwen_has_no_engine_imports() -> None:
    tree = ast.parse(inspect.getsource(run_base_qwen))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("ai_csv_data_analyst")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("ai_csv_data_analyst")
