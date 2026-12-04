"""Persistent library of LLM-composed tools.

Each tool is a plain Python function whose body only calls primitives and
other library tools. Tools are stored one per file under `tool_library/` so
they're easy to read, diff, hand-edit, or delete, and they are re-used across
prompts: once the LLM writes `open_container`, later prompts can call it.
"""
from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ComposedTool:
    name: str
    code: str          # full `def name(...): ...` source
    description: str   # one-line summary shown to the LLM
    created_for: str   # prompt that produced it

    def signature_and_doc(self) -> str:
        """Header + docstring only (bodies are not shown to the LLM, to save context)."""
        fn = ast.parse(self.code).body[0]
        assert isinstance(fn, ast.FunctionDef)
        header = self.code.splitlines()[0]
        doc = ast.get_docstring(fn) or self.description
        return f"{header}\n    \"\"\"{doc}\"\"\""


class ToolLibrary:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tools: dict[str, ComposedTool] = {}
        for meta in sorted(self.root.glob("*.json")):
            d = json.loads(meta.read_text())
            d["code"] = (self.root / f"{d['name']}.py").read_text()
            self.tools[d["name"]] = ComposedTool(**d)

    def describe(self) -> str:
        if not self.tools:
            return "(none yet)"
        return "\n\n".join(t.signature_and_doc() for t in self.tools.values())

    def add(self, tool: ComposedTool) -> None:
        self.tools[tool.name] = tool
        (self.root / f"{tool.name}.py").write_text(tool.code.rstrip() + "\n")
        meta = {k: v for k, v in asdict(tool).items() if k != "code"}
        (self.root / f"{tool.name}.json").write_text(json.dumps(meta, indent=2))

    def remove(self, name: str) -> None:
        self.tools.pop(name, None)
        for ext in (".py", ".json"):
            (self.root / f"{name}{ext}").unlink(missing_ok=True)
