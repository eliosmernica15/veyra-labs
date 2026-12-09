"""Skills / plugins runtime — load reusable skill packs (Claude-style skills)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


@dataclass
class Skill:
    skill_id: str
    name: str
    description: str
    instructions: str
    tools: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    source_path: str | None = None

    def system_fragment(self) -> str:
        tool_line = f"Preferred tools: {', '.join(self.tools)}." if self.tools else ""
        return (
            f"[Skill:{self.skill_id}] {self.name}\n"
            f"{self.description}\n"
            f"{self.instructions.strip()}\n"
            f"{tool_line}"
        ).strip()


class SkillRuntime:
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def __len__(self) -> int:
        return len(self._skills)

    def register(self, skill: Skill) -> None:
        self._skills[skill.skill_id] = skill

    def get(self, skill_id: str) -> Skill | None:
        return self._skills.get(skill_id)

    def list(self) -> list[Skill]:
        return list(self._skills.values())

    def load_markdown(self, path: Path) -> Skill:
        text = path.read_text(encoding="utf-8")
        meta: dict[str, Any] = {}
        body = text
        match = FRONTMATTER_RE.match(text)
        if match:
            for line in match.group(1).splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip().strip("\"'")
            body = match.group(2)
        skill_id = meta.get("id") or path.stem
        tools = [t.strip() for t in meta.get("tools", "").split(",") if t.strip()]
        tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
        skill = Skill(
            skill_id=skill_id,
            name=meta.get("name", path.stem),
            description=meta.get("description", ""),
            instructions=body.strip(),
            tools=tools,
            tags=tags,
            source_path=str(path),
        )
        self.register(skill)
        return skill

    def load_json(self, path: Path) -> Skill:
        data = json.loads(path.read_text(encoding="utf-8"))
        skill = Skill(
            skill_id=data["id"],
            name=data.get("name", data["id"]),
            description=data.get("description", ""),
            instructions=data.get("instructions", ""),
            tools=list(data.get("tools", [])),
            tags=list(data.get("tags", [])),
            source_path=str(path),
        )
        self.register(skill)
        return skill

    def load_directory(self, root: Path) -> int:
        count = 0
        for path in sorted(root.glob("**/*")):
            if path.suffix == ".md":
                self.load_markdown(path)
                count += 1
            elif path.suffix == ".json":
                self.load_json(path)
                count += 1
        return count

    def match(self, query: str, *, top_k: int = 3) -> list[Skill]:
        q = query.casefold()
        scored: list[tuple[int, Skill]] = []
        for skill in self._skills.values():
            hay = f"{skill.name} {skill.description} {' '.join(skill.tags)}".casefold()
            score = sum(1 for token in q.split() if token in hay)
            if score:
                scored.append((score, skill))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [skill for _, skill in scored[:top_k]]

    def compose_prompt(self, query: str, base_prompt: str, *, top_k: int = 2) -> str:
        matched = self.match(query, top_k=top_k)
        if not matched:
            return base_prompt
        block = "\n\n".join(skill.system_fragment() for skill in matched)
        return f"{block}\n\n{base_prompt}"
