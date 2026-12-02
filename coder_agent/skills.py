"""Lightweight workspace instructions, rules, and lazy SKILL.md loader."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SkillSummary:
    """Metadata and lazy body reference for a workspace skill."""

    name: str
    description: str
    rel_path: str
    triggers: tuple[str, ...] = ()
    body_preview: str = ""


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter (name, description, triggers) using stdlib only."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text

    end_idx = -1
    for idx in range(1, min(len(lines), 40)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx == -1:
        return {}, raw_text

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip().strip("'\"")
        if key:
            meta[key] = val

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _tokenize_terms(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", text or "")}


class SkillLoader:
    """Discovers workspace guidelines (SIDEWINDER.md, rules/*.md) and lazy SKILL.md definitions."""

    def __init__(
        self,
        project_dir: str | Path,
        max_instruction_chars: int = 3500,
        max_skill_body_chars: int = 1800,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.max_instruction_chars = max_instruction_chars
        self.max_skill_body_chars = max_skill_body_chars

    def load_workspace_instructions(self) -> str:
        """Load compact repo guidelines from SIDEWINDER.md, AGENTS.md, and .coder-agent/rules/*.md."""
        sections: list[str] = []
        used_chars = 0

        candidates: list[Path] = []
        for top_name in ("SIDEWINDER.md", "AGENTS.md"):
            p = self.project_dir / top_name
            if p.is_file():
                candidates.append(p)

        rules_dir = self.project_dir / ".coder-agent" / "rules"
        if rules_dir.is_dir():
            candidates.extend(sorted(rules_dir.glob("*.md")))

        for fpath in candidates:
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                continue
            if not content:
                continue
            rel = fpath.relative_to(self.project_dir).as_posix()
            remaining = self.max_instruction_chars - used_chars
            if remaining <= 120:
                break
            if len(content) > remaining:
                content = content[: remaining - 40].rstrip() + "\n... [truncated]"
            block = f"### `{rel}`\n{content}"
            sections.append(block)
            used_chars += len(block)

        if not sections:
            return ""
        return "## Workspace Rules & Instructions:\n" + "\n\n".join(sections)

    def discover_skills(self) -> list[SkillSummary]:
        """Scan .coder-agent/skills/*/SKILL.md and return metadata summaries."""
        skills_root = self.project_dir / ".coder-agent" / "skills"
        if not skills_root.is_dir():
            return []

        summaries: list[SkillSummary] = []
        for skill_md in sorted(skills_root.glob("*/SKILL.md")):
            if not skill_md.is_file():
                continue
            try:
                raw = skill_md.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            meta, body = _parse_frontmatter(raw)
            skill_name = meta.get("name") or skill_md.parent.name
            desc = meta.get("description") or (
                body.splitlines()[0][:140] if body else f"Skill instructions in {skill_md.parent.name}"
            )
            raw_triggers = meta.get("triggers", "")
            triggers = tuple(
                t.strip().lower() for t in re.split(r"[,;\s]+", raw_triggers) if len(t.strip()) >= 2
            )
            rel = skill_md.relative_to(self.project_dir).as_posix()
            trimmed_body = (
                body[: self.max_skill_body_chars].rstrip() + "\n... [truncated]"
                if len(body) > self.max_skill_body_chars
                else body
            )
            summaries.append(
                SkillSummary(
                    name=skill_name,
                    description=desc,
                    rel_path=rel,
                    triggers=triggers,
                    body_preview=trimmed_body,
                )
            )
        return summaries

    def render_context(self, requirement: str = "", max_matched_skills: int = 2) -> str:
        """Render repository guidelines and lazy skill index (expanding only matching skills)."""
        parts: list[str] = []

        rules_block = self.load_workspace_instructions()
        if rules_block:
            parts.append(rules_block)

        skills = self.discover_skills()
        if skills:
            req_terms = _tokenize_terms(requirement)
            matched: list[SkillSummary] = []
            index_lines = [
                "## Available Workspace Skills (read_file SKILL.md for full instructions when needed):"
            ]
            for sk in skills:
                index_lines.append(f"- **{sk.name}** (`{sk.rel_path}`): {sk.description}")
                if not req_terms:
                    continue
                skill_terms = _tokenize_terms(f"{sk.name} {sk.description}") | set(sk.triggers)
                # Activate full skill body lazily only on clear keyword overlap or direct name mention
                name_hit = sk.name.lower() in (requirement or "").lower()
                overlap = req_terms & skill_terms
                if name_hit or len(overlap) >= 2 or (sk.triggers and bool(req_terms & set(sk.triggers))):
                    matched.append(sk)

            parts.append("\n".join(index_lines))

            if matched:
                active_lines = ["## Activated Skill Instructions (Matched Requirement):"]
                for sk in matched[:max_matched_skills]:
                    if sk.body_preview:
                        active_lines.append(f"### Skill: {sk.name}\n{sk.body_preview}")
                if len(active_lines) > 1:
                    parts.append("\n\n".join(active_lines))

        return "\n\n".join(parts)
