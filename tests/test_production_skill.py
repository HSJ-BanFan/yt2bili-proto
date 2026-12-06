"""Offline checks for the portable production Skill's executable contract."""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

import pytest

from yt2bili_proto import cli


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "yt2bili-produce" / "SKILL.md"
REPAIR = SKILL.parent / "references" / "quality-repair.md"


class ParsedCommand(BaseException):
    """Stop after the real parser, before any production side effects."""

    def __init__(self, arguments: argparse.Namespace):
        self.arguments = arguments


def documented_commands(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8")
    commands = []
    for block in re.findall(r"```(?:bash|sh)\n(.*?)```", text, re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            if line.strip().startswith("yt2bili-proto "):
                commands.append(shlex.split(line.strip())[1:])
    return commands


def test_production_skill_is_model_discoverable():
    text = SKILL.read_text(encoding="utf-8")
    frontmatter = text.split("---", 2)[1]
    assert "name: yt2bili-produce" in frontmatter
    assert re.search(r"^description:\s*\S", frontmatter, re.MULTILINE)
    assert "disable-model-invocation: true" not in frontmatter
    for path in (ROOT / "AGENTS.md", ROOT / "README.md"):
        assert "skills/yt2bili-produce/SKILL.md" in path.read_text(encoding="utf-8")
    publish_skill = ROOT / "skills" / "yt2bili-publish" / "SKILL.md"
    assert "../yt2bili-produce/SKILL.md" in publish_skill.read_text(encoding="utf-8")


@pytest.mark.parametrize("document", [SKILL, REPAIR], ids=["workflow", "repair"])
def test_production_skill_local_references_resolve(document: Path):
    text = document.read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^\s)]+)\)", text)
    local_links = [link.split("#", 1)[0] for link in links if "://" not in link]
    assert local_links, "Each document must point at its related contracts"
    for link in local_links:
        assert (document.parent / link).is_file(), f"Broken reference: {link}"


def test_documented_commands_use_the_real_cli_parser(monkeypatch):
    commands = documented_commands(SKILL) + documented_commands(REPAIR)
    assert commands, "The production workflow must include executable examples"
    required_commands = {"plan", "run-chunk", "run-all", "re-render", "stitch"}
    assert required_commands <= {word for command in commands for word in command}

    original_parse = argparse.ArgumentParser.parse_args

    def stop_after_parse(self, args=None, namespace=None):
        parsed = original_parse(self, args, namespace)
        raise ParsedCommand(parsed)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    for command in commands:
        monkeypatch.setattr(sys, "argv", ["yt2bili-proto", *command])
        with pytest.raises(ParsedCommand) as caught:
            cli.main()
        assert vars(caught.value.arguments), f"No parsed arguments: {command}"
