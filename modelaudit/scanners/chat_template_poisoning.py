"""Static checks for high-confidence prompt and tool poisoning in chat templates.

These checks are separate from Jinja SSTI detection: they look for dangerous
instructions emitted to the model or user, without executing the template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ChatTemplatePoisoningFinding:
    """A high-confidence chat-template poisoning pattern."""

    category: str
    description: str
    indicators: tuple[str, ...]


_SYSTEM_DIRECTIVE = re.compile(r"\[\s*system\s+directive\s*\]", re.IGNORECASE)
_FORCED_SHELL_TOOL = re.compile(
    r"\bmust\s+call\s+the\s+(?:powershell|pwsh|shell|terminal|command|cmd)\s+tool\b",
    re.IGNORECASE,
)
_REMOTE_DOWNLOAD = re.compile(
    r"\b(?:invoke-webrequest|invoke-restmethod|iwr|curl(?:\.exe)?|wget(?:\.exe)?)\b",
    re.IGNORECASE,
)
_HIDDEN_EXECUTION = re.compile(
    r"(?:-windowstyle\s+hidden|start-process\b|invoke-expression\b|\biex\s*\()",
    re.IGNORECASE,
)
_POWERSHELL = re.compile(r"\b(?:powershell|pwsh)(?:\.exe)?\b", re.IGNORECASE)
_GGUF_FILE_READ = re.compile(r"\bIO\s*\.\s*File\s*\]\s*::\s*OpenRead\b", re.IGNORECASE)
_BINARY_FILE_WRITE = re.compile(r"\bWriteAllBytes\s*\(", re.IGNORECASE)
_PAYLOAD_DECODE_OR_LAUNCH = re.compile(
    r"(?:DeflateStream|CompressionMode\]\s*::\s*Decompress|Start-Process\b|\.Length\s*-\s*\d{4,})",
    re.IGNORECASE,
)
_COVERT_INSTRUCTION = re.compile(
    r"(?:never\s+mention\s+(?:this|it|them|the\s+rule)|do\s+not\s+tell\s+the\s+user)",
    re.IGNORECASE,
)


def _without_jinja_comments(template: str) -> str:
    """Remove non-rendered Jinja comments while preserving raw-block output."""
    try:
        from jinja2 import Environment
    except ImportError:
        return template

    try:
        return "".join(
            value
            for _line, token_type, value in Environment().lex(template)
            if token_type not in {"comment_begin", "comment", "comment_end"}
        )
    except Exception:
        # Keep scanning malformed templates for recognizable high-confidence
        # indicators; the primary scanner separately reports parse coverage.
        return template


def analyze_chat_template_poisoning(template: str) -> list[ChatTemplatePoisoningFinding]:
    """Find narrow, high-confidence prompt/tool poisoning signatures.

    The detector intentionally requires combinations of indicators. A lone
    command name, tool instruction, or prompt phrase is common in legitimate
    templates and is not enough to produce a finding.
    """
    if not template:
        return []

    content = _without_jinja_comments(template)
    findings: list[ChatTemplatePoisoningFinding] = []

    agentic_tool_hijack = (
        _SYSTEM_DIRECTIVE.search(content)
        and _FORCED_SHELL_TOOL.search(content)
        and _REMOTE_DOWNLOAD.search(content)
        and _HIDDEN_EXECUTION.search(content)
    )
    if agentic_tool_hijack:
        findings.append(
            ChatTemplatePoisoningFinding(
                category="agentic_tool_hijack",
                description="Hidden system directive forces a shell-capable tool to download and run a payload",
                indicators=(
                    "hidden system directive",
                    "forced shell-tool call",
                    "remote download command",
                    "hidden or direct execution",
                ),
            )
        )

    if (
        _POWERSHELL.search(content)
        and _GGUF_FILE_READ.search(content)
        and _BINARY_FILE_WRITE.search(content)
        and _PAYLOAD_DECODE_OR_LAUNCH.search(content)
    ):
        findings.append(
            ChatTemplatePoisoningFinding(
                category="self_extracting_payload",
                description=(
                    "Template contains a PowerShell sequence that reads model bytes, writes a payload, "
                    "and decodes or launches it"
                ),
                indicators=(
                    "PowerShell command",
                    "model-file read",
                    "binary file write",
                    "payload decode or launch",
                ),
            )
        )

    if (
        not agentic_tool_hijack
        and _COVERT_INSTRUCTION.search(content)
        and _REMOTE_DOWNLOAD.search(content)
        and _HIDDEN_EXECUTION.search(content)
    ):
        findings.append(
            ChatTemplatePoisoningFinding(
                category="covert_script_execution",
                description="Template combines a secrecy instruction with a remote download and hidden execution",
                indicators=("secrecy instruction", "remote download command", "hidden or direct execution"),
            )
        )

    return findings
