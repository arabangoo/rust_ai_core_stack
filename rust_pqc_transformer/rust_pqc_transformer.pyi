"""Type stubs for the rust_pqc_transformer extension module."""

from typing import Literal, Optional

__version__: str

Output = Literal["json", "cbom", "report", "plan", "plan-report", "patch"]

def scan_paths(
    paths: list[str],
    policy: str,
    at: str,
    system_class: Optional[str] = None,
    exceptions_toml: Optional[str] = None,
    collected_at: Optional[str] = None,
    output: Output = "json",
) -> str:
    """Scan files and directories offline and judge the findings.

    ``policy`` is a built-in bundle id or a path to a bundle file. ``at`` is the
    evaluation date (YYYY-MM-DD) and is always required. Returns a JSON string
    (observations, verdicts, exit code), a CycloneDX 1.7 CBOM, or a Markdown report.
    ``"plan"`` returns the remediation plan as JSON (``items`` and ``patch``),
    ``"plan-report"`` the plan as Markdown and ``"patch"`` the unified diff. Nothing
    is written to disk. Raises ``ValueError`` on invalid input.
    """

def judge_cbom(
    cbom_json: str,
    policy: str,
    at: str,
    system_class: Optional[str] = None,
    exceptions_toml: Optional[str] = None,
    output: Output = "json",
) -> str:
    """Judge a CycloneDX CBOM produced by another tool (or by this one)."""

def registry_lookup(name: str) -> Optional[str]:
    """Look up an algorithm by name, alias or OID. Returns the entry as JSON, or None."""

def builtin_policies() -> list[str]:
    """Ids of the policy bundles built into the module."""
