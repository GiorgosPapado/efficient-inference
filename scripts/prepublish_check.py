"""Pre-publish scan of the working tree (tracked files) and full git history.

Categories: secrets, paths, attribution, blobs, emails.
Exit code is 1 if any non-expected finding exists. Secret values are redacted.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass

ALLOWED_EMAIL = "97884009+giorgospapado@users.noreply.github.com"
NOREPLY_RE = re.compile(r"[\w.+-]*@users\.noreply\.github\.com$", re.I)
MAX_BLOB = 5 * 1024 * 1024

# Files that intentionally contain needles; findings there are reported as expected.
EXPECTED = {
    "paths": {
        "tests/test_common.py": "PERSONAL_PATH_NEEDLES is the test's own search terms (verifies scrubbing)",
        "archive/LEGACY_NOTES.md": "documents the scrubbed legacy paths",
        "archive/seq2seq_translation/notebooks/onnx_optimization_methods.ipynb": (
            "generic /home/user placeholder, not a personal path"
        ),
    },
}
# The scanner's own pattern definitions match its patterns in every category.
_SELF = "scripts/prepublish_check.py"
for _cat in ("paths", "secrets", "attribution"):
    EXPECTED.setdefault(_cat, {})[_SELF] = "the scanner's own pattern definitions"

SECRET_PATTERNS = [
    (
        "generic assignment",
        re.compile(
            r"""(?i)(?:api[_-]?key|token|secret|passwd|password)\w*['"]?\s*[:=]\s*['"]([A-Za-z0-9_\-./+=]{16,})['"]"""
        ),
    ),
    ("neptune", re.compile(r"(?i)neptune")),
    ("roboflow", re.compile(r"""(?i)roboflow\w*[_-]?(?:api[_-]?)?key\w*['"]?\s*[:=]\s*['"]?[A-Za-z0-9_\-]{20,}""")),
    ("hf token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("aws key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
]
PATH_PATTERNS = [
    ("/home/", re.compile(r"/home/")),
    ("/data1", re.compile(r"/data1")),
    ("C:\\Users", re.compile(r"C:\\+Users", re.I)),
    ("C:/Users", re.compile(r"C:/Users", re.I)),
    ("giorgospap", re.compile(r"giorgospap", re.I)),
    ("Sadassa", re.compile(r"sadassa", re.I)),
]
ATTR_PATTERNS = [
    ("anthropic", re.compile(r"(?i)anthropic")),
    ("claude", re.compile(r"(?i)claude")),
    ("co-authored-by", re.compile(r"(?i)co-authored-by")),
    ("generated with", re.compile(r"(?i)generated with")),
]
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


@dataclass(frozen=True)
class Finding:
    category: str
    where: str
    label: str
    snippet: str


def redact(value: str) -> str:
    return f"{value[:3]}...[{len(value)} chars]" if len(value) > 6 else "***"


def _clean_line(line: str) -> str:
    """Blank out allowed emails so they do not trigger the name needles."""

    def repl(m: re.Match) -> str:
        e = m.group(0).lower()
        return " " * len(e) if e == ALLOWED_EMAIL or NOREPLY_RE.match(e) else m.group(0)

    return EMAIL_RE.sub(repl, line)


def scan_line(line: str, where: str) -> list[Finding]:
    out: list[Finding] = []
    line = _clean_line(line)
    for label, rx in SECRET_PATTERNS:
        for m in rx.finditer(line):
            if label == "generic assignment":
                snip = line.strip().replace(m.group(1), redact(m.group(1)))[:100]
            elif label in ("neptune", "roboflow"):
                snip = line.strip()[:100]
            else:
                snip = line.strip().replace(m.group(0), redact(m.group(0)))[:100]
            out.append(Finding("secrets", where, label, snip))
    for label, rx in PATH_PATTERNS:
        if rx.search(line):
            out.append(Finding("paths", where, label, line.strip()[:100]))
    for label, rx in ATTR_PATTERNS:
        if rx.search(line):
            out.append(Finding("attribution", where, label, line.strip()[:100]))
    return out


def git(args: list[str], repo: str) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True)
    return r.stdout.decode("utf-8", errors="replace")


def scan_tree(repo: str) -> list[Finding]:
    out: list[Finding] = []
    for path in git(["ls-files"], repo).splitlines():
        try:
            with open(f"{repo}/{path}", "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if b"\0" in data[:4096]:
            continue
        for i, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            out += scan_line(line, f"{path}:{i}")
    return out


def scan_history(repo: str) -> list[Finding]:
    out: list[Finding] = []
    fmt = "--format=%x01%H%x02%an <%ae>%x02%cn <%ce>%x02%B%x03"
    log = git(["log", "--all", "-p", fmt], repo)
    emails: dict[str, set[str]] = defaultdict(set)
    for chunk in log.split("\x01")[1:]:
        head, _, diff = chunk.partition("\x03")
        sha, author, committer, msg = (head.split("\x02") + ["", "", "", ""])[:4]
        short = sha[:10]
        for who in (author, committer):
            for e in EMAIL_RE.findall(who):
                if e.lower() != ALLOWED_EMAIL:
                    emails[e].add(short)
        for line in msg.splitlines():
            out += scan_line(line, f"commit {short} (message)")
        current = "?"
        for line in diff.splitlines():
            if line.startswith("diff --git "):
                current = line.rsplit(" b/", 1)[-1]
            elif line.startswith("+") and not line.startswith("+++"):
                out += scan_line(line[1:], f"commit {short} {current}")
    for e, shas in sorted(emails.items()):
        out.append(Finding("emails", f"{len(shas)} commits, e.g. {sorted(shas)[0]}", "non-allowed email", redact(e)))
    names: dict[str, str] = {}
    for o in git(["rev-list", "--all", "--objects"], repo).splitlines():
        sha, _, name = o.partition(" ")
        names[sha] = name
    if names:
        p = subprocess.run(
            ["git", "-C", repo, "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize)"],
            input="\n".join(names).encode(),
            capture_output=True,
            check=True,
        )
        for row in p.stdout.decode().splitlines():
            typ, sha, size = row.split()
            if typ == "blob" and int(size) > MAX_BLOB:
                out.append(Finding("blobs", names[sha] or sha[:10], "over 5 MB", f"{int(size) / 2**20:.1f} MB"))
    return out


def is_expected(f: Finding) -> str | None:
    for path, why in EXPECTED.get(f.category, {}).items():
        if f.where.startswith(path) or f" {path}" in f.where:
            return why
    return None


def report(findings: list[Finding]) -> int:
    unique = list(dict.fromkeys(findings))
    real = [f for f in unique if not is_expected(f)]
    expected = [f for f in unique if is_expected(f)]
    for title, items in (("FINDINGS", real), ("EXPECTED (not failing)", expected)):
        print(f"=== {title}: {len(items)} ===")
        by_cat: dict[str, list[Finding]] = defaultdict(list)
        for f in items:
            by_cat[f.category].append(f)
        for cat, fs in sorted(by_cat.items()):
            why = is_expected(fs[0]) if items is expected else None
            print(f"--- {cat} ({len(fs)})" + (f" - {why}" if why else ""))
            for f in fs:
                print(f"  [{f.label}] {f.where}: {f.snippet}")
    return 1 if real else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="repository path (default: cwd)")
    ap.add_argument("--no-history", action="store_true", help="scan only the working tree")
    args = ap.parse_args(argv)
    findings = scan_tree(args.repo)
    if not args.no_history:
        findings += scan_history(args.repo)
    return report(findings)


if __name__ == "__main__":
    sys.exit(main())
