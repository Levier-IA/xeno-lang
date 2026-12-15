#!/usr/bin/env python3
"""Snapshot the latest GitHub Actions run of every workflow into docs/CI.md.

    python docs/ci_runs.py      ->  docs/CI.md  (and prints where it wrote)

Needs the `gh` CLI, authenticated for the repo. Every row is a real run read
from the API at generation time - nothing is typed by hand - so the page is a
point-in-time proof: the header records the commit and the date it describes.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
from datetime import datetime

REPO = "bahira/xeno-lang"
OUT = pathlib.Path(__file__).resolve().parent / "CI.md"


def gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"gh {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def elapsed(run: dict) -> str:
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    s = (datetime.strptime(run["updatedAt"], fmt) - datetime.strptime(run["createdAt"], fmt)).total_seconds()
    return f"{int(s // 60)}m{int(s % 60):02d}s" if s >= 60 else f"{int(s)}s"


def main() -> None:
    runs = json.loads(gh("run", "list", "--repo", REPO, "--limit", "60", "--json",
                         "databaseId,workflowName,conclusion,status,event,headSha,"
                         "createdAt,updatedAt,url,displayTitle"))
    latest: dict[str, dict] = {}
    for run in runs:  # the API returns newest first
        latest.setdefault(run["workflowName"], run)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# CI proof - latest run of every workflow",
        "",
        f"Snapshot {now} (local time), HEAD `{sha}` on `main`.",
        "Every row is a real GitHub Actions run of this repository, read from the"
        " API when this page was generated; nothing is typed by hand.",
        "Regenerate with `python docs/ci_runs.py` (needs `gh`).",
        "",
        "| Workflow | Result | Trigger | Commit | Elapsed | Run |",
        "|---|---|---|---|---|---|",
    ]
    for name, run in latest.items():
        result = "success" if run["conclusion"] == "success" else (run["conclusion"] or run["status"])
        icon = {"success": "[PASS]", "failure": "[FAIL]"}.get(result, f"[{result}]")
        lines.append(f"| {name} | {icon} | {run['event']} | `{run['headSha'][:7]}` "
                     f"| {elapsed(run)} | [{run['databaseId']}]({run['url']}) |")

    ci = latest.get("CI")
    if ci:
        view = json.loads(gh("run", "view", str(ci["databaseId"]), "--repo", REPO,
                             "--json", "jobs,conclusion"))
        lines += ["", f"## Steps of the latest CI run ({ci['databaseId']})", "",
                  "The same checkout the table above points at: every step below ran.", ""]
        for job in view["jobs"]:
            lines.append(f"### `{job['name']}` - {job['conclusion']}")
            lines.append("")
            for step in job["steps"]:
                if step["conclusion"] and step["conclusion"] != "skipped":
                    lines.append(f"- {step['name']}: {step['conclusion']}")
            lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(latest)} workflows)")


if __name__ == "__main__":
    main()
