"""Run compat/smoke_image.py across a Python x NumPy matrix using uv.

Each cell gets an isolated venv under .compat/venvs, so nothing touches the
project's normal environment. Example:

    python compat/run_matrix.py --ckpt /path/to/sam3.pt
    python compat/run_matrix.py --ckpt sam3.pt --pythons 3.13 3.15 --numpy "numpy>=2"
    python compat/run_matrix.py --ckpt sam3.pt --pythons 3.14 --extra setuptools<81

Exit code is non-zero if any cell fails.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK = REPO_ROOT / ".compat"
PYTORCH_INDEX = "https://download.pytorch.org/whl/cu128"
PYTORCH_NIGHTLY_INDEX = "https://download.pytorch.org/whl/nightly/cu128"
PYPI = "https://pypi.org/simple"

NUMPY_ALIASES = {
    "np1": "numpy>=1.26,<2",
    "np2": "numpy>=2",
}


def run(cmd, log, env=None, timeout=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        p = subprocess.run(
            list(map(str, cmd)),
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=REPO_ROOT,
            env=env,
            timeout=timeout,
        )
    return p.returncode


def run_cell(py, np_alias, np_spec, args):
    cell = f"py{py}-{np_alias}"
    venv = WORK / "venvs" / cell
    log = WORK / "logs" / f"{cell}.log"
    report = WORK / "reports" / f"{cell}.json"
    for p in (log, report):
        p.unlink(missing_ok=True)
    if venv.exists() and not args.reuse:
        shutil.rmtree(venv)
    result = {"cell": cell, "python": py, "numpy_spec": np_spec, "stage": "venv"}
    t0 = time.time()

    def fail(stage):
        result.update(ok=False, stage=stage, seconds=round(time.time() - t0))
        return result

    if not venv.exists():
        vcmd = ["uv", "venv", "--python", py, venv]
        if args.seed:
            vcmd.append("--seed")
        if run(vcmd, log):
            return fail("venv")
    vpy = venv / "bin" / "python"

    result["stage"] = "install-torch"
    if args.torch_nightly:
        tcmd = [
            "uv", "pip", "install", "--python", vpy, "--pre",
            "--index-url", PYTORCH_NIGHTLY_INDEX, "--extra-index-url", PYPI,
            "--index-strategy", "unsafe-best-match", "torch", "torchvision",
        ]  # fmt: skip
    else:
        tcmd = [
            "uv", "pip", "install", "--python", vpy,
            "--index-url", PYTORCH_INDEX, "--extra-index-url", PYPI,
            "--index-strategy", "unsafe-best-match", *args.torch_spec,
        ]  # fmt: skip
    if run(tcmd, log):
        return fail("install-torch")

    # The override replaces pyproject's numpy requirement for this cell only.
    override = WORK / "overrides" / f"{cell}.txt"
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(np_spec + "\n")
    result["stage"] = "install-project"
    icmd = [
        "uv", "pip", "install", "--python", vpy, "--override", override,
        "--reinstall-package", "sam3",
        "--index-strategy", "unsafe-best-match", "-e", REPO_ROOT, *args.extra,
    ]  # fmt: skip
    if run(icmd, log):
        return fail("install-project")

    freeze = subprocess.run(
        ["uv", "pip", "freeze", "--python", str(vpy)], capture_output=True, text=True
    )
    (WORK / "reports").mkdir(parents=True, exist_ok=True)
    (WORK / "reports" / f"{cell}.freeze.txt").write_text(freeze.stdout)

    if args.install_only:
        result.update(ok=True, stage="installed", seconds=round(time.time() - t0))
        return result

    result["stage"] = "smoke"
    scmd = [
        vpy, REPO_ROOT / "compat" / "smoke_image.py",
        "--ckpt", args.ckpt, "--report", report,
    ]  # fmt: skip
    if args.skip_sha256:
        scmd.append("--skip-sha256")
    try:
        rc = run(scmd, log, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return fail("smoke-timeout")
    result["seconds"] = round(time.time() - t0)
    if report.exists():
        data = json.loads(report.read_text())
        result["versions"] = data.get("versions", {})
        result["outputs"] = data.get("outputs", {})
        bad = [k for k, v in data["steps"].items() if not v["ok"]]
        result["failed_steps"] = bad
        if bad:
            result["error"] = data["steps"][bad[0]]["error"]
    result["ok"] = rc == 0
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=False, help="path to sam3.pt")
    ap.add_argument("--pythons", nargs="+", default=["3.12", "3.13", "3.14", "3.15"])
    ap.add_argument(
        "--numpy", nargs="+", default=["np1", "np2"],
        help="aliases np1/np2 or requirement strings such as 'numpy==2.2.*'",
    )  # fmt: skip
    ap.add_argument("--torch-spec", nargs="+", default=["torch", "torchvision"])
    ap.add_argument("--torch-nightly", action="store_true",
                    help="use the PyTorch nightly index (for Python versions without stable wheels)")  # fmt: skip
    ap.add_argument("--extra", nargs="*", default=[], help="extra packages to install, e.g. 'setuptools<81'")  # fmt: skip
    ap.add_argument("--seed", action="store_true", help="seed pip/setuptools in the venv")
    ap.add_argument("--reuse", action="store_true", help="reuse existing venvs")
    ap.add_argument("--install-only", action="store_true")
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    if not args.install_only and not args.ckpt:
        ap.error("--ckpt is required unless --install-only")
    if args.ckpt:
        args.ckpt = str(Path(args.ckpt).resolve())

    results = []
    for py in args.pythons:
        for n in args.numpy:
            alias, spec = (n, NUMPY_ALIASES[n]) if n in NUMPY_ALIASES else (
                n.replace(" ", ""), n)  # fmt: skip
            print(f"=== python {py} / {spec}", flush=True)
            r = run_cell(py, alias, spec, args)
            results.append(r)
            print(f"    -> {'PASS' if r['ok'] else 'FAIL'} ({r['stage']}) {r.get('error', '')}", flush=True)  # fmt: skip

    (WORK / "reports").mkdir(parents=True, exist_ok=True)
    (WORK / "reports" / "summary.json").write_text(json.dumps(results, indent=2))
    base = next((r for r in results if r.get("ok") and r.get("outputs")), None)

    def drift(r):
        """Max score difference vs the first passing cell, or count mismatch."""
        if base is None or not r.get("outputs"):
            return "-"
        worst = 0.0
        for k, ref in base["outputs"].items():
            cur = r["outputs"].get(k)
            if cur is None or cur["count"] != ref["count"]:
                return "count differs"
            for a, b in zip(ref["scores"], cur["scores"]):
                worst = max(worst, abs(a - b))
        return f"{worst:.4f}"

    print("\n| cell | result | stage | torch | numpy | score drift | note |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for r in results:
        v = r.get("versions", {})
        note = (r.get("error") or ",".join(r.get("failed_steps", [])))[:90]
        print(
            f"| {r['cell']} | {'PASS' if r['ok'] else 'FAIL'} | {r['stage']} "
            f"| {v.get('torch', '-')} | {v.get('numpy', '-')} | {drift(r)} | {note} |"
        )
    if base:
        print(f"(score drift is relative to {base['cell']})")
    print(f"\nLogs: {WORK / 'logs'}")
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
