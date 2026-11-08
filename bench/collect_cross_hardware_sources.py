"""Snapshot the comparison inputs from fetched Git branches and local RTX 2080 Ti outputs.

The resulting directory is a small, immutable reference bundle for the final report.
Raw RTX 4060 runs stay in docker/4060/results/ and are handled by the 4060 exporters.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    default_2080 = Path(r"/mnt/c/Users/Administrator/Desktop/Qwen3-8B AWQ and FP16 results with full card v3/out")
    ap = argparse.ArgumentParser()
    ap.add_argument("--2080ti-out", dest="src_2080ti", type=Path, default=default_2080)
    ap.add_argument("--out", type=Path, default=root / "docs/cross_hardware_reference")
    a = ap.parse_args()
    source_2080 = a.src_2080ti
    out = a.out

    selected = []

    def git_copy(ref, source, dest):
        data = subprocess.check_output(["git", "show", f"{ref}:{source}"], cwd=root)
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        selected.append((f"{ref}:{source}", str(dest), len(data), hashlib.sha256(data).hexdigest()))

    def git_tree(ref, prefix, dest_prefix, suffixes):
        files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", ref], cwd=root, text=True).splitlines()
        for source in files:
            if source.startswith(prefix) and source.lower().endswith(suffixes):
                git_copy(ref, source, dest_prefix / Path(source).relative_to(prefix))

    # RTX 3090 repetitions, calibration, k tuning and feasibility checks.
    ref = "origin/qwen3-4b-target"
    git_tree(ref, "members/EnderMio/summaries/", Path("3090/summaries"), (".csv", ".json"))
    git_tree(ref, "members/EnderMio/docs/", Path("3090/docs"), (".md",))
    git_tree(ref, "members/EnderMio/plans/", Path("3090/plans"), (".json",))

    # H100 merged AWQ/BF16/32B result set and provenance.
    ref = "origin/h100_zhw"
    for source in [
        "members/Hetailang/summaries/h100_overall_20261107/cells.csv",
        "members/Hetailang/summaries/h100_overall_20261107/statistics.json",
        "members/Hetailang/summaries/h100_overall_20261107/README.md",
        "members/Hetailang/summaries/h100_overall_20261107/best_per_plan.csv",
        "members/Hetailang/summaries/h100_overall_20261107/calibration_capacity.csv",
        "members/Hetailang/summaries/h100_overall_20261107/fp8_pairs.csv",
        "members/Hetailang/summaries/h100_overall_20261107/groups.csv",
        "members/Hetailang/provenance/runs.json",
        "members/Hetailang/slides/h100_summary_20261107/data_provenance.json",
        "members/Hetailang/slides/h100_summary_20261107/figures/figures_data.csv",
        "members/Hetailang/slides/h100_summary_20261107/figures/crossover.csv",
        "members/Hetailang/docs/H100_RESULTS_20261107.md",
        "members/Hetailang/H100_COMPARISON.md",
    ]:
        git_copy(ref, source, Path("h100") / Path(source).name)

    # H200 raw report groups. These plans/cells are the measured source, not just the H100 cross-card columns.
    git_tree("origin/feat_zxl", "reports/h200/", Path("h200"), (".json", ".md"))
    git_tree("origin/feat_zxl", "plans/4090d/", Path("4090d/plans"), (".json",))
    git_tree("origin/feat_zxl", "plans/b300/", Path("b300/plans"), (".json",))
    for source in ["docs/H200_PLAN.md", "docs/4090D_PLAN.md", "docs/B300_PLAN.md", "docs/PLAN.md"]:
        git_copy("origin/feat_zxl", source, Path("project_docs") / Path(source).name)

    # RTX 2080 Ti user-provided report, summary tables, environment and plan snapshots.
    if not source_2080.is_dir():
        raise SystemExit(f"RTX 2080 Ti output directory not found: {source_2080}")
    relative_files = [
        "REPORT_SICHENG_LENG_2080TI.md",
        "SUBMISSION_MANIFEST.md",
        "environment.txt",
        "environment_versions.txt",
        "environment_nvidia_smi.txt",
        "calibration_2080ti_qwen3-8b-awq.json",
        "fair_lowload_combined.csv",
        "kvstress_1536_combined.csv",
        "fp16_ar_concurrency_summary.csv",
        "full_auto_success/full_auto_success_microbench_combined.csv",
        "full_auto_success/slos.json",
    ]
    for folder in ["plans/awq", "plans/calibration"]:
        relative_files.extend(str(p.relative_to(source_2080)) for p in (source_2080 / folder).glob("*") if p.is_file())
    for source in sorted(set(relative_files)):
        src = source_2080 / source
        if not src.is_file():
            raise SystemExit(f"missing expected RTX 2080 Ti source: {src}")
        target = out / "2080ti" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        selected.append((str(src), str(target.relative_to(out)), target.stat().st_size, sha256(target)))

    revisions = {}
    for ref in ["origin/qwen3-4b-target", "origin/h100_zhw", "origin/feat_zxl"]:
        revisions[ref] = subprocess.check_output(["git", "rev-parse", ref], cwd=root, text=True).strip()
    manifest = {
        "git_revisions": revisions,
        "local_rtx2080ti_source": str(source_2080),
        "files": [dict(source=s, path=d, bytes=n, sha256=h) for s, d, n, h in selected],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "files": len(selected), "git_revisions": revisions}, indent=2))


if __name__ == "__main__":
    main()
