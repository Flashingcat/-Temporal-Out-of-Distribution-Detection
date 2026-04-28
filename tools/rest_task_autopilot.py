import json
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path("/mnt/data3/lch/OOD/EEGOOD")
SHARD_ROOT = ROOT / "results" / "rest_task_shards"
MERGED_ROOT = ROOT / "results" / "rest_task_all"
ROUND2_ROOT = ROOT / "results" / "rest_task_round2"
AUTOPILOT_ROOT = ROOT / "results" / "rest_task_autopilot"
LOG_ROOT = ROOT / "logs"
PYTHON = "/home/lch/.conda/envs/OOD/bin/python"


def run(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True)


def tmux_has_session(name: str) -> bool:
    result = run(f"tmux has-session -t {shlex.quote(name)}")
    return result.returncode == 0


def launch_tmux(name: str, command: str):
    if tmux_has_session(name):
        return
    subprocess.run(
        f"tmux new-session -d -s {shlex.quote(name)} {shlex.quote(command)}",
        shell=True,
        check=False,
    )


def merge_shards():
    subprocess.run(
        f"cd {shlex.quote(str(ROOT))} && {PYTHON} tools/merge_rest_task_shards.py",
        shell=True,
        check=False,
        capture_output=True,
        text=True,
    )


def load_csv(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def choose_round2_methods(summary_df: pd.DataFrame):
    if summary_df is None or summary_df.empty:
        return []
    ranked = summary_df.sort_values(["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]).copy()
    methods = []
    methods.append(ranked.iloc[0]["method"])

    fast_candidates = ranked[ranked["decode_time_sec_per_window"] <= ranked["decode_time_sec_per_window"].median()]
    if not fast_candidates.empty:
        methods.append(fast_candidates.sort_values(["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]).iloc[0]["method"])

    for preferred in ["hybrid_fast_csp_logreg", "fbcsp_mibif_lda", "swpc_csp_lda", "eegnet", "shallowconvnet"]:
        if preferred in set(ranked["method"]) and preferred not in methods:
            methods.append(preferred)

    return methods[:5]


def round1_complete(merged_subject_df: pd.DataFrame) -> bool:
    if merged_subject_df is None or merged_subject_df.empty:
        return False
    subjects = sorted(set(int(s) for s in merged_subject_df["subject"].unique()))
    return subjects == list(range(1, 10))


def round2_complete(round2_subject_df: pd.DataFrame, selected_methods) -> bool:
    if round2_subject_df is None or round2_subject_df.empty or not selected_methods:
        return False
    for subject_id in range(1, 10):
        sub = round2_subject_df[round2_subject_df["subject"] == subject_id]
        if not set(selected_methods).issubset(set(sub["method"].tolist())):
            return False
    return True


def write_status(status: dict):
    AUTOPILOT_ROOT.mkdir(parents=True, exist_ok=True)
    (AUTOPILOT_ROOT / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Rest Task Autopilot",
        "",
        f"Updated: {status['updated_at']}",
        "",
        f"- Round1 complete: {status['round1_complete']}",
        f"- Round2 launched: {status['round2_launched']}",
        f"- Round2 complete: {status['round2_complete']}",
        f"- GPU usable: {status['gpu_usable']}",
        f"- Selected round2 methods: {', '.join(status['selected_round2_methods']) if status['selected_round2_methods'] else 'N/A'}",
        "",
        "## Sessions",
    ]
    for name, alive in status["sessions"].items():
        lines.append(f"- {name}: {'alive' if alive else 'not running'}")
    if status.get("best_so_far"):
        lines.extend(
            [
                "",
                "## Best So Far",
                "",
                f"- Method: {status['best_so_far']['method']}",
                f"- Balanced accuracy: {status['best_so_far']['balanced_accuracy']:.4f}",
                f"- Decode sec/window: {status['best_so_far']['decode_time_sec_per_window']:.6f}",
            ]
        )
    (AUTOPILOT_ROOT / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_gpu() -> bool:
    probe = run(f"{PYTHON} - <<'PY'\nimport torch\nprint(int(torch.cuda.is_available() and torch.cuda.device_count() > 0))\nPY")
    return probe.returncode == 0 and probe.stdout.strip().endswith("1")


def build_final_report(merged_summary_df: pd.DataFrame, round2_summary_df: pd.DataFrame):
    lines = ["# Rest vs Task Final Report", ""]
    if merged_summary_df is not None and not merged_summary_df.empty:
        lines.extend(["## Round1 Summary", "", merged_summary_df.to_string(index=False), ""])
    if round2_summary_df is not None and not round2_summary_df.empty:
        lines.extend(["## Round2 Summary", "", round2_summary_df.to_string(index=False), ""])
    (AUTOPILOT_ROOT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    AUTOPILOT_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "rest_task_autopilot.log").write_text("", encoding="utf-8")

    round2_launched = False
    selected_methods = []

    while True:
        merge_shards()
        merged_subject_df = load_csv(MERGED_ROOT / "subject_results.csv")
        merged_summary_df = load_csv(MERGED_ROOT / "summary.csv")
        round2_subject_df = load_csv(ROUND2_ROOT / "subject_results.csv")
        round2_summary_df = load_csv(ROUND2_ROOT / "summary.csv")

        if round1_complete(merged_subject_df) and not round2_launched:
            selected_methods = choose_round2_methods(merged_summary_df)
            if selected_methods:
                cmd = (
                    f"cd {ROOT} && {PYTHON} -u run_rest_task_benchmark.py "
                    f"--subjects 1 2 3 4 5 6 7 8 9 "
                    f"--device cpu --stage1-epochs 20 --batch-size 128 "
                    f"--methods {' '.join(selected_methods)} "
                    f"--output-dir {ROUND2_ROOT}"
                )
                launch_tmux("rtbench_round2", cmd)
                round2_launched = True

        if not selected_methods and (AUTOPILOT_ROOT / "selected_round2_methods.json").exists():
            selected_methods = json.loads((AUTOPILOT_ROOT / "selected_round2_methods.json").read_text(encoding="utf-8"))
        elif selected_methods:
            (AUTOPILOT_ROOT / "selected_round2_methods.json").write_text(
                json.dumps(selected_methods, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        best_so_far = None
        if round2_summary_df is not None and not round2_summary_df.empty:
            best_so_far = round2_summary_df.sort_values(
                ["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]
            ).iloc[0].to_dict()
        elif merged_summary_df is not None and not merged_summary_df.empty:
            best_so_far = merged_summary_df.sort_values(
                ["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]
            ).iloc[0].to_dict()

        status = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "round1_complete": round1_complete(merged_subject_df),
            "round2_launched": round2_launched or tmux_has_session("rtbench_round2"),
            "round2_complete": round2_complete(round2_subject_df, selected_methods),
            "gpu_usable": detect_gpu(),
            "selected_round2_methods": selected_methods,
            "sessions": {
                "rtbench_a": tmux_has_session("rtbench_a"),
                "rtbench_b": tmux_has_session("rtbench_b"),
                "rtbench_c": tmux_has_session("rtbench_c"),
                "rtbench_round2": tmux_has_session("rtbench_round2"),
            },
            "best_so_far": best_so_far,
        }
        write_status(status)

        if status["round2_complete"]:
            build_final_report(merged_summary_df, round2_summary_df)

        with (LOG_ROOT / "rest_task_autopilot.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps(status, ensure_ascii=False) + "\n")
        time.sleep(180)


if __name__ == "__main__":
    main()
