import argparse
from pathlib import Path

import pandas as pd


def summarize_results(result_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "decode_time_sec_per_window",
        "decode_windows_per_sec",
    ]
    return result_df.groupby("method", as_index=False)[metric_cols].mean().sort_values(
        ["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]
    )


def main():
    parser = argparse.ArgumentParser(description="Merge sharded rest-task benchmark results.")
    parser.add_argument(
        "--root",
        type=str,
        default="/mnt/data3/lch/OOD/EEGOOD/results/rest_task_shards",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/mnt/data3/lch/OOD/EEGOOD/results/rest_task_all",
    )
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for csv_path in sorted(root.glob("*/subject_results.csv")):
        df = pd.read_csv(csv_path)
        if not df.empty:
            df["source_file"] = str(csv_path)
            frames.append(df)

    if not frames:
        print("No shard results found.")
        return

    result_df = pd.concat(frames, axis=0, ignore_index=True)
    result_df = result_df.sort_values(["subject", "method"]).drop_duplicates(["subject", "method"], keep="last")
    summary_df = summarize_results(result_df)

    result_df.to_csv(output_dir / "subject_results.csv", index=False)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.md").write_text(
        "# Merged Rest vs Task Benchmark\n\n" + summary_df.to_string(index=False) + "\n",
        encoding="utf-8",
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
