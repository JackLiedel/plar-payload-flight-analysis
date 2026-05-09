# File: plot_imu_yaw_pitch_roll_vs_time.py

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd
import matplotlib.pyplot as plt


INPUT_FILE: Final = Path(__file__).resolve().parent / "flight_log_huntsville_4_24 long.txt"

LAUNCH_TIME_S: Final = 6040.0 - 0.0151
TIME_START_S: Final = 0.0
TIME_END_S: Final = 400.0

FIG_WIDTH: Final = 14
FIG_HEIGHT: Final = 8
LINE_WIDTH: Final = 1.2


def load_flight_data(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{file_path}\n\n"
            "Put the data file next to this script or update INPUT_FILE."
        )

    df = pd.read_csv(file_path, low_memory=False)
    df.columns = df.columns.str.strip()

    required_columns = [
        "TIME",
        "millis",
        "yaw_deg",
        "pitch_deg",
        "roll_deg",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")

    numeric_columns = ["millis", "yaw_deg", "pitch_deg", "roll_deg"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["TIME", *numeric_columns]).copy()
    if df.empty:
        raise ValueError("No valid IMU data found after cleaning.")

    df = df.sort_values("millis").reset_index(drop=True)

    first_millis = float(df["millis"].iloc[0])
    df["time_s"] = (df["millis"] - first_millis) / 1000.0
    df["time_since_launch"] = df["time_s"] - LAUNCH_TIME_S

    return df


def trim_time_window(df: pd.DataFrame, start_s: float, end_s: float) -> pd.DataFrame:
    out = df[
        (df["time_since_launch"] >= start_s)
        & (df["time_since_launch"] <= end_s)
    ].copy()

    if out.empty:
        raise ValueError(
            f"No data found in requested window: {start_s:.1f}s to {end_s:.1f}s."
        )

    return out.reset_index(drop=True)


def plot_imu_angles(df: pd.DataFrame, start_s: float, end_s: float) -> None:
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    ax.plot(
        df["time_since_launch"],
        df["yaw_deg"],
        linewidth=LINE_WIDTH,
        label="Yaw (deg)",
    )
    ax.plot(
        df["time_since_launch"],
        df["pitch_deg"],
        linewidth=LINE_WIDTH,
        label="Pitch (deg)",
    )
    ax.plot(
        df["time_since_launch"],
        df["roll_deg"],
        linewidth=LINE_WIDTH,
        label="Roll (deg)",
    )

    ax.set_xlim(start_s, end_s)
    ax.set_xlabel("Time Since Launch (s)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(f"IMU Yaw, Pitch, and Roll vs Time ({start_s:.0f}s to {end_s:.0f}s)")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def main() -> None:
    df = load_flight_data(INPUT_FILE)
    df_window = trim_time_window(df, TIME_START_S, TIME_END_S)
    plot_imu_angles(df_window, TIME_START_S, TIME_END_S)


if __name__ == "__main__":
    main()