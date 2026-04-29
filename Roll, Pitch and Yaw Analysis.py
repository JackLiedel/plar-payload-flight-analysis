# File: Roll, Pitch and Yaw Analysis.py

from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

START_CLOCK_TIME = "13:12:06"
INPUT_FILE = Path(__file__).resolve().parent / "flight_log_huntsville_4_24.txt"

ROLL_MODE = "raw"   # "raw", "abs", or "unwrap"
PITCH_MODE = "raw"  # "raw", "abs", or "unwrap"
YAW_MODE = "raw"    # "raw", "abs", or "unwrap"

ROLL_COLOR = "#DCA848"   # gold
PITCH_COLOR = "#6E8B3D"  # olive green
YAW_COLOR = "#4A6FA5"    # muted blue


def load_attitude_data(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{file_path}\n\n"
            "Put the data file in the same folder as this script or update INPUT_FILE."
        )

    df = pd.read_csv(file_path, low_memory=False)
    df.columns = df.columns.str.strip()

    required_columns = {"millis", "roll_deg", "pitch_deg", "yaw_deg"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required column(s): {missing}")

    for column in ["millis", "roll_deg", "pitch_deg", "yaw_deg"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["millis", "roll_deg", "pitch_deg", "yaw_deg"]).copy()

    if df.empty:
        raise ValueError("No valid attitude data found after cleaning.")

    df = df.sort_values("millis").reset_index(drop=True)
    return df


def add_time_columns(df: pd.DataFrame, start_clock_time: str) -> pd.DataFrame:
    first_millis = df["millis"].iloc[0]
    df["time_s"] = (df["millis"] - first_millis) / 1000.0

    base_time = datetime.strptime(start_clock_time, "%H:%M:%S")
    df["clock_time"] = df["time_s"].apply(
        lambda seconds: base_time + timedelta(seconds=float(seconds))
    )
    return df


def build_plot_series(values_deg: pd.Series, mode: str) -> np.ndarray:
    raw = values_deg.to_numpy(dtype=float)

    if mode == "raw":
        return raw
    if mode == "abs":
        return np.abs(raw)
    if mode == "unwrap":
        return np.rad2deg(np.unwrap(np.deg2rad(raw)))

    raise ValueError("Mode must be one of: 'raw', 'abs', 'unwrap'")


def build_label(name: str, mode: str) -> str:
    if mode == "raw":
        return f"{name} (raw)"
    if mode == "abs":
        return f"{name} (abs)"
    if mode == "unwrap":
        return f"{name} (unwrap)"
    raise ValueError("Mode must be one of: 'raw', 'abs', 'unwrap'")


def plot_attitude_vs_time(df: pd.DataFrame) -> None:
    roll_y = build_plot_series(df["roll_deg"], ROLL_MODE)
    pitch_y = build_plot_series(df["pitch_deg"], PITCH_MODE)
    yaw_y = build_plot_series(df["yaw_deg"], YAW_MODE)

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.plot(
        df["clock_time"],
        roll_y,
        linewidth=1.2,
        color=ROLL_COLOR,
        label=build_label("Roll", ROLL_MODE),
    )
    ax.plot(
        df["clock_time"],
        pitch_y,
        linewidth=1.2,
        color=PITCH_COLOR,
        label=build_label("Pitch", PITCH_MODE),
    )
    ax.plot(
        df["clock_time"],
        yaw_y,
        linewidth=1.2,
        color=YAW_COLOR,
        label=build_label("Yaw", YAW_MODE),
    )

    ax.set_xlabel("Universal Time")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(f"Payload Roll, Pitch, and Yaw vs Time (t=0 at {START_CLOCK_TIME})")
    ax.grid(True, linewidth=0.5, alpha=0.5)
    ax.legend()

    ax.set_xlim(df["clock_time"].iloc[0], df["clock_time"].iloc[-1])

    ax.xaxis.set_major_locator(mdates.SecondLocator(interval=60))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.tick_params(axis="x", labelsize=10)
    fig.autofmt_xdate(rotation=0)

    launch_num = mdates.date2num(df["clock_time"].iloc[0].to_pydatetime())

    def utc_to_launch_seconds(x):
        x = np.asarray(x, dtype=float)
        return (x - launch_num) * 86400.0

    def launch_seconds_to_utc(x):
        x = np.asarray(x, dtype=float)
        return launch_num + (x / 86400.0)

    top_ax = ax.secondary_xaxis("top", functions=(utc_to_launch_seconds, launch_seconds_to_utc))
    top_ax.set_xlabel("Time Since Launch (s)")

    max_time_s = float(df["time_s"].max())
    tick_step = 60 if max_time_s > 300 else 30
    top_ticks = np.arange(0, max_time_s + tick_step, tick_step)
    top_ax.set_xticks(top_ticks)
    top_ax.tick_params(axis="x", labelsize=10)

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def main() -> None:
    df = load_attitude_data(INPUT_FILE)
    df = add_time_columns(df, START_CLOCK_TIME)
    plot_attitude_vs_time(df)


if __name__ == "__main__":
    main()