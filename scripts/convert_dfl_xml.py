"""Convert DFL position XML files to the tracking parquet files the pipeline reads.

The DFL tracking data used in the paper is licensed and not public. The format is the
DFL "positions_raw_observed" XML, as in the public DFL sample (Bassek et al. 2025, seven
matches, https://doi.org/10.6084/m9.figshare.28196177): one <FrameSet> per GameSection,
TeamId and PersonId (TeamId "BALL" for the ball), with one <Frame N T X Y ...> per 25 Hz
frame; the ball frames also carry BallPossession and BallStatus.

Each file becomes <TRACKING_DATA_PATH>/<MatchId>/tracking.parquet with the columns of
formations.tracking (section, team_id, person_id, frame_n, timestamp, x, y,
ball_possession, ball_status), ball possession and status copied from the ball to every
row of a frame.

    python -m scripts.convert_dfl_xml DFL_04_03_positions_raw_observed_*.xml
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from config import BALL_ID, TRACKING_DATA_PATH


def read_positions(path):
    """All frames of a DFL position XML file as a DataFrame, and the match id."""
    rows, match_id, frameset = [], None, None
    for event, elem in ET.iterparse(path, events=("start", "end")):
        if event == "start" and elem.tag == "FrameSet":
            frameset = elem.attrib
            match_id = frameset["MatchId"]
        elif event == "end" and elem.tag == "Frame":
            a = elem.attrib
            rows.append(
                (
                    frameset["GameSection"],
                    frameset["TeamId"],
                    frameset["PersonId"],
                    int(a["N"]),
                    a["T"],
                    float(a["X"]),
                    float(a["Y"]),
                    a.get("BallPossession"),
                    a.get("BallStatus"),
                )
            )
            elem.clear()
        elif event == "end" and elem.tag == "FrameSet":
            elem.clear()
    columns = ["section", "team_id", "person_id", "frame_n", "timestamp", "x", "y"]
    frames = pd.DataFrame(rows, columns=columns + ["ball_possession", "ball_status"])
    frames["timestamp"] = pd.to_datetime(frames.timestamp, utc=True)

    # ball possession and status per frame, from the ball
    ball = frames.loc[
        frames.team_id == BALL_ID, ["frame_n", "ball_possession", "ball_status"]
    ].drop_duplicates("frame_n")
    frames = frames[columns].merge(ball, on="frame_n", how="left")
    return frames.sort_values(["frame_n", "team_id", "person_id"], ignore_index=True), match_id


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="DFL position XML files")
    parser.add_argument("--out", type=Path, default=TRACKING_DATA_PATH)
    args = parser.parse_args()
    for path in args.files:
        frames, match_id = read_positions(path)
        out = args.out / match_id / "tracking.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        frames.to_parquet(out, index=False)
        print(f"{path.name} -> {out} ({len(frames)} rows)")


if __name__ == "__main__":
    main()
