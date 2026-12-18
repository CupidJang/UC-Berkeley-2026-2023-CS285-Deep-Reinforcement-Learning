"""tensorboard 로그(events.out.tfevents.*) → run 폴더마다 scalars.csv.gz(tag,step,value).

    bash tools/run.sh hw5_2023_exploration_offline_rl ../../tools/tb2csv.py ../../runs/hw5_2023_exploration_offline_rl/local

이미 csv가 있는 폴더는 건너뛴다. KEEP의 지표와 점이 5000개 이하인 지표는 그대로, 나머지는 1000 step 평균(tag@bin1000)으로 쓴다.
"""
import csv
import glob
import gzip
import json
import os
import sys
import time

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util import tensor_util

KEEP = {"eval_return", "eval/return_std", "eval_return_actor", "eval/return_actor_std", "q_values", "cql_loss"}
RAW_MAX, BIN = 5000, 1000


def convert(d):
    data = {}
    for f in sorted(glob.glob(os.path.join(d, "events*"))):
        for ev in EventFileLoader(f).Load():
            if not ev.HasField("summary"):
                continue
            for v in ev.summary.value:
                if v.HasField("simple_value"):
                    val = v.simple_value
                elif v.HasField("tensor"):
                    try:
                        val = float(tensor_util.make_ndarray(v.tensor))
                    except Exception:
                        continue
                else:
                    continue
                data.setdefault(v.tag, []).append((ev.step, val))
    counts, out = {}, os.path.join(d, "scalars.csv.gz")
    with gzip.open(out + ".tmp", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "step", "value"])
        for tag, pts in sorted(data.items()):
            if tag in KEEP or len(pts) <= RAW_MAX:
                w.writerows([tag, s, repr(v)] for s, v in pts)
                counts[tag] = len(pts)
            else:
                bins = {}
                for s, v in pts:
                    bins.setdefault(s // BIN, []).append(v)
                w.writerows([tag + "@bin1000", k * BIN + BIN // 2, repr(sum(b) / len(b))] for k, b in sorted(bins.items()))
                counts[tag + "@bin1000"] = len(bins)
    os.replace(out + ".tmp", out)
    json.dump(counts, open(os.path.join(d, "scalars_tags.json"), "w"), indent=0)
    return counts


def main():
    root = os.path.abspath(sys.argv[1])
    for d in sorted(glob.glob(os.path.join(root, "*/"))):
        if not glob.glob(os.path.join(d, "events*")) or os.path.exists(os.path.join(d, "scalars.csv.gz")):
            continue
        t0 = time.time()
        counts = convert(d)
        print(f"{os.path.basename(d.rstrip('/'))[:60]}  {time.time() - t0:.0f}s  tags={len(counts)}", flush=True)


if __name__ == "__main__":
    main()
