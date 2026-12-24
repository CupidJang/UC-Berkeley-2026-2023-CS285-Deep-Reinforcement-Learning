# Run records

**English** | [한국어](README.ko.md)

One folder per assignment under `runs/<assignment folder>/`. The figure and video scripts of each assignment README read from here.

- `kaggle_<name>_<date>/`: Kaggle runs. `summary.json` (config, device, wall time, result summary), `env_freeze.txt` (package versions), `jobs/<job>/` (`config.yaml`, `stdout.log`, `progress.csv`, training logs)
- `local/`: laptop CPU runs
- Training logs
  - 2026 assignments: `log.csv`, or `train.csv` and `eval.csv` (HW5). Config in `flags.json`
  - 2023 assignments: tensorboard logs converted to `scalars.csv.gz` (tag, step, value) with `tools/tb2csv.py`. HW4 Kaggle runs use `jobs/<job>/scalars.json`
- Weights: only the final weights behind the README results and videos are included (listed at the end of the top-level `.gitignore`)
