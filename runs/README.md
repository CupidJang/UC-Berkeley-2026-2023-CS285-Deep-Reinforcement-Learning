# 실험 기록

[English](README.en.md) | **한국어**

`runs/<과제 폴더>/` 아래에 과제별로 있다. 과제 README의 그림·영상 스크립트가 이 폴더를 읽는다.

- `kaggle_<이름>_<날짜>/`: Kaggle 실행. `summary.json`(설정, 장치, 걸린 시간, 결과 요약), `env_freeze.txt`(패키지 버전), `jobs/<job>/`(`config.yaml`, `stdout.log`, `progress.csv`, 학습 로그)
- `local/`: 노트북 CPU 실행
- 학습 로그
  - 2026 과제: `log.csv`, 또는 `train.csv`·`eval.csv`(HW5). 설정은 `flags.json`
  - 2023 과제: tensorboard 로그를 `scalars.csv.gz`(tag, step, value)로 바꿨다(`tools/tb2csv.py`). HW4 Kaggle 실행은 `jobs/<job>/scalars.json`
- 가중치: README의 결과와 영상을 만든 최종 가중치만 올렸다(목록은 맨 위 `.gitignore` 끝)
