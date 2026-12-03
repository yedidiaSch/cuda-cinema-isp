# sw: the GPU pipeline

Run every command from this folder. Overview and results: [`../README.md`](../README.md).

## Code

| File (`cpp/src/`) | What it does |
|---|---|
| `cinema.cu`, `cinema.hpp` | the full pipeline: NR, demosaic, color, LogC3, 3D LUT |
| `temporal_nr.hpp` | motion-adaptive temporal noise reduction on the raw (CPU and GPU) |
| `rcd.cuh` | RCD demosaic (CPU and GPU) |
| `color.hpp` | white balance, highlights, matrices, LogC3, the film look |
| `debayer.cu` | bilinear debayer: a simple version and an optimized one |
| `main_cinema.cu`, `main_debayer.cpp` | run the pipelines and check them against CPU references |
| `main_nr_eval.cpp` | noise reduction quality and ghosting check (CPU only) |
| `hello_gpu.cu` | GPU smoke test |

`stage1_debayer/` holds the first NumPy / OpenCV prototypes, and `tools/view_raw.py` previews raw frames.

## Setup

You need Docker, FFmpeg, and [Pandion](https://github.com/yedidiaSch/pandion) with a Lambda Cloud or RunPod account.
Put `LAMBDA_API_KEY=...` or `RUNPOD_API_KEY=...` in a `.env` file at the top of the repo (git ignores it).

```bash
pip install gdown && scripts/get_samples.sh   # sample clip (131 MB download)
scripts/build.sh                              # compile in Docker, no GPU needed
```

## Run on a cloud GPU

```bash
scripts/cloud.sh plan          # show the node and its cost, create nothing
scripts/cloud.sh up            # create the node, upload, run the smoke test
scripts/cloud.sh dev cinema    # upload changes, rebuild, run
scripts/cloud.sh run nr-demo   # the same clip with simulated noise: NR off / low / medium
scripts/cloud.sh fetch         # results go to cloud-out/
scripts/cloud.sh down          # destroy the node
scripts/prores.sh cloud-out/gpu-lab-out/cinema
```

The idle timeout only powers the node off, and Lambda keeps billing until `down`. Settings such as
`PROVIDER`, `GPU` and `MAX_COST` are listed at the top of `scripts/cloud.sh`.

`look.cube`, written next to the frames, gives the log footage the same look in DaVinci Resolve.

## Check the noise reduction on the CPU

```bash
g++ -O2 -std=c++17 -Icpp/src -I/usr/include/opencv4 cpp/src/main_nr_eval.cpp cpp/src/raw_io.cpp \
    cpp/src/eval.cpp -o nr_eval -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
./nr_eval samples/crvd_scene1_iso1600 --synthetic static    # or: pan
```
