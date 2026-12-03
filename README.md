# cuda-cinema-isp

A GPU video pipeline that turns raw sensor data into cinema footage: Bayer raw in, 10-bit log ProRes 422 HQ out.
Written in CUDA and C++. It is the reference design for a cinema camera whose pipeline will run on an FPGA.

![Raw Bayer, LogC3 and Rec.709 output of the same frame](docs/images/pipeline_stages.png)

*The same crop at three points in the pipeline. Colors are not calibrated yet: that needs the real camera.*

## Pipeline

```mermaid
flowchart LR
    RAW[Bayer raw<br>12-bit] --> NR[Temporal NR<br>motion-adaptive]
    NR --> DEM[RCD demosaic]
    DEM --> COL[White balance<br>highlights, matrix]
    COL --> LOG[LogC3 / AWG3<br>16-bit]
    LOG --> PR[ProRes 422 HQ]
    LOG --> LUT[3D LUT] --> REC[Rec.709]
```

Everything up to the LUT runs on the GPU. FFmpeg does the ProRes encoding.

## Results

1080p frames from a Sony IMX385 (CRVD dataset).

| What | Result |
|---|---|
| RCD demosaic + color + LUT, NVIDIA A10 | **0.445 ms** per frame in kernels, plus about 0.9 ms of copies (not optimized yet) |
| Bilinear debayer, optimized (pinned memory, 4 streams, shared-memory tiles), A10 | 0.76 → **0.376 ms** per frame, copies included |
| GPU vs CPU reference, log output | at most 1 / 65535 apart |
| Temporal NR, simulated noise, static shot (CPU) | **+4.1 dB** PSNR (low), +5.3 dB (medium) |
| Temporal NR, simulated noise, slow pan (CPU) | +1.0 dB (low), no ghosting |

The GPU version of the temporal NR compiles but has not been run on a GPU yet, so the timings do not include it.

## Cloud GPUs with Pandion

My laptop has no NVIDIA GPU. I compile locally in Docker and run on rented GPUs through
[Pandion](https://github.com/yedidiaSch/pandion), a tool I wrote for throwaway cloud test nodes:

```bash
cd sw
scripts/get_samples.sh          # download the sample clip
scripts/build.sh                # compile in Docker, no GPU needed
scripts/cloud.sh up             # rent a GPU node, upload the code, check the GPU
scripts/cloud.sh run cinema     # run the pipeline
scripts/cloud.sh fetch          # bring the frames back
scripts/cloud.sh down           # destroy the node (billing stops here)
scripts/prores.sh cloud-out/gpu-lab-out/cinema
```

## Status

| Part | State |
|---|---|
| GPU demosaic, color, LogC3, 3D LUT | done |
| Temporal noise reduction | done on the CPU, first GPU run pending |
| CinemaDNG recording, GPU ProRes encoder | planned |
| FPGA port (AMD KV260), camera electronics and body | planned |

Each stage reads only a small pixel window (plus the previous frame for NR), so it can become a streaming
FPGA design later. Details and decisions are in [ROADMAP.md](ROADMAP.md).

## Layout

| Folder | Contents |
|---|---|
| [`sw/`](sw/README.md) | CUDA pipeline, CPU references, cloud scripts |
| `fw/`, `hw/`, `me/` | FPGA, electronics and mechanics: plans only for now |

## License

GPL-3.0 (see [LICENSE](LICENSE)). The RCD demosaic is derived from Luis Sanz Rodríguez's
[RCD-Demosaicing](https://github.com/LuisSR/RCD-Demosaicing) and its RawTherapee / darktable versions.

The image above is processed from the [CRVD dataset](https://github.com/cao-cong/RViDeNet) (Yue et al., CVPR 2020;
© Intelligent Imaging and Reconstruction Laboratory, Tianjin University) and is under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not the GPL.
The dataset itself is not included.

ProRes is a trademark of Apple Inc. This project is not affiliated with or certified by Apple.
Encoding is done with FFmpeg.
