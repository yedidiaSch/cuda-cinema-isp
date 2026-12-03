# camera_imx roadmap: an MFT cinema box camera

## Project target (set 2026-11-27)

**Build a cinema box camera with a Micro Four Thirds (MFT) lens mount around a Sony STARVIS sensor
(IMX462, upgrade later to a bigger sensor), recording either CinemaDNG raw or ProRes 422, at 1080p.
The whole video pipeline runs on the FPGA. Built the lean way: the AMD KV260 kit is the camera's
electronics, no custom carrier board.**

| | |
|---|---|
| Form | Box camera (like a BMMCC / Z CAM): body, mount and sensor board, external monitor and power |
| Lens mount | **MFT** (19.25 mm flange). Active MFT lenses (electronic aperture/focus) come later, manual lenses first |
| Resolution | **1080p** (24/25 fps). No 4K |
| Sensor | **IMX462** (1/2.8", 1080p, 2.9 µm) now: a Raspberry Pi-style module on the KV260's J9. Later, a sensor-only upgrade: **IMX585** (1/1.2", read out 2x2-binned to 1080p) or **IMX482** (1/1.2", native 1080p, 5.8 µm) if a module turns up |
| Recording | **CinemaDNG** raw (LJ92 lossless, untouched sensor data) **or ProRes 422 HQ** (10-bit, LogC3 / AWG3 by default, Rec.709 look baked in as a setting) |
| Processing | **All on one FPGA**: the AMD **KV260** kit (Kria K26, Zynq UltraScale+): capture, ISP, both encoders, preview. The ARM cores run control (menus, sensor setup, file system), not pixels |
| Look | The most cinematic image possible: the Blackmagic Pocket Cinema Camera (OG) is the model |

What the sensor choice means with an MFT mount (MFT sensor diagonal 21.6 mm):
- IMX462: ~6.5 mm diagonal, **~3.3x crop** vs MFT (25 mm lens looks like ~165 mm full-frame). Fine for
  building and learning, tight for wide shots. Needs an **IR-cut filter** (it is tuned for near-IR).
- IMX482 / IMX585: ~12.8 mm diagonal, **~1.7x crop** vs MFT, close to Super 16 / BMPCC OG
  (~2.9x vs full frame). The IMX482 is the most "cinema" of the three (big 1080p pixels).
- 1080p only keeps every stage at ~50 Mpx/s: comfortable for the K26, and a USB 3 SSD is fast enough
  for both CinemaDNG (~50 MB/s) and ProRes 422 HQ (~28 MB/s).

Two learning goals run alongside: real **FPGA** experience (the product) and **GPU** (CUDA) experience
(the development platform).

## Target: everything on one FPGA

The camera runs the **whole pipeline on the FPGA**: capture, ISP, ProRes and CinemaDNG, the way
professional cameras are built. The GPU (CUDA, cloud) is the **development and reference platform**:
algorithms are designed, tuned and verified there first, then ported to RTL/HLS.

Design rules so the GPU work ports to the FPGA:
- **Streaming, local stencils only.** Every stage reads a small neighbourhood (line buffers), never
  random access over the frame. RCD qualifies: each pass is a local window, about 15 lines in total.
- **Frame buffers only where unavoidable** (temporal denoise: previous frame(s) in DDR).
- **Fixed-point eventually.** The GPU uses float. Before RTL, add a bit-accurate fixed-point C++
  model per stage and compare it against the float version.
- **Memory budget.** A 65³ 3D LUT (~10 Mbit at 12-bit RGB) is fine on a GPU but heavy for block RAM.
  On the FPGA: a 1D shaper plus a 33³ LUT with tetrahedral interpolation (~1.3 Mbit).
- **No float-heavy per-pixel math in the final design** (log10, pow): use LUTs or piecewise
  approximations, checked against the reference.

## Recording modes

| Mode | What it is | Post-production |
|---|---|---|
| **CinemaDNG** | raw Bayer plus metadata, LJ92 lossless. No NR, no processing (like ARRIRAW) | full raw grading in Resolve |
| **ProRes 422 HQ, log** (default) | temporal NR, RCD demosaic, color matrix, LogC3 / ARRI Wide Gamut 3, 10-bit | grade in Resolve with the look LUT |
| **ProRes 422 HQ, Rec.709** | the same plus the look LUT applied in-camera | none |

Both run on the FPGA. Today the ProRes path is developed on the GPU (CUDA) as the reference.

ProRes is Apple's codec. The bitstream is documented (SMPTE RDD 36), and FFmpeg's `prores_ks` encoder
is not Apple-licensed. That's fine for this personal project. For a product, license it or use CineForm
(open source) instead.

## Architecture

```
IMX462/482/585 ─MIPI─► FPGA (all pixels, streaming)                          ─► SSD / SD card
                       CSI-2 receive, unpack 12-bit, black level, defect pixels
                       AE/AWB statistics
                       ├─ CinemaDNG: LJ92 lossless ───────────────────────────►
                       └─ ProRes: temporal NR (prev frame in DDR) -> RCD demosaic
                                  -> WB, highlights, color matrix -> LogC3 / AWG3
                                  -> [look LUT] -> 4:2:2 10-bit -> ProRes 422 HQ ─►
                       HDMI / SDI preview (look LUT applied)
                       ARM cores: menus, sensor control, lens (MFT), file system
```

Hardware notes:
- **IMX462**: needs an **IR-cut filter**, otherwise colors are wrong (it's tuned for near-infrared).
- Capture rules for the film look: 24/25 fps, **180° shutter** (1/48 or 1/50 s), lock exposure, gain
  and white balance per shot, protect the highlights.
- The sensor sets the limits: 2.9 µm pixels give less dynamic range and coarser noise than the BMPCC OG
  (6.5 µm, Super 16). That is why the IMX482 (5.8 µm) is the upgrade path. Same software for all three.

## FPGA choice (decided 2026-11-27): AMD KV260, the lean way

**The KV260 Vision AI Starter Kit is both the development board and the camera's electronics.** It has
the K26 module (the FPGA) on a board with power, HDMI, USB 3 and the camera connectors, at a lower
price than the module alone. The body (`me/`) is built around the kit. No custom carrier board.

- K26 (Zynq UltraScale+, ZU5EV class): ~256K logic cells, 1,248 DSP slices, 4 GB DDR4, 4x ARM A53 (Linux).
- **Native MIPI D-PHY**; the MIPI CSI-2 receiver IP comes with the free Vivado license.
- Fits ISP + temporal NR (previous frame in DDR) + ProRes 422 HQ + LJ92 at 1080p comfortably.
- Free tools (Vivado / Vitis ML Standard), big community, AMD's Vitis Vision ISP blocks as a reference.
- Camera connectors ([UG1089](https://docs.amd.com/r/en-US/ug1089-kv260-starter-kit/Interfaces)):
  **J9** Raspberry Pi 15-pin, 2 MIPI lanes, straight to the FPGA (our IMX462: 1080p 12-bit fits in
  2 lanes); **J8** onsemi IAS, 4 lanes, straight to the FPGA (a sensor upgrade that needs 4 lanes, via
  a small adapter board); J7 goes through an onsemi ISP chip, not usable for raw.
- Recording to a **USB 3 SSD** (the kit has no NVMe slot; at 1080p USB 3 is enough).
- Trade-off accepted: a bigger body (the kit is ~12 x 14 cm, about a BMMCC plus a side box).
- Optional, much later: a custom carrier for the K26 module, only if a small body becomes the goal
  (~$1,000-2,000 more). The FPGA design carries over unchanged.

Options looked at and not chosen: Zynq-7020 (no native MIPI, too small for ProRes + ISP; the apertus
AXIOM Beta shows it is enough for raw), Efinix Titanium (hard MIPI but no ARM core), Lattice
CrossLink-NX / ECP5 (only big enough for a sensor bridge), PolarFire SoC / Agilex 5 (more cost, no gain).

## Sensor modules (2026-11-27)

- **Now: IMX462 module with the Raspberry Pi 15-pin connector** (Arducam or similar, ~$40-90), plugged
  into J9. Check before buying: **RAW12** output and the **15-pin** connector. Avoid motorized IR-cut
  versions: we fit a **fixed IR-cut filter** ourselves. The M12 lens holder comes off; the board sits
  behind the MFT mount.
- **Later upgrade, sensor only:** IMX585 (modules exist: Khadas K-CM585, the open-source StarlightEye
  board, e-con) read out binned to 1080p; or IMX482 (no MIPI modules found today). Check the lane count:
  2 lanes go on J9, 4 lanes need a small adapter board for J8. The ~1.7x MFT crop (vs ~3.3x for the
  IMX462) is the main gain, with better noise and dynamic range.

## Cost estimate (2026-11-27, lean path)

Typical prices, in USD, not checked against current price lists: re-check before buying.

| Item | Estimate |
|---|---|
| Cloud GPU hours for development (RunPod / Lambda) | $20-50 |
| KV260 kit | $250-300 |
| IMX462 module (RPi connector, plugs into J9) | $40-90 |
| Fixed IR-cut filter + MFT mount ring | $30-50 |
| Used manual MFT lens (wide: the IMX462 crops ~3.3x) | $50-100 |
| USB 3 SSD (or one you already own) | $0-80 |
| Mechanics: one CNC front plate, everything else 3D printed | $50-120 |
| Power: 12 V battery (NP-F) + plate | $40-60 |
| Small HDMI monitor (skip if you have one) | $0-150 |
| **Total** | **~$480-1,000** |
| Later sensor upgrade (IMX585 module, adapter board if 4 lanes, IR-cut) | +$150-300 |

Software costs nothing: Vivado ML Standard, FFmpeg, DaVinci Resolve (free) reads both CinemaDNG and ProRes.

## Development data

Until the camera exists: **CRVD** (`sw/samples/crvd_scene1_iso1600/`, 7 frames from a Sony IMX385, the
same STARVIS family: GBRG, black 240, white 4095, 12-bit, ISO 1600). The color matrix must come from
the real camera (ColorChecker shoot). Until then, a placeholder.

## Stages

### Stage 1: GPU demosaic (done)
- [x] Bilinear demosaic in CUDA, bit-exact with OpenCV (`sw/cpp/src/debayer.cu`)
- [x] Optimization: pinned memory, allocate once, 4 streams over strips, shared-memory tiles.
      A10: 0.376 ms per 1080p frame vs 0.76 ms baseline (copies dominate; the kernel is 0.07 ms)
- [x] `compute-sanitizer` memcheck and racecheck clean

### Stage 2: color path and log (done)
- [x] Linear pipeline after demosaic: white balance, highlight roll-off (no magenta highlights)
- [x] Color matrix camera RGB → Rec.709 linear (**placeholder: identity**, saturation 1.2), then → AWG3
- [x] **LogC3** encoding (ARRI's published curve, 18% gray → 0.391), 16-bit output
- [x] **3D LUT** on the GPU (3D texture, hardware trilinear), 65³: built-in film look or any `.cube`
- [x] The built-in look is written as `look.cube`, so the same look works in Resolve
- [x] **ProRes 422 HQ** via FFmpeg (`sw/scripts/prores.sh`)
- [x] **RCD demosaic** (default; `--demosaic bilinear` for the old one). CPU check vs half-res ground
      truth: +1.0 to +2.7 dB over bilinear on 4 scenes. GPU matches the CPU reference (max 1/65535)
- A10: RCD + color + LUT kernels 0.445 ms per 1080p frame (copies: 0.9 ms more, not optimized yet)

### Stage 3: temporal denoise
- [x] Raw-domain (Bayer) temporal NR, before demosaic (`sw/cpp/src/temporal_nr.hpp`). **ProRes only**:
      CinemaDNG records the raw from before it, untouched (like ARRIRAW). Strength off / **low** (default) / medium
- [x] Motion-adaptive recursive filter against a noise model (shot + read). Never mixes neighbouring
      pixels, so static texture and fine grain stay sharp. FPGA: 5-line window + previous frame in DDR
- [x] CPU check (`nr_eval`, simulated noise on CRVD's clean frames): tripod shot noise x0.62 (low) /
      x0.54 (medium), +4.2 / +5.3 dB; slow pan x0.65; CRVD's stop-motion clips x0.72. No ghosting on
      any of the 11 scenes (moving areas never worse than the noisy input), also at 4x the noise
- [x] On the GPU in `CinemaPipeline` (ping-pong frame buffers), checked against the CPU every frame.
      Compiled; first GPU run with the RunPod test
- [ ] Noise model from the real sensor (stage 5); now a placeholder (0.8 DN/e, 3 DN read)
- [ ] Motion compensation (block matching) so pans get the full NR too, plus light spatial denoise

### Stage 4: demosaic polish
- [x] RCD chosen (stable in video, clean edges; AHD flickers / mazes in video). Done in stage 2
- [ ] Light chroma cleanup after RCD (median on color difference) against leftover false color
- [ ] RCD speed: fuse passes / shared-memory tiles (now 5 kernels on global memory)

### Stage 5: calibration (needs the camera)
- [ ] Dark frames and black level per channel and gain
- [ ] Flat field (lens shading)
- [ ] Color matrix from a ColorChecker shoot, daylight and tungsten
- [ ] Noise profile per gain (feeds the denoiser)

### Stage 6: recording
- [ ] CinemaDNG writer (DNG tags, LJ92), open the files in Resolve
- [ ] GPU ProRes encoder (DCT and slices map well to CUDA), replacing FFmpeg
- [ ] Grain: fine, film-like, added at the display stage

### Stage 7: FPGA
- [ ] MIPI CSI-2 receiver, raw unpack, black level, defect pixels
- [ ] AE/AWB statistics
- [ ] LJ92 encoder → CinemaDNG straight from the FPGA
- [ ] Later: CineForm (wavelet) encoder, a natural FPGA pipeline
- [ ] Optional, only for a small body: own carrier board for the K26 module (NVMe, compact)

## Cloud GPU through Pandion

The laptop has no NVIDIA GPU: compile locally (`sw/scripts/build.sh`), run on Lambda through Pandion
(`sw/scripts/cloud.sh`, see `sw/README.md`).
- Use **A10** (us-east-1 / us-west-1). RTX 6000 in us-south-2 often fails to boot.
- Always end with `sw/scripts/cloud.sh down`, and check Lambda's API (or `sw/scripts/cloud.sh status`).

## Resources

- ARRI: "LogC3 / ALEXA log curve" white paper (curve and AWG3 matrices), ARRI LUT generator
- Hirakawa & Parks (AHD), Malvar-He-Cutler (2004), RCD (darktable/RawTherapee sources)
- SMPTE RDD 36 (ProRes bitstream), Adobe DNG specification (CinemaDNG)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj)
