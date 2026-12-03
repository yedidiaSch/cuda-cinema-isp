# fw: firmware

FPGA RTL / HLS and the software on the Zynq ARM cores. Each block gets a bit-accurate
fixed-point C++ model first (from the float reference in `../sw/cpp/src`), then RTL checked against it.

Planned (see `../ROADMAP.md`, stage 7): MIPI CSI-2 receiver, raw unpack, black level, defect pixels,
AE/AWB statistics, LJ92 -> CinemaDNG, temporal NR, RCD, color + LogC3, LUT, ProRes encoder.
