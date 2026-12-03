#!/usr/bin/env bash
# Encode the cinema output (PNG frames) to ProRes 422 HQ with FFmpeg, on the laptop.
#
#   scripts/prores.sh <dir> [fps]      dir = output of `cinema` (log_*.png, rec709_*.png)
#
# Makes:  <dir>/log_prores422hq.mov      LogC3 / AWG3 "Film" recording: grade it, or load look.cube
#         <dir>/rec709_prores422hq.mov   the look baked in
#
# ProRes 422 HQ = 10-bit 4:2:2 Y'CbCr, intra-frame. FFmpeg's prores_ks encoder is not Apple-licensed:
# fine for personal use.
set -euo pipefail
DIR="${1:?usage: scripts/prores.sh <dir> [fps]}"
FPS="${2:-25}"
enc() {   # enc <pattern> <out> <trc>
    ffmpeg -hide_banner -loglevel error -y -framerate "$FPS" -i "$DIR/$1" \
        -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv422p10le" \
        -c:v prores_ks -profile:v 3 -vendor apl0 \
        -colorspace bt709 -color_range tv -color_primaries "$4" -color_trc "$3" \
        "$DIR/$2"
    echo ">> $DIR/$2  ($(du -h "$DIR/$2" | cut -f1))"
}
# Log: the transfer curve and primaries are LogC3 / AWG3, which have no standard tag here, so
# primaries/trc are left "unspecified" (2). Rec.709: tagged as BT.709.
enc 'log_%03d.png'    log_prores422hq.mov    unknown unknown
enc 'rec709_%03d.png' rec709_prores422hq.mov bt709   bt709
ffprobe -hide_banner -loglevel error -select_streams v:0 \
    -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate -of compact "$DIR/log_prores422hq.mov"
