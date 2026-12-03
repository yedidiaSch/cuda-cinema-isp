# Local CUDA build environment - compiles CUDA code on a machine WITHOUT an NVIDIA GPU.
# (Running the binaries needs a GPU: use scripts/cloud.sh.)
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

# Use a nearby Ubuntu mirror (build.sh passes the host's mirror; the default one can be very slow).
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu/
RUN sed -i "s|http://archive.ubuntu.com/ubuntu/|${UBUNTU_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake libopencv-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work
