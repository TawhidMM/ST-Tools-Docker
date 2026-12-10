# --- STAGE 1: Builder ---
FROM python:3.10-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DEBIAN_FRONTEND=noninteractive \
    SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
    TORCH_HOME="/opt/torch-cache"

# Build-time dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl r-base-dev libxml2-dev libssl-dev \
    libcurl4-openssl-dev libblas-dev liblapack-dev gfortran \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Setup venv
RUN uv venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 1. Install Torch Stack
RUN uv pip install \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2

# 2. Install PyG Stack
RUN uv pip install torch-geometric==2.5.2 \
    pyg_lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

# 3. Install remaining Python deps
COPY requirements.txt .
RUN uv pip install --no-cache -r requirements.txt

# Download ImageNet-pretrained ResNet-50 weights at build time
RUN python -c "\
from torchvision.models import resnet50, ResNet50_Weights; \
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1); \
print('Pretrained ResNet-50 weights downloaded successfully')"

# 4. Compile R dependencies
RUN mkdir -p /usr/local/lib/R/site-library && \
    Rscript -e "install.packages('remotes', repos='https://cloud.r-project.org/')" && \
    Rscript -e "remotes::install_version('mclust', version='5.4.10', repos='https://cloud.r-project.org/', lib='/usr/local/lib/R/site-library')"


# 5. Clone the tool (v1 code, pinned to the v1-archive commit)
ARG STAIG_SHA=3d96149b399010f26c385c67b4864165c92b694a
RUN git init /opt/STAIG && cd /opt/STAIG \
    && git remote add origin https://github.com/y-itao/STAIG.git \
    && git fetch --depth 1 origin ${STAIG_SHA} \
    && git checkout FETCH_HEAD \
    && rm -rf .git Dataset example

# --- STAGE 2: Runtime ---
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME="/opt/torch-cache" \
    USER="appuser" \
    HOME="/home/appuser" \
    MPLCONFIGDIR="/home/appuser/.config/matplotlib" \
    NUMBA_CACHE_DIR="/home/appuser/.numba" \
    R_LIBS_USER="/usr/local/lib/R/site-library"

# 1. Create user and setup directory ownership FIRST
RUN useradd -m -u 1000 -s /bin/bash appuser \
    && mkdir -p /opt/STAIG /workspace /home/appuser/.config \
    && chown -R appuser:appuser /opt/STAIG /workspace /home/appuser

WORKDIR /opt/STAIG

# 2. Install ONLY runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    r-base-core \
    libgl1 \
    libglib2.0-0 \
    libxml2 \
    libcurl4 \
    && rm -rf /var/lib/apt/lists/*

# 3. Copy with explicit ownership
COPY --chown=appuser:appuser --from=builder /opt/venv /opt/venv
COPY --from=builder /usr/local/lib/R/site-library /usr/local/lib/R/site-library
COPY --chown=appuser:appuser --from=builder /opt/STAIG /opt/STAIG
COPY --from=builder --chown=appuser:appuser /opt/torch-cache /opt/torch-cache
COPY --chown=appuser:appuser entrypoint.py .
COPY --chown=appuser:appuser extract_image_features.py .

USER appuser

ENTRYPOINT ["python", "entrypoint.py"]