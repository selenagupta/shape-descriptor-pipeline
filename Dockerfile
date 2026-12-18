# Shape comparison and spherical-harmonic descriptors in a container.
#
#   docker build -t shape-descriptors .
#   docker run --rm -v "$PWD/data:/data" shape-descriptors shape-harmonics /data/pair_t1_1.stl --per-cell
#
# WITH_BLENDER=1 adds Blender's Python module (bpy) and the libraries it needs,
# for blender/render_harmonics.py (about 1 GB more):
#   docker build --build-arg WITH_BLENDER=1 -t shape-descriptors:blender .
FROM python:3.13-slim-trixie

ARG WITH_BLENDER=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

RUN if [ "$WITH_BLENDER" = 1 ]; then \
      apt-get update && apt-get install -y --no-install-recommends libx11-6 libxext6 libxrender1 libxxf86vm1 \
        libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 libxt6t64 libgl1 libglx0 libopengl0 libegl1 \
      && rm -rf /var/lib/apt/lists/*; fi

WORKDIR /app
COPY pyproject.toml poetry.lock README.md ./
COPY src ./src
RUN pip install "poetry==2.5.3" \
 && poetry config virtualenvs.create false \
 && poetry install --only main --no-interaction \
 && if [ "$WITH_BLENDER" = 1 ]; then pip install bpy; fi \
 && rm -rf /root/.cache

COPY . .
CMD ["shape-harmonics", "--help"]
