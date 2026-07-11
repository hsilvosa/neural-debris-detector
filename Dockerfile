FROM nvcr.io/nvidia/pytorch:23.08-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN python -m pip install --no-cache-dir 'setuptools<81' \
    && python -m pip install --no-cache-dir \
      'git+https://github.com/facebookresearch/detectron2.git'

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip uninstall -y \
      opencv opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless \
    || true \
    && rm -rf /usr/local/lib/python3.10/dist-packages/cv2 \
              /usr/local/lib/python3.10/dist-packages/opencv-*.dist-info
RUN python -m pip install --no-cache-dir -e '.[dev,viz]'

CMD ["python", "-m", "neural_debris.cli", "--help"]
