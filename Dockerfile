# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder

ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /build
RUN pip install --no-cache-dir build uv
COPY pyproject.toml uv.lock README.md ./
COPY config ./config
COPY src ./src
RUN uv export --frozen --no-dev --no-emit-project \
      --no-emit-package torch \
      --no-emit-package torchvision \
      --format requirements-txt \
      --output-file requirements.lock \
    && python -m build --wheel --no-isolation

FROM python:3.11-slim AS runtime

ARG APP_UID=10001
ARG APP_GID=10001
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_DEFAULT_TIMEOUT=120 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils ffmpeg tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid "${APP_GID}" ragbench \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home ragbench \
    && mkdir -p /app/scripts /data/documents /data/milvus \
        /data/objects /data/metadata /models \
    && chown -R ragbench:ragbench /app /data /models

# 依赖分成四层装，顺序按"变化频率"排：torch / requirements.lock / av+librosa
# 三层只依赖 uv.lock，所以**只改 src/ 时它们能直接命中 kaniko 缓存**，重建从
# ~16 分钟降到 2~3 分钟。原来四条 pip 挤在一个 RUN 里，而 dist/ 是从 builder
# 带上来的本仓库 wheel，于是改一行源码就把整层（含 torch 全量重装）打掉了。
# 最后那层 wheel 才是跟着源码变的，必须放在最下面。
RUN pip install --no-cache-dir --no-deps \
      --index-url ${TORCH_INDEX_URL} \
      torch==2.7.1+cpu torchvision==0.22.1+cpu

COPY --from=builder /build/requirements.lock /tmp/requirements.lock
RUN pip install --no-deps --require-hashes \
      --index-url ${PIP_INDEX_URL} \
      -r /tmp/requirements.lock

# av/librosa 不在 requirements.lock 里（锁文件按 uv.lock 生成，这几个是运行时
# 额外要的音频解码依赖），单独一层，同样不受源码改动影响。
RUN pip install --no-cache-dir "av>=12.0.0" "librosa>=0.10.2" "soundfile>=0.12.1"

COPY --from=builder /build/dist/ /tmp/wheels/
RUN pip install --no-deps /tmp/wheels/*.whl \
    && rm -rf /tmp/requirements.lock /tmp/wheels

WORKDIR /app
COPY --chown=ragbench:ragbench scripts ./scripts

USER ragbench
EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "scripts/serve.py", "--workers", "1"]
