# The tag and digest are both recorded: the digest makes the base immutable.
FROM pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime@sha256:3f84073b96298532482772073d00a19f94c9cde20bb5321a8452cdb0ab05e020

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git git-lfs jq openssh-client rsync \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/parallax
COPY infra/vast/parallax/requirements.lock /opt/parallax/requirements.lock
RUN python -m pip install --no-cache-dir --upgrade pip==26.1.1 \
    && python -m pip install --no-cache-dir -r requirements.lock \
    && python -m pip check \
    && python -m pip freeze --all | sort > /opt/parallax/pip-freeze.txt

COPY infra /opt/parallax/infra
COPY pyproject.toml /opt/parallax/pyproject.toml
COPY studies/lineage/cross-lineage/config /opt/parallax/studies/lineage/cross-lineage/config
ENV PYTHONPATH=/opt/parallax \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/cache/huggingface \
    TRANSFORMERS_CACHE=/workspace/cache/huggingface \
    PARALLAX_ROOT=/workspace/parallax

RUN python -m infra.vast.parallax.cli dag-status \
      --matrix studies/lineage/cross-lineage/config/parallax_matrix.yaml \
      --state /tmp/parallax-dag.json >/dev/null

RUN python -m infra.vast.parallax.image_smoke \
      --lock infra/vast/parallax/requirements.lock \
      --output /opt/parallax/image-smoke-cpu.json

CMD ["bash", "-lc", "sleep infinity"]
