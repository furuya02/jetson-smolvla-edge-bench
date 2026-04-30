# Jetson AGX Orin (JetPack 6.2.1, L4T R36.4.4) で SmolVLA を動かすベンチ環境
#
# ベース: dustynv/pytorch:2.7-r36.4.0 (PyTorch 2.7 + CUDA 12.6 + Python 3.10)
#
# 重要なバージョン pin (Phase 1 で確定):
#   - lerobot: commit d324ffe (2026-03-05)
#       * Python 3.10 を許可している最後のコミット (翌日 2026-03-06 に Python>=3.12 必須化)
#       * SmolVLA をサポート (2025-06-03 で追加済み)
#   - transformers==5.3.0
#       * 5.7.0 では GR00T config の dataclass で field 順エラーが発生 (互換性 NG)
#       * lerobot d324ffe が想定するバージョン
#
# SmolVLA × Jetson の動作可能な版数の窓は 2025-06 〜 2026-03 の約 9 ヶ月のみ。

FROM dustynv/pytorch:2.7-r36.4.0

ARG LEROBOT_REPO=huggingface/lerobot
ARG LEROBOT_COMMIT=d324ffe

ENV PIP_EXTRA_INDEX_URL=https://pypi.org/simple/ \
    HF_HOME=/root/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# 1) system deps (基底 image にあれば no-op 相当)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 2) Python build deps (poetry-core / setuptools / wheel)
RUN pip install --no-cache-dir poetry-core setuptools wheel

# 3) LeRobot を固定コミットでクローン
RUN git clone https://github.com/${LEROBOT_REPO}.git /opt/lerobot && \
    cd /opt/lerobot && \
    git checkout ${LEROBOT_COMMIT}

# 4) lerobot 本体を editable で登録 (依存解決は次のステップで個別に)
RUN cd /opt/lerobot && \
    pip install --no-cache-dir --no-build-isolation --no-deps -e .

# 5) SmolVLA 動作に必要な依存 (lerobot / smolvla の直接 deps のみ。
#    transitive deps は pip resolver に任せる)
RUN pip install --no-cache-dir \
        "transformers==5.3.0" \
        "accelerate>=1.7.0,<2.0.0" \
        "num2words>=0.5.14,<0.6.0" \
        "safetensors>=0.4.3,<1.0.0" \
        "draccus>=0.10.0,<1.0.0" \
        "datasets>=4.0.0,<5.0.0" \
        "omegaconf>=2.3.0" \
        "hydra-core>=1.3.0" \
        "termcolor>=2.4.0" \
        "einops>=0.8.0" \
        "imageio>=2.30.0" \
        "imageio-ffmpeg>=0.5.0" \
        "jsonlines>=4.0.0" \
        "pyserial>=3.5,<4.0" \
        "deepdiff>=7.0,<10.0" \
        "diffusers>=0.27.2,<0.36.0" \
        "av>=15.0.0,<16.0.0" \
        "opencv-python>=4.8.0,<5.0.0"

# 6) ワークスペース
WORKDIR /workspace/jetson-smolvla-edge-bench

# 7) スクリプトを image に焼き込む (実行時マウントで上書き可能)
COPY scripts/ /workspace/jetson-smolvla-edge-bench/scripts/
COPY README.md README.ja.md /workspace/jetson-smolvla-edge-bench/

# 8) デフォルトコマンドはバージョン確認 (smoke test)
CMD ["python3", "/workspace/jetson-smolvla-edge-bench/scripts/check_versions.py"]
