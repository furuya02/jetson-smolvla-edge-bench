# jetson-smolvla-edge-bench

NVIDIA Jetson AGX Orin（32GB）上で SmolVLA モデルを PyTorch で動かすエッジ推論ベンチマーク。

本リポジトリは、Developers.IO ブログ記事のサンプルコードです。[`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) を Jetson AGX Orin 上で動作させ、推論レイテンシ・スループット・消費電力・温度などを計測します。TensorRT 最適化前のベースラインを確立する位置付けです。

> English README: [README.md](./README.md)

## ステータス

Docker セットアップ・smoke test・ベンチマークスクリプトはすべて動作確認済みです。記事執筆は進行中。

| 電源モード | レイテンシ中央値 | スループット | GPU 電力 | CPU 電力 |
|---|---|---|---|---|
| MODE_30W | 972.3 ms | 1.03 Hz | 4.71 W | 1.13 W |
| MAXN | 739.2 ms | 1.35 Hz | 5.77 W | 2.35 W |

tegrastats ログ込みの詳細結果は `results/` 配下に保存されます（gitignore 対象）。

## 動作環境（想定）

| 項目 | 内容 |
|---|---|
| ハードウェア | Jetson AGX Orin 32GB |
| OS | Ubuntu 22.04（JetPack 6.2.1） |
| CUDA | 12.x |
| Python | 3.10 |
| PyTorch | JetPack 6 用 Jetson wheel |
| モデル | `lerobot/smolvla_base` |

## セットアップ（Docker）

再現性のあるセットアップは `dustynv/pytorch:2.7-r36.4.0` をベースにした単一 Dockerfile で完結します。lerobot コミットや transformers のバージョン pin はすべて [`docker/Dockerfile`](./docker/Dockerfile) に記述されています。

```bash
git clone https://github.com/furuya02/jetson-smolvla-edge-bench.git
cd jetson-smolvla-edge-bench

# image をビルド
bash docker/build.sh

# コンテナをデーモンとして起動（sleep infinity）
bash docker/run.sh up

# シェルにアタッチ
bash docker/run.sh exec
```

## スモークテスト実行

```bash
# コンテナ内で
python3 scripts/check_versions.py
python3 scripts/load_smolvla.py
```

ホストから直接 1 回実行することも可能：

```bash
bash docker/run.sh python3 scripts/load_smolvla.py
```

## 停止

```bash
bash docker/run.sh stop
```

## ベンチマーク実行

```bash
# host から 1 回完結で実行（tegrastats による電力・温度計測込み）
bash docker/run.sh python3 scripts/bench.py --with-tegrastats

# Smoke 用（warmup 3 + iters 10）
bash docker/run.sh python3 scripts/bench.py --warmup 3 --iters 10

# 任意のパラメータ指定
bash docker/run.sh python3 scripts/bench.py --warmup 10 --iters 100 --instruction "pick up the red cube"
```

各実行は `results/bench_<timestamp>.json` を生成し、レイテンシ分布、スループット、GPU メモリピーク、tegrastats サマリ（`--with-tegrastats` 指定時）を保存します。

記事中の図を生成するには host 側で（matplotlib はコンテナに含めていない）：

```bash
python3 scripts/plot_bench.py    # PNG を results/figs/ に出力
```

## ライセンス

MIT — [LICENSE](./LICENSE) を参照。
