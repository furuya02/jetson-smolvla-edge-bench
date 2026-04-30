# jetson-smolvla-edge-bench

Edge inference benchmark of the SmolVLA model on NVIDIA Jetson AGX Orin (32GB) using PyTorch.

This repository accompanies a Developers.IO article (Japanese) that measures the inference latency, throughput, power draw, and thermal behavior of [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) on the Jetson AGX Orin platform — establishing a baseline before TensorRT optimization.

> 日本語版は [README.ja.md](./README.ja.md) を参照してください。

## Status

The Docker setup, smoke test, and benchmark scripts are all working. Article writeup is in progress.

| Power mode | Median latency | Throughput | GPU power | CPU power |
|---|---|---|---|---|
| MODE_30W | 972.3 ms | 1.03 Hz | 4.71 W | 1.13 W |
| MAXN | 739.2 ms | 1.35 Hz | 5.77 W | 2.35 W |

Full results with tegrastats traces are stored in `results/` (gitignored).

## Target environment

| Item | Value |
|---|---|
| Hardware | Jetson AGX Orin 32GB |
| OS | Ubuntu 22.04 (JetPack 6.2.1) |
| CUDA | 12.x |
| Python | 3.10 |
| PyTorch | Jetson wheel for JetPack 6 |
| Model | `lerobot/smolvla_base` |

## Setup (Docker)

The reproducible setup uses a single Dockerfile based on `dustynv/pytorch:2.7-r36.4.0`. All version pins (lerobot commit, transformers, etc.) are baked into [`docker/Dockerfile`](./docker/Dockerfile).

```bash
git clone https://github.com/furuya02/jetson-smolvla-edge-bench.git
cd jetson-smolvla-edge-bench

# Build the image
bash docker/build.sh

# Start the container as a daemon (sleep infinity)
bash docker/run.sh up

# Attach to it
bash docker/run.sh exec
```

## How to run the smoke test

```bash
# inside the container
python3 scripts/check_versions.py
python3 scripts/load_smolvla.py
```

Or as a one-shot from the host:

```bash
bash docker/run.sh python3 scripts/load_smolvla.py
```

## How to stop

```bash
bash docker/run.sh stop
```

## How to run the benchmark

```bash
# from the host: one-shot run with tegrastats power/temperature sampling
bash docker/run.sh python3 scripts/bench.py --with-tegrastats

# Quick smoke run (3 warmup + 10 measure)
bash docker/run.sh python3 scripts/bench.py --warmup 3 --iters 10

# Custom run (override defaults)
bash docker/run.sh python3 scripts/bench.py --warmup 10 --iters 100 --instruction "pick up the red cube"
```

Each run writes `results/bench_<timestamp>.json` with the latency distribution, throughput, peak GPU memory, and the tegrastats summary (when `--with-tegrastats` is passed).

To produce the figures shown in the writeup, run the plotting script on the host (matplotlib is not in the container):

```bash
python3 scripts/plot_bench.py    # writes PNGs to results/figs/
```

## License

MIT — see [LICENSE](./LICENSE).
