# Artifacts

`paper/report.pdf` is a pdf that shows each figure in the paper for every measured scale factor and benchmark.

`data/` contains all of the data for all figures and tables in the paper.

# Reproducing figures and tables

1. Make sure pixi is [installed](https://pixi.prefix.dev/latest/installation/).

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

2. Enter a pixi shell:

```bash
pixi shell
```

3. Reproduce graphs:

```bash
./paper/paper.py ./data/profiling/ paper/ all
./paper/ridgeline.py ./data/clock-sweep/ paper/ all
```

# Reproducing measurements

To reproduce the paper's measurements, follow the benchmarking steps in [Maximus](https://gitlab.inf.ethz.ch/PUB-SYSTEMS/eth-dataprocessing/Maximus/-/tree/b4d0fa2a96f059197411f1b73420d3aa3f8402a4) commit b4d0fa2a. 

Then follow the steps in `valk-pipeline`.
