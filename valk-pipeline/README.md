To convert the raw measurements into the unified dataset, follow the next steps:

1. Enter pixi shell (if you don't have pixi, follow steps in main README.md).
```bash
pixi shell
```
2. We assume you have one or more result directories produced with Maximus (e.g. results-l4 and results-gh200)
3. Extract: parse each benchmark directory on its own into a set of parquet files, plus a catalog of every directory's metadata. NOTE: For the extraction, [Nsight Compute](https://docs.nvidia.com/nsight-compute/index.html) needs to be installed on the machine, as the script uses a package that is only bundled with Nsight Compute.
```sh
mkdir extracted-data
./extract.py ./results-l4,./results-gh200 ./extracted-data
```
4. Combine: group the extracted directories into measurement sets and reconcile the default/nsys/ncu/ncu_roofline variants of each into one dataset
```sh
mkdir combined-data
./combine.py ./extracted-data ./combined-data
```
5. Postprocess the parquet files (this creates aliases and new metrics derived from the raw metrics stored in the parquet files in the previous step)
```sh
./postprocess.py ./combined-data ./unified-dataset
```
6. You can use `./unified-dataset` to reproduce the paper figures and tables, or to visualize the dataset with the Valk UI.
