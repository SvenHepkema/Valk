To convert the raw measurements into the unified dataset, follow the next steps:

1. We assume you have the directories `./results-l4` and `./results-gh200`, produced from following the instructions in **docker-env**.
2. Process the raw measurements files into parquet files: 
```sh
mkdir parquet-data
./main.py ./results-l4,./results-gh200 ./parquet-data
```
3. Process the parquet files into the unified dataset:
```sh
./postprocess.py --source ./parquet-data --out ./unified-dataset
```
4. You can use `./unified-dataset` to reproduce the paper figures and tables, or to visualize the dataset with the Valk UI.

