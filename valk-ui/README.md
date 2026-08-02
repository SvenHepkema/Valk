# How to use the UI

1. Enter valk-ui directory.
```sh 
cd valk-ui
```

2. Partition the experiment data for the web server. Ensure that you have the [polars](https://docs.pola.rs/user-guide/getting-started/) python package is installed.
```sh 
./partition.py --source ../data/ --out site/data/ --version-id over-the-memory-wall-into-the-instruction-wall --version-name "Over the Memory Wall, Into the Instruction Wall" --baseline-gpu l4 --description "Artifact dataset for VLDB 2027 paper submission: 'Over the Memory Wall, Into the Instruction Wall: The New Bottleneck in GPU Data Processing'" --date 01-08-2026
```

3. Enter the website directory.
```sh 
cd site
```

4. Run a static webserver to serve the Valk site.
```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

5. Then in a browser open: 'http://localhost:8000/index.html'
