# How to clone Maximus

1. Clone maximus and checkout the paper commit.
	```sh
    git clone git@gitlab.inf.ethz.ch:PUB-SYSTEMS/eth-dataprocessing/Maximus.git
    cd Maximus
    git checkout 1efa1158d893743c8274e99dfbc06bd8e254ae47
	```
2. Copy this folder into Maximus.
	```sh
    cp <path>/docker-env <path>/Maximus -r
	```

3. Enter the copied directory.
	```sh
    cd <path>/Maximus/docker-env
	```

# How to create and open a Docker container for Maximus (CPU and GPU)

1. Create a docker image as an environment for Maximus. 
	```sh
    make build-maximus-environment-gpu 
    ```

2. Open the environment.
	```sh
    make open-maximus-environment-gpu
    ```

3. You are now in the Maximus environment. 

# How to build Maximus in the docker container

1. Create and enter a build directory.
	```sh
    mkdir build
    cd build
    ```

2. Compile Maximus:
	```sh
    mkdir build
    cd build
    cmake ../ -DCMAKE_BUILD_TYPE=Release -DMAXIMUS_WITH_BENCHMARKS=ON -DMAXIMUS_WITH_GPU=ON -DMAXIMUS_WITH_PROFILING=ON -DMAXIMUS_WITH_BENCHMARKS=ON -DMAXIMUS_WITH_TESTS=ON -DCMAKE_PREFIX_PATH="/usr/local/arrow_install;/usr/local/taskflow_install;/usr/local/cudf_install;/usr/local/caliper_install" -DCMAKE_INSTALL_PREFIX="/usr/local/maximus_install"
    make -j
    ```

3. You have now compiled Maximus.

# How to collect measurements with Maximus

1. Generate csv files for TPC-H, the Maximus repository has a script for this if needed.
2. Run the following command, with --datasets-path set to your dataset location.
    ```sh
    cd build
    mkdir ../results
    ../tpch-scripts/tpch.py ../results -sf 1,3,10,30 --datasets-path DATASETS_PATH
    ```

