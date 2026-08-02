# ====================================================
#
# Settings
#
# ====================================================

BUILD_CUDA_ARCH=90
CONTAINER_IMAGE_STORE=/mnt/scratch/maximus-project/container-images/$(shell uname -m)

# ====================================================
#
# Docker names
#
# ====================================================

BASE_IMAGE_NAME=maximus-base
BUILD_CONTEXT_DIR=.. 
DIP=maximus-dependency
EIP=maximus-environment

# ====================================================
#
# Phony Commands
#
# ====================================================

.PHONY: all docker-reset clean base-image $(DIP)-% $(EIP)-cpu $(EIP)-gpu 

all: $(EIP)-cpu $(EIP)-gpu 

docker-reset:
	# For some reason this is sometimes needed on SGS cluster
	systemctl --user daemon-reload
	systemctl --user restart docker

clean:
		docker image rm -f \
			$(BASE_IMAGE_NAME) \
			$(DIP)-arrow \
			$(DIP)-taskflow \
			$(DIP)-cudf \
			$(DIP)-faiss \
			$(DIP)-caliper \
			$(EIP)-cpu \
			$(EIP)-gpu || true

# ====================================================
#
# Build Commands
#
# ====================================================

BASE_IMAGE_CPU=ubuntu:24.04
BASE_IMAGE_GPU=nvidia/cuda:13.0.3-devel-ubuntu24.04

# Base
$(BASE_IMAGE_NAME):
	docker build -t $(BASE_IMAGE_NAME) --build-arg BASE_IMAGE=$(TARGET_BASE_IMAGE) --build-arg BUILD_CUDA_ARCH=$(BUILD_CUDA_ARCH) --build-arg USE_GPU=$(USE_GPU) -f Dockerfile.base $(BUILD_CONTEXT_DIR)

# Dependencies
$(DIP)-%: dependencies/Dockerfile.% $(BASE_IMAGE_NAME)
	docker build -t $@ -f $< $(BUILD_CONTEXT_DIR)

# Configurations of maximus environment images

# cpu: Bare bones, quick build
build-$(EIP)-cpu: TARGET_BASE_IMAGE=$(BASE_IMAGE_CPU)
build-$(EIP)-cpu: USE_GPU=False
build-$(EIP)-cpu: environments/Dockerfile.cpu $(BASE_IMAGE_NAME) $(DIP)-arrow $(DIP)-taskflow
	docker build -t $(EIP)-cpu -f $< $(BUILD_CONTEXT_DIR)

# gpu: Includes all the dependencies for GPU builds
build-$(EIP)-gpu: TARGET_BASE_IMAGE=$(BASE_IMAGE_GPU) 
build-$(EIP)-gpu: USE_GPU=True
build-$(EIP)-gpu: environments/Dockerfile.gpu $(BASE_IMAGE_NAME) $(DIP)-arrow $(DIP)-taskflow $(DIP)-cudf $(DIP)-caliper
	docker build -t $(EIP)-gpu -f $< $(BUILD_CONTEXT_DIR)

# ====================================================
#
# Store & Load Commands
#
# ====================================================

store-$(EIP)-cpu: 
	docker save -o $(CONTAINER_IMAGE_STORE)/$(EIP)-cpu.tar $(EIP)-cpu

store-$(EIP)-gpu: 
	docker save -o $(CONTAINER_IMAGE_STORE)/$(EIP)-gpu.tar $(EIP)-gpu

load-$(EIP)-cpu: 
	docker load -i $(CONTAINER_IMAGE_STORE)/$(EIP)-cpu.tar

load-$(EIP)-gpu: 
	docker load -i $(CONTAINER_IMAGE_STORE)/$(EIP)-gpu.tar

# ====================================================
#
# Open Commands
#
# ====================================================

open-$(EIP)-cpu: 
	docker run -it --rm -v ..:/home -w /home $(EIP)-cpu /bin/bash

# gpu: Includes all the dependencies for GPU builds
open-$(EIP)-gpu: 
	docker run -it --rm -v ..:/home -w /home --gpus all $(EIP)-gpu /bin/bash
