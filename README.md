This repository contains the artifacts and reproduction steps for [the paper 'Over the Memory Wall, Into the Instruction Wall: The New Bottleneck in GPU Data Processing'](https://arxiv.org/abs/2608.13696).

The dataset of the paper is stored in `./data`. 

# Reproduction Steps

Before you start, clone the repository and this branch:

```sh
git clone -b arxiv-artifact git@github.com:SvenHepkema/Valk.git
cd Valk
```

*If you want to only reproduce the figures and tables*, skip to step 3 (you can use the dataset stored in `./data').

*If you want to only test the Valk UI*, skip to step 4 (you can use the dataset stored in `./data').

To fully reproduce the paper:

1. Follow the instructions in **docker-env** to collect measurements on both L4 and GH200 GPUs.
2. Follow the instructions in **valk-pipeline** to convert the raw measurements into the unified dataset.
3. Follow the instructions in **paper** to reproduce the figures and tables in the paper.
4. Follow the instructions in **valk-ui** to view the unified dataset in the Valk UI.
