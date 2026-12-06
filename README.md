# CS336 Assignment 1 — Language Modeling Basics

Independent self-study implementation of byte-level BPE, a Transformer language model, AdamW, training, and text generation. The starter code and tests come from Stanford's [CS336 Assignment 1 repository](https://github.com/stanford-cs336/assignment1-basics), which hosts the assignment handout. See [LICENSE](LICENSE) for the upstream license.

## Experiments

- [Tokenizer experiment report](reports/tokenizer_experiment_report.md) covers training memory, encoding throughput, and cross-domain compression.
- [Language model experiment log](experiment_log.md) records training settings and ablations. The [loss curves](outputs/figs/fig1_main_loss.png) and [generation sample](outputs/samples/generate-full-327m.txt) are included.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


Run the suite on Linux or WSL. The tokenizer and tokenized export tests use the Unix `resource` module.

```sh
uv run --locked pytest
```

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```
