# D3Opt

D3Opt learns a risk-conditioned diffusion prior from constraint-only data and
uses particle Feynman--Kac correction for derivative-free objective
optimization.

## Structure

    configs/             Data-generation, training, and FKC settings
    data/                Training-data loader
    guided_diffusion/    Diffusion models and FKC samplers
    scripts/             Data-generation and training commands
    util/                Task definitions and constraint-only generators



## Installation

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[test]"

## Data generation

    python -m scripts.generate_constraint_only_data --task linear_n8

    python -m scripts.generate_constraint_only_data \
      --task cced_vpe_10 \
      --config configs/data_generation/constraint_only/cced_vpe_10_continuous_relaxed_rejection.yaml

    python -m scripts.generate_constraint_only_data --task waveform_16_3

## Training

    python -m scripts.train_diffusion \
      --config configs/training/constraint_only/linear_n8.yaml

Replace the configuration path with the CCED or waveform training YAML for the
other tasks.


