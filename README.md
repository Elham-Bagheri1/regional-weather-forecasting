# Regional Weather Forecasting with High-Resolution Analysis Data

This repository provides code to train and evaluate a spatiotemporal Transformer for regional weather forecasting using high-resolution analysis data.

## Requirements

Python 3.9 or newer is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

GRIB2 support requires `cfgrib` and `eccodes`:

```bash
conda install -c conda-forge eccodes cfgrib
```

## Installation

```bash
git clone https://github.com/Elham-Bagheri1/regional-weather-forecasting.git
cd regional-weather-forecasting
pip install -r requirements.txt
```

## Data

Training and evaluation use public high-resolution analysis data from NOAA’s Unrestricted Mesoscale Analysis (URMA) dataset.

## Configuration

All runtime settings are defined in `config.py`.

## Training and Evaluation

Run the full pipeline:

```bash
python train_pipeline.py
```

This script performs training on the training split, validation during training, and testing on the held-out test split. Outputs, including test predictions, are saved according to the paths defined in `config.py`.

## Trained Weights

Model weights corresponding to this configuration are provided under the `weights/` directory.

## Author

Elham Bagheri
