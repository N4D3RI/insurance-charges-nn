# Insurance Charge Predictor

[![checks](https://github.com/N4D3RI/insurance-charges-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/N4D3RI/insurance-charges-nn/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Predicts someone's yearly medical insurance charges from six facts about them, using a neural network small enough to print on a page.

![Overview](docs/overview.png)

## Small won

I compared four networks on validation data. The smallest, one layer of 16 units and 161 parameters in total, beat every larger one, including one 70 times its size. With about 1,070 rows to learn from, the extra capacity only found noise.

| On the test set | Average error | R² |
| --- | --- | --- |
| Predict the average | $9,593 | 0.00 |
| Linear regression | $4,181 | 0.78 |
| Random forest | **$2,554** | 0.86 |
| **Neural network** | $2,754 | **0.87** |

The random forest has the lower average error and the network has the better R². On a table this small, I would call it a draw.

## What drives the price

Smoking, by a wide margin. Smokers average $32,050 a year against $8,434 for everyone else. Age comes second and BMI third. Region and sex barely register.

## Run it

```bash
git clone https://github.com/N4D3RI/insurance-charges-nn.git
cd insurance-charges-nn
pip install -r requirements.txt
python train_insurance_nn.py
```

About two minutes on a laptop. It rebuilds every number and chart here. Use Python 3.11 or 3.12 for the pinned TensorFlow.

## Limits

Some people cost far more than these six facts can explain, because a diagnosis is not one of them. A bigger network will not fix that. Better data would.

[Full writeup](docs/WRITEUP.md) covers the training setup and charts.

**Stack:** TensorFlow, Keras, scikit-learn

**Data:** the public medical cost dataset, 1,338 records, under its own terms. Code is [MIT](LICENSE).
