# APEX-Net

**APEX-Net: Improving extreme precipitation forecasts through spatially adaptive candidate selection**

Junjie Chen, Mingtao Zhu, Xiaojie Li, Zhanao Huang, Imran Mumtaz, Liu Yang, Yuanchang Dong, and Xi Wu

APEX-Net forecasts the probability of an extreme event at each grid cell and forecast lead. A peak-preserving encoder and a candidate generator produce candidate logits $A$. A refiner uses changes between consecutive observations to estimate a spatial gate $V$ and a nonnegative suppression magnitude $S$.

$$
Z = A - V \odot S, \qquad p = \sigma(Z).
$$

At any fixed probability threshold, the final exceedance region is a subset of the candidate region.

## Installation

Use Python 3.10 or later. The training script selects CUDA when available.

```bash
git clone https://github.com/mark1325752424-byte/APEX-Net.git
cd APEX-Net
python -m pip install -r requirements.txt
```

## Data

| Dataset | Grid | Interval | Input → forecast | Training | Validation | Test |
|---|---|---|---|---|---|---|
| `sichuan` | 101 × 101 | 1 h | 24 → 8 | 2010–2012 | 2013 | 2014 |
| `hebei` | 101 × 101 | 1 h | 24 → 8 | 2019–2021 | 2022 | 2023 |
| `chengdu` | 224 × 224 | 1 h | 24 → 8 | Jan 2023–Jun 2024 | Jul–Dec 2024 | 2025 |
| `sevir-lr` | 128 × 128 | 10 min | 12 → 12 | Jun 2017–Jun 2018 | Jul–Dec 2018 | 2019 |

Prepare the directory for the dataset you plan to use. The `--data` argument points to the parent directory.

```text
data/
├── sichuan/
│   ├── 2010.npy
│   ├── 2011.npy
│   ├── 2012.npy
│   ├── 2013.npy
│   └── 2014.npy
├── hebei/
│   └── 2019.npy … 2023.npy
├── chengdu/
│   └── 2023.npy … 2025.npy
└── sevir-lr/
    ├── CATALOG.csv
    └── data/
        └── vil/
            ├── 2017/
            ├── 2018/
            └── 2019/
```

### Hourly precipitation

Store one NumPy array per calendar year in chronological order, with shape `[hours, height, width]`. Each array contains finite hourly precipitation rates in mm/h, with 8,760 frames in a regular year and 8,784 in a leap year. The loader constructs sliding windows within each split.

| Region | Source | Latitude | Longitude | Resolution |
|---|---|---|---|---|
| Sichuan | [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) | 25°–35° N | 97°–107° E | 0.1° |
| Hebei | [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) | 35°–45° N | 110°–120° E | 0.1° |
| Chengdu | CMPA, Chengdu Meteorological Office | 29.55°–31.78° N | 102.94°–105.17° E | 0.01° |

For ERA5-Land, convert accumulated precipitation to hourly amounts before saving the arrays. For each region, the event threshold is the 95th percentile of training values at or above 0.1 mm/h.

### SEVIR-LR

Use the [SEVIR-LR](https://github.com/gaozhihan/PreDiff#datasets) catalog and HDF5 files. Each catalog entry points to `data/sevir-lr/data/<file_name>`. The `vil` array has shape `[events, 128, 128, frames]` with 24 or 25 frames at 10-minute intervals. The loader uses the first 24 frames and replaces missing code 255 with zero before computing the 95th percentile of all training VIL values.

For all four datasets, the loader standardizes inputs using the training mean and standard deviation. A target cell is positive when its observed value reaches or exceeds the training threshold.

## Training

```bash
python src/train.py --dataset sichuan --data data --output results --seed 42
```

Replace `sichuan` with `hebei`, `chengdu`, or `sevir-lr` to train on another dataset.

The model trains for 100 epochs with AdamW, a batch size of 16, a fixed learning rate of 0.001, and weight decay of 0.001. Binary cross-entropy applies to the final logits. After training, the script loads the checkpoint with the lowest validation BCE and evaluates it on the test set.

| File under `results/<dataset>/<seed>/` | Contents |
|---|---|
| `history.jsonl` | Training and validation BCE for each epoch |
| `best.pt` | Model weights, selected epoch, training statistics, and event threshold |
| `test.json` | Overall, per-lead, and per-threshold scores, candidate scores, false-alarm removal, and hit retention |

## Evaluation

To evaluate a saved checkpoint, use the same dataset, output directory, and seed.

```bash
python src/train.py --dataset sichuan --data data --output results --seed 42 --test
```

The default decision threshold is 0.50. The evaluation computes CSI, F1, AUPRC, POD, FAR, and precision for each frame, averages across forecast leads, then averages equally across sequences. AUPRC uses non-interpolated average precision with tied scores grouped together. Frames without observed events receive zero AUPRC. Ratios with a zero denominator receive zero.

## Inference

This example loads the first Sichuan test sequence and returns candidate logits, the suppression field, and final logits in a single forward pass.

```python
import torch
from src.dataset import ForecastDataset
from src.model import APEXNet

checkpoint = torch.load("results/sichuan/42/best.pt", map_location="cpu", weights_only=True)
test = ForecastDataset("data", checkpoint["dataset"], "test", checkpoint["statistics"])
model = APEXNet(test.domain.inputs, test.domain.leads)
model.load_state_dict(checkpoint["model"])
model.eval()

x, y = test[0]
with torch.inference_mode():
    a, delta, z = model(x.unsqueeze(0), return_fields=True)
    probabilities = z.sigmoid()
    prediction = probabilities >= 0.50
```

## License

[MIT](LICENSE)
