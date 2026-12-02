---
license: apache-2.0
tags:
  - mass-spectrometry
  - metabolomics
  - spectrum-embedding
---

# UltraMS Unsupervised

UltraMS Unsupervised is a general-purpose MS/MS encoder for spectrum embeddings, similarity comparisons, and downstream fine-tuning. It returns a normalized spectrum-level CLS embedding and can also return embeddings for individual fragment peaks.

Training on [UltraMSdata](https://huggingface.co/datasets/dsadd4/UltraMSdata) began with 5 epochs of masked peak reconstruction, followed by 5 epochs with retention-time prediction and 11 epochs with joint retention-time and ion-mode prediction. Both adaptation stages continued masked peak reconstruction and used retention times from UltraMSdata. The joint stage used its ion-mode-balanced subset.

| Output | Value |
| --- | --- |
| Embedding dimension | 1024 |
| Maximum spectral peaks | 150 |
| Python model name | `"unsupervised"` |

`model.pt` contains model weights and inference configuration and can be loaded with UltraMS 0.3.2.

```bash
python -m pip install ultrams
```

```python
from ultrams import UltraMS

model = UltraMS.from_pretrained("unsupervised")
embedding = model.encode(
    mz=[100.1, 121.1, 150.0], intensity=[20, 100, 35], precursor_mz=301.2
).embedding
print(embedding.shape)  # (1024,)
```

Supply measured spectral peak `m/z` and intensity arrays plus precursor-ion `m/z`. UltraMS requires at least three spectral peaks with positive `m/z`, normalizes intensities by their maximum when positive, and retains the 150 most intense spectral peaks when needed. See the [input format](https://github.com/Dsadd4/UltraMS/blob/main/docs/data-format.md), [model selection](https://github.com/Dsadd4/UltraMS/blob/main/docs/model-selection.md), and [PyTorch fine-tuning example](https://github.com/Dsadd4/UltraMS/blob/main/examples/pytorch_finetune.py).

Use `return_peaks=True` in `model.encode(...)` to obtain final encoder embeddings aligned with the retained spectral peaks. The three released checkpoints are in the [UltraMS model family](https://huggingface.co/collections/dsadd4/ultrams-6ab4cfaa860cbbd1f9a6b9b6).
