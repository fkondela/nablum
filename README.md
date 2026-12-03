<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fkondela/nablum/main/assets/logo_dark.svg?v=2">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/fkondela/nablum/main/assets/logo_light.svg?v=2">
    <img alt="Nablum Logo" src="https://raw.githubusercontent.com/fkondela/nablum/main/assets/logo_light.svg?v=2" width="500">
  </picture>
</div>

---

<div align="center">
  <p><strong>An open-source deep learning library built on PyTorch.</strong></p>

  [![PyPI - Version](https://img.shields.io/pypi/v/nablum?style=flat-square&color=blue)](https://pypi.org/project/nablum/)
  [![Python](https://img.shields.io/badge/python-3.9+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
  [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](https://github.com/fkondela/nablum/blob/main/LICENSE)
</div>

---

## ∇ About Nablum
Nablum is a training library built on top of PyTorch. It speeds up the whole process, from loading data to training, evaluation and prediction, and adds features that make training easier and more effective, while keeping direct access to PyTorch at every step.

- **Less code, full control**: a few lines take you from raw data to a trained model. Everything underneath is plain PyTorch and easy to reach: data loaders, model, optimizer, the current batch and training results can all be inspected or changed directly.
- **No limits on PyTorch**: datasets, data loaders, models, losses and optimizers are standard PyTorch objects. Anything PyTorch can do, you can still do directly.
- **Works with any data**: images, segmentation masks, video, audio, tables, sequences or anything else. Every step, from finding items and reading inputs and targets to splitting and sampling, is a function you can replace, so data can come from any source and take any shape. Ready-made functions cover the common cases.
- **Well-designed transforms**: loading and transforming data are separate steps. Item transforms act on input and target together, so an image and its mask always get the same rotation or flip; batch transforms run on the GPU; train and test have their own pipelines, with augmentation on training data only. Prediction reuses the test pipeline, so new data is prepared exactly like the test set.
- **Flexible metrics**: plain functions and stateful metric objects such as TorchMetrics work out of the box, and are computed correctly over the whole test set.
- **Extensible training loop**: callbacks hook into eight stages of training, stateful models such as RNNs are reset automatically, and a custom training step only requires overriding a single method.
- **Built-in tooling**: learning rate finder, live progress bar with time estimates, class-balanced sampling, prediction decoding, and model saving and loading, with more training features on the way.

---

## 📦 Installation

```bash
pip install nablum
```

---

## 💻 Quick Start
A folder of images with one subfolder per class, split into `train/` and `valid/`:

```python
from torchvision.models import resnet18
from nablum import Data, Learner, default_image_item_tfms

data = Data("my_dataset", item_tfms=default_image_item_tfms)
model = resnet18(num_classes=len(data.train_ds.classes))

learn = Learner(model, data)
lr = learn.lr_find()
learn.fit(5, lr=lr)

learn.predict("cat.jpg")      # ('cat', 0.97)
learn.save("model.pth")
```

```
epoch     train_loss  test_loss  accuracy  time
0         0.5120      0.4031     0.9120    00:04
1         0.2981      0.2512     0.9510    00:04
```

Anything non-standard is one argument away:

```python
from torch import nn
from torchmetrics import F1Score
from nablum import Data, Learner, random_split, default_image_item_aug, balanced_sampler

data = Data("my_dataset",
            y=lambda p: p.name.split("_")[0],          # label from the file name
            split=random_split(0.8),                   # one folder, random 80/20 split
            item_tfms=default_image_item_aug,          # augmentation on train only
            sampler=balanced_sampler)                  # rare classes sampled more often

learn = Learner(model, data,
                loss_fn=nn.CrossEntropyLoss(label_smoothing=0.1),
                metrics=[F1Score(task="multiclass", num_classes=5)])
```

---

## 📚 Documentation
Full documentation coming soon.

---

## 🗺️ Status
Nablum is in early development (alpha). The API may still change.

---

## 📄 License
Apache 2.0. See [LICENSE](https://github.com/fkondela/nablum/blob/main/LICENSE).
