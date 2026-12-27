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

- **Less code, full control**: a few lines take you from raw data to a trained model. Data loaders, model, optimizer, the current batch and training results can all be inspected or changed directly.
- **No limits on PyTorch**: datasets, data loaders, models, losses, optimizers and schedulers are standard PyTorch objects. Anything PyTorch can do, you can still do directly.
- **Works with any data**: images, segmentation masks, video, audio, tables, sequences or anything else. Every step, from finding items and reading inputs and targets to splitting and sampling, is a function you can replace. Ready-made functions cover the common cases: labels from folders, file names or tables, random or predefined splits.
- **One setting per problem**: `task` sets the loss, target encoding and prediction decoding for classification, multi-label classification, regression or segmentation. A new kind of problem is a short class of your own.
- **Well-designed transforms**: item transforms act on input and target together, so an image and its mask always get the same rotation or flip; batch transforms run on the GPU; train and validation have their own pipelines, with augmentation on training data only. Prediction reuses the validation pipeline.
- **Flexible metrics**: plain functions and stateful metric objects such as TorchMetrics work out of the box, and are computed correctly over the whole validation set.
- **Extensible training loop**: callbacks hook into eight stages of training and can stop it at any point, stateful models such as RNNs are reset automatically, and a custom training step only requires overriding a single method.
- **Modern training techniques**: learning rate finder, one-cycle schedule, discriminative learning rates, layer freezing and fine-tuning, AdamW and mixed precision, alongside a live progress bar, plots of batches, predictions and losses, class-balanced sampling, model saving and loading, best-model checkpointing, early stopping and evaluation on a held-out test set.

---

## 📦 Installation

```bash
pip install nablum
```

---

## 💻 Quick Start
A folder of images with one subfolder per class, split into `train/`, `valid/` and an optional `test/`, and a pretrained ResNet:

```python
from torch import nn
from torchvision.models import resnet34
from nablum import Data, Learner, default_image_item_tfms, imagenet_norm

data = Data("my_dataset", item_tfms=default_image_item_tfms, batch_tfms=imagenet_norm)
data.show_batch()             # images with their labels

model = resnet34(weights="DEFAULT")
model.fc = nn.Linear(model.fc.in_features, len(data.train_ds.classes))   # new head for your classes

learn = Learner(model, data)
lr = learn.lr_find()
learn.fine_tune(5, lr)

learn.show_results()          # targets next to predictions
learn.predict("cat.jpg")      # ('cat', 0.97)
learn.save("model.pth")
```

```
epoch     train_loss  valid_loss  accuracy  time
0         0.5120      0.4031      0.9120    00:04
1         0.2981      0.2512      0.9510    00:04
```

`fine_tune` is built from smaller steps, and each of them can be used on its own:

```python
learn.fit_one_cycle(5, lr)                   # one-cycle learning rate schedule
learn.freeze()                               # train only the head
learn.unfreeze()                             # train the whole model
learn.fit_one_cycle(5, slice(lr / 100, lr))  # lower learning rate for the body, higher for the head
```

The head is the last child module, and models with an `encoder` (such as `segmentation_models_pytorch`) are split into the encoder and the rest. Any other split is a `splitter` function away. The same goes for everything non-standard:

```python
from torchmetrics import F1Score
from nablum import Classification, random_split, default_image_item_aug, balanced_sampler, SaveBest, EarlyStopping

data = Data("my_dataset",
            y=lambda p: p.name.split("_")[0],          # label from the file name
            task=Classification(),                     # or MultiLabel, Regression, Segmentation, your own
            split=random_split(valid_pct=0.2, test_pct=0.1),  # one folder, random 70/20/10 split
            item_tfms=default_image_item_aug,          # augmentation on train only
            sampler=balanced_sampler)                  # rare classes sampled more often

learn = Learner(model, data,
                loss_fn=nn.CrossEntropyLoss(label_smoothing=0.1),
                metrics=[F1Score(task="multiclass", num_classes=5)],
                cbs=[SaveBest("valid_loss"), EarlyStopping(patience=3)],  # keep the best epoch, stop early
                mixed_precision=True)                  # bf16 or fp16, picked for your GPU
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
