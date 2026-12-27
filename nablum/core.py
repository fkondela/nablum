import copy
import math
import random
import re
from collections import Counter
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.transforms import v2
from timeit import default_timer as timer
from PIL import Image
import matplotlib.pyplot as plt
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix
from fastprogress.fastprogress import master_bar, progress_bar
from fastprogress.core import format_time


IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def get_image_files(path):
    return sorted(p for p in Path(path).rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.tif', '.tiff'))


def open_image(p):
    img = Image.open(p).convert('RGB')
    return v2.ToDtype(torch.float32, scale=True)(v2.ToImage()(img))


def show_image(ax, x):
    ax.imshow(x.permute(1, 2, 0).clamp(0, 1))


default_image_item_tfms = (
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
)

default_image_item_aug = (
    v2.Compose([v2.Resize(224), v2.RandomCrop(224), v2.RandomHorizontalFlip(), v2.RandomRotation(10)]),
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
)

imagenet_norm = v2.Normalize(*IMAGENET_STATS)


def parent_label(p):
    return p.parent.name


def no_label(p):
    return 0


class regex_label:
    def __init__(self, pattern):
        self.pattern = pattern

    def __call__(self, p):
        return re.search(self.pattern, p.name).group(1)


class col_reader:
    def __init__(self, df, col, fn_col='image', delim=None):
        values = df[col].str.split(delim) if delim else df[col]
        self.values = dict(zip(df[fn_col], values))

    def __call__(self, p):
        return self.values[p.name]


def folder_split(items):
    train = [p for p in items if p.parent.parent.name == 'train']
    valid = [p for p in items if p.parent.parent.name in ('valid', 'val')]
    test = [p for p in items if p.parent.parent.name == 'test']
    if not valid:
        return train, test
    return train, valid, test


def random_split(valid_pct=0.2, test_pct=0.0, seed=42):
    def split(items):
        items = random.Random(seed).sample(items, len(items))
        n_test = int(len(items) * test_pct)
        n_valid = int(len(items) * valid_pct)
        test = items[:n_test]
        valid = items[n_test:n_test + n_valid]
        train = items[n_test + n_valid:]
        return (train, valid, test) if test else (train, valid)
    return split


def col_split(df, col='split', fn_col='image'):
    part = dict(zip(df[fn_col], df[col]))

    def split(items):
        train = [p for p in items if part.get(p.name) == 'train']
        valid = [p for p in items if part.get(p.name) in ('valid', 'val')]
        test = [p for p in items if part.get(p.name) == 'test']
        return train, valid, test
    return split


def func_split(is_valid):
    def split(items):
        train = [p for p in items if not is_valid(p)]
        valid = [p for p in items if is_valid(p)]
        return train, valid
    return split


def file_split(fname):
    names = set(Path(fname).read_text().splitlines())
    return func_split(lambda p: p.name in names)


def index_split(valid_idx):
    valid_idx = set(valid_idx)

    def split(items):
        train = [p for i, p in enumerate(items) if i not in valid_idx]
        valid = [p for i, p in enumerate(items) if i in valid_idx]
        return train, valid
    return split


def mask_split(mask):
    def split(items):
        train = [p for p, is_valid in zip(items, mask) if not is_valid]
        valid = [p for p, is_valid in zip(items, mask) if is_valid]
        return train, valid
    return split


def balanced_sampler(ds):
    labels = [ds.y(p) for p in ds.items]
    counts = Counter(labels)
    weights = [1 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def as_list(y):
    return [y] if isinstance(y, str) else list(y)


class ItemsDataset(Dataset):
    def __init__(self, items, x, y, task, item_tfms):
        self.items = items
        self.x = x
        self.y = y
        self.task = task
        self.classes = task.classes
        self.item_tfms = item_tfms

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        x, y = self.x(item), self.task.encode(self.y(item))
        if self.item_tfms:
            x, y = self.item_tfms(x, y)
        return x, y


class Data:
    def __init__(self, path, get_items=get_image_files, x=open_image, y=parent_label,
                 item_tfms=None, batch_tfms=None, split=folder_split, task=None,
                 batch_size=32, show_x=show_image, **dl_kwargs):
        self.path = path
        self.get_items = get_items
        self.x = x
        self.y = y
        self.item_tfms = item_tfms
        self.batch_tfms = batch_tfms
        self.split = split
        self.task = task or Classification()
        self.batch_size = batch_size
        self.show_x = show_x
        self.dl_kwargs = dl_kwargs

        self.make_datasets()
        self.make_dataloaders()

    @classmethod
    def from_dls(cls, train_dl, valid_dl, test_dl=None, task=None, classes=None, show_x=show_image):
        data = cls.__new__(cls)
        data.train_dl, data.valid_dl, data.test_dl = train_dl, valid_dl, test_dl
        data.train_batch_tfms = data.valid_batch_tfms = None
        data.task = task or Classification()
        data.task.classes = classes
        data.show_x = show_x
        return data

    def make_datasets(self):
        items = self.get_items(self.path)

        parts = self.split(items)
        train_items, valid_items = parts[0], parts[1]
        test_items = parts[2] if len(parts) > 2 else []

        all_items = train_items + valid_items + test_items
        self.task.setup(self.y(p) for p in all_items)

        t = self.item_tfms
        train_item, valid_item = t if isinstance(t, tuple) else (t, t)
        self.train_ds = ItemsDataset(train_items, self.x, self.y, self.task, train_item)
        self.valid_ds = ItemsDataset(valid_items, self.x, self.y, self.task, valid_item)
        self.test_ds = ItemsDataset(test_items, self.x, self.y, self.task, valid_item) if test_items else None

        t = self.batch_tfms
        self.train_batch_tfms, self.valid_batch_tfms = t if isinstance(t, tuple) else (t, t)

    def make_dataloaders(self):
        kwargs = dict(self.dl_kwargs)
        for key in ('sampler', 'batch_sampler'):
            if callable(kwargs.get(key)):
                kwargs[key] = kwargs[key](self.train_ds)
        self.eval_kwargs = {k: v for k, v in kwargs.items()
                            if k not in ('sampler', 'batch_sampler', 'drop_last')}

        if 'batch_sampler' not in kwargs:
            kwargs['batch_size'] = self.batch_size
            kwargs['shuffle'] = kwargs.get('sampler') is None

        self.train_dl = DataLoader(dataset=self.train_ds, **kwargs)
        self.valid_dl = DataLoader(dataset=self.valid_ds, batch_size=self.batch_size,
                                   shuffle=False, **self.eval_kwargs)
        self.test_dl = DataLoader(dataset=self.test_ds, batch_size=self.batch_size,
                                  shuffle=False, **self.eval_kwargs) if self.test_ds else None

    def make_test_dl(self, items, with_labels=True):
        y, task = (self.y, self.task) if with_labels else (no_label, Task())
        ds = ItemsDataset(items, self.x, y, task, self.valid_ds.item_tfms)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False, **self.eval_kwargs)

    def show(self, ax, x, y, conf=None):
        self.show_x(ax, x)
        self.task.show_y(ax, y)
        ax.text(0.5, -0.05, conf, transform=ax.transAxes, ha='center', va='top')
        ax.axis('off')

    def show_batch(self, n=9):
        X, y = next(iter(self.train_dl))
        n = min(n, len(X))
        rows = math.ceil(n / 3)
        fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis('off')
        for ax, x, target in zip(axes.flat, X[:n], y[:n]):
            self.show(ax, x, target)
        plt.tight_layout()
        plt.show()


def body_head(model):
    if hasattr(model, 'encoder'):
        rest = [m for name, m in model.named_children() if name != 'encoder']
        return [model.encoder, nn.ModuleList(rest)]
    children = list(model.children())
    if len(children) < 2:
        return [model]
    return [nn.ModuleList(children[:-1]), children[-1]]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(b, device):
    if isinstance(b, (list, tuple)):
        return type(b)(to_device(o, device) for o in b)
    if isinstance(b, dict):
        return {k: to_device(v, device) for k, v in b.items()}
    return b.to(device) if hasattr(b, 'to') else b


def metric_name(m):
    return getattr(m, '__name__', type(m).__name__)


def maybe_item(v):
    try:
        return v.item()
    except Exception:
        return v


def accuracy(preds, y):
    return (preds.argmax(dim=1) == y).float().mean().item()


def accuracy_multi(preds, y, thresh=0.5):
    return ((preds.sigmoid() > thresh) == y.bool()).float().mean().item()


class Task:
    classes = None
    loss_fn = None
    metrics = ()

    def setup(self, ys):
        pass

    def encode(self, y):
        return y

    def decode(self, out):
        return out, None

    def show_y(self, ax, y):
        pass


class Classification(Task):
    loss_fn = nn.CrossEntropyLoss()
    metrics = (accuracy,)

    def setup(self, ys):
        self.classes = sorted(set(ys))

    def encode(self, y):
        return self.classes.index(y)

    def decode(self, out):
        probs = out.softmax(dim=0)
        i = probs.argmax().item()
        return self.classes[i], round(probs[i].item(), 4)

    def show_y(self, ax, y):
        ax.set_title(str(self.classes[y]))


class MultiLabel(Task):
    loss_fn = nn.BCEWithLogitsLoss()
    metrics = (accuracy_multi,)

    def setup(self, ys):
        self.classes = sorted({c for y in ys for c in as_list(y)})

    def encode(self, y):
        t = torch.zeros(len(self.classes))
        for c in as_list(y):
            t[self.classes.index(c)] = 1
        return t

    def decode(self, out):
        found = [(c, p) for c, p in zip(self.classes, out.sigmoid().tolist()) if p > 0.5]
        return [c for c, p in found], [round(p, 4) for c, p in found]

    def show_y(self, ax, y):
        ax.set_title(', '.join(str(c) for c, v in zip(self.classes, y) if v))


class Regression(Task):
    loss_fn = nn.MSELoss()

    def encode(self, y):
        return torch.as_tensor(y, dtype=torch.float32).reshape(-1)

    def decode(self, out):
        return out.tolist(), None

    def show_y(self, ax, y):
        ax.set_title(', '.join(f'{v:.2f}' for v in y.tolist()))


class Segmentation(Task):
    loss_fn = nn.CrossEntropyLoss()

    def encode(self, y):
        return tv_tensors.Mask(np.array(y), dtype=torch.long)

    def decode(self, out):
        probs = out.softmax(dim=0)
        return probs.argmax(dim=0), round(probs.max(dim=0).values.mean().item(), 4)

    def show_y(self, ax, y):
        ax.imshow(y, alpha=0.4, cmap='tab20', vmin=0, vmax=19, interpolation='nearest')


def nth(b, i):
    if isinstance(b, (list, tuple)):
        return type(b)(nth(o, i) for o in b)
    if isinstance(b, dict):
        return {k: nth(v, i) for k, v in b.items()}
    return b[i] if torch.is_tensor(b) else b


def forever(dl):
    while True:
        yield from dl


class NBatches:
    def __init__(self, dl, n):
        self.dl, self.n = dl, n

    def __len__(self):
        return self.n

    def __iter__(self):
        return islice(forever(self.dl), self.n)


class CancelFit(Exception):
    pass


class ProgressBar:
    def before_fit(self, learn):
        self.mb = master_bar(range(learn.epochs))
        self.mb.write(['epoch'] + learn.columns + ['time'], table=True)
        self.mb.update(0)
        self.done = 0

    def before_epoch(self, learn):
        self.i = 0
        self.pb = progress_bar(range(len(learn.train_dl)), parent=self.mb)
        self.pb.update(0)

    def after_batch(self, learn):
        self.i += 1
        self.pb.update(self.i)

    def after_epoch(self, learn):
        epoch = len(learn.results['train_loss']) - 1
        row = [str(epoch)]
        row += [f'{v:.4f}' if isinstance(v, float) else str(v)
                for v in (learn.results[c][-1] for c in learn.columns)]
        row += [format_time(learn.seconds)]
        self.mb.write(row, table=True)
        self.done += 1
        self.mb.update(self.done)


class LRFinder:
    def __init__(self, start_lr=1e-7, end_lr=10, num_it=100):
        self.start_lr = start_lr
        self.mult = (end_lr / start_lr) ** (1 / num_it)
        self.num_it = num_it
        self.avg = 0
        self.lrs, self.losses = [], []

    def before_fit(self, learn):
        self.model_state = copy.deepcopy(learn.model.state_dict())
        self.opt_state = copy.deepcopy(learn.optimizer.state_dict())
        self.dl = learn.train_dl
        self.n = len(learn.batch_losses)
        learn.train_dl = NBatches(self.dl, self.num_it)
        for g in learn.optimizer.param_groups:
            g['lr'] = self.start_lr
        self.sched = torch.optim.lr_scheduler.ExponentialLR(learn.optimizer, gamma=self.mult)

    def after_batch(self, learn):
        i = len(self.losses)
        self.avg = 0.98 * self.avg + 0.02 * learn.loss.item()
        loss = self.avg / (1 - 0.98 ** (i + 1))
        self.lrs.append(self.sched.get_last_lr()[0])
        self.losses.append(loss)
        self.sched.step()
        if i + 1 == self.num_it or loss > 4 * min(self.losses) or math.isnan(loss):
            raise CancelFit()

    def after_fit(self, learn):
        learn.model.load_state_dict(self.model_state)
        learn.optimizer.load_state_dict(self.opt_state)
        learn.train_dl = self.dl
        del learn.batch_losses[self.n:]


class OneCycle:
    def __init__(self, lr, pct_start=0.3):
        self.lr = lr
        self.pct_start = pct_start

    def before_fit(self, learn):
        self.sched = torch.optim.lr_scheduler.OneCycleLR(
            learn.optimizer, max_lr=learn.group_lrs(self.lr),
            total_steps=learn.epochs * len(learn.train_dl),
            pct_start=self.pct_start)

    def after_batch(self, learn):
        self.sched.step()


def is_better(metric, value, best, lower=None):
    if best is None:
        return True
    if lower is None:
        lower = 'loss' in metric
    return value < best if lower else value > best


class SaveBest:
    def __init__(self, metric='valid_loss', path='best.pth', lower=None):
        self.metric = metric
        self.path = path
        self.lower = lower
        self.best = None

    def after_epoch(self, learn):
        value = learn.results[self.metric][-1]
        if is_better(self.metric, value, self.best, self.lower):
            self.best = value
            learn.save(self.path)

    def after_fit(self, learn):
        if self.best is not None:
            learn.load(self.path)


class EarlyStopping:
    def __init__(self, metric='valid_loss', patience=3, lower=None):
        self.metric = metric
        self.patience = patience
        self.lower = lower
        self.best = None
        self.wait = 0

    def after_epoch(self, learn):
        value = learn.results[self.metric][-1]
        if is_better(self.metric, value, self.best, self.lower):
            self.best = value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                raise CancelFit()


class Learner:
    def __init__(self, model, data, loss_fn=None, opt_fn=torch.optim.AdamW,
                 lr=0.001, metrics=None, cbs=(), device=None,
                 splitter=body_head, mixed_precision=False):

        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = device
        self.model = model.to(self.device)

        self.data = data
        self.train_dl, self.valid_dl = data.train_dl, data.valid_dl
        self.train_batch_tfms, self.valid_batch_tfms = data.train_batch_tfms, data.valid_batch_tfms
        self.classes = data.task.classes

        if loss_fn is None:
            loss_fn = data.task.loss_fn
        if metrics is None:
            metrics = data.task.metrics

        self.loss_fn = loss_fn
        self.opt_fn = opt_fn
        self.lr = lr
        self.groups = splitter(self.model)
        params = [list(g.parameters()) for g in self.groups]
        known = {id(p) for ps in params for p in ps}
        self.extra = [p for p in self.model.parameters() if id(p) not in known]
        params[0] += self.extra
        self.optimizer = self.opt_fn([{'params': ps} for ps in params], lr=self.lr)

        self.mixed_precision = mixed_precision and self.device == 'cuda'
        bf16 = self.mixed_precision and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.mixed_precision and not bf16)

        self.metrics = list(metrics)
        for m in self.metrics:
            if hasattr(m, 'to'):
                m.to(self.device)
        self.columns = ['train_loss', 'valid_loss'] + [metric_name(m) for m in self.metrics]
        self.results = {c: [] for c in self.columns}
        self.batch_losses = []
        self.cbs = [ProgressBar()] + list(cbs)

    def run_cbs(self, event):
        for cb in self.cbs:
            f = getattr(cb, event, None)
            if f:
                f(self)

    def one_batch(self, X, y):
        self.X, self.y = to_device((X, y), self.device)
        if self.train_batch_tfms:
            self.X, self.y = self.train_batch_tfms(self.X, self.y)
        self.run_cbs('before_batch')
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.mixed_precision):
            self.preds = self.model(self.X)
            self.loss = self.loss_fn(self.preds, self.y)
        self.run_cbs('after_loss')
        self.optimizer.zero_grad()
        self.scaler.scale(self.loss).backward()
        self.run_cbs('before_step')
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.run_cbs('after_batch')

    def train_step(self):
        self.model.train()
        if hasattr(self.model, 'reset'):
            self.model.reset()
        train_loss = 0
        for X, y in self.train_dl:
            self.one_batch(X, y)
            train_loss += self.loss.item()
            self.batch_losses.append(self.loss.item())
        return train_loss / len(self.train_dl)

    def get_preds(self, dl=None):
        if dl is None:
            dl = self.valid_dl
        self.model.eval()
        if hasattr(self.model, 'reset'):
            self.model.reset()
        all_preds, all_y = [], []
        with torch.inference_mode():
            for X, y in dl:
                X, y = to_device((X, y), self.device)
                if self.valid_batch_tfms:
                    X, y = self.valid_batch_tfms(X, y)
                all_preds.append(self.model(X))
                all_y.append(y)
        return all_preds, all_y

    def evaluate(self, dl=None):
        all_preds, all_y = self.get_preds(dl)

        valid_loss = 0
        for p, y in zip(all_preds, all_y):
            valid_loss += self.loss_fn(p, y).item()
        scores = {'valid_loss': valid_loss / len(all_preds)}

        for m in self.metrics:
            if hasattr(m, 'update'):
                m.reset()
                for p, y in zip(all_preds, all_y):
                    m.update(p, y)
                scores[metric_name(m)] = maybe_item(m.compute())
            else:
                preds, y = torch.cat(all_preds), torch.cat(all_y)
                scores[metric_name(m)] = maybe_item(m(preds, y))
        return scores

    def group_lrs(self, lr):
        n = len(self.groups)
        if not isinstance(lr, slice):
            return [lr] * n
        if n == 1:
            return [lr.stop]
        return [lr.start * (lr.stop / lr.start) ** (k / (n - 1)) for k in range(n)]

    def freeze(self):
        for g in self.groups[:-1]:
            for m in g.modules():
                is_bn = isinstance(m, nn.modules.batchnorm._BatchNorm)
                for p in m.parameters(recurse=False):
                    p.requires_grad_(is_bn)
        for p in self.extra:
            p.requires_grad_(False)

    def unfreeze(self):
        self.model.requires_grad_(True)

    def fit(self, epochs, lr=None):
        if lr is None:
            lr = self.lr
        for g, v in zip(self.optimizer.param_groups, self.group_lrs(lr)):
            g['lr'] = v

        self.epochs = epochs
        self.run_cbs('before_fit')
        try:
            for _ in range(epochs):
                self.run_cbs('before_epoch')
                start = timer()
                row = {'train_loss': self.train_step()}
                row.update(self.evaluate())
                for c in self.columns:
                    self.results[c].append(row[c])
                self.seconds = timer() - start
                self.run_cbs('after_epoch')
        except CancelFit:
            pass
        self.run_cbs('after_fit')
        return self.results

    def fit_one_cycle(self, epochs, lr=None, pct_start=0.3):
        if lr is None:
            lr = self.lr
        cb = OneCycle(lr, pct_start)
        self.cbs.append(cb)
        try:
            self.fit(epochs)
        finally:
            self.cbs.remove(cb)
        return self.results

    def fine_tune(self, epochs, lr=None, freeze_epochs=1):
        if lr is None:
            lr = self.lr
        self.freeze()
        self.fit_one_cycle(freeze_epochs, lr, pct_start=0.99)
        self.unfreeze()
        if not isinstance(lr, slice):
            lr = slice(lr / 200, lr / 2)
        return self.fit_one_cycle(epochs, lr)

    def lr_find(self, start_lr=1e-7, end_lr=10, num_it=100):
        cb = LRFinder(start_lr, end_lr, num_it)
        self.cbs.append(cb)
        try:
            self.fit(1)
        finally:
            self.cbs.remove(cb)

        stairs = [1] * len(cb.losses)
        for i in range(len(cb.losses)):
            for j in range(i):
                if cb.losses[i] < cb.losses[j]:
                    stairs[i] = max(stairs[i], stairs[j] + 1)
        end = stairs.index(max(stairs))
        start = end - max(stairs)
        suggestion = cb.lrs[(start + end) // 2]

        plt.plot(cb.lrs, cb.losses)
        plt.xscale('log')
        plt.xlabel('learning rate')
        plt.ylabel('loss')
        plt.axvline(suggestion, color='red', linestyle='--')
        plt.show()
        return suggestion

    def predict(self, path, show=False):
        one = not isinstance(path, (list, DataLoader))
        if one:
            path = [path]
        if isinstance(path, list):
            path = self.data.make_test_dl(path, with_labels=False)

        task, results = self.data.task, []
        for X, y in path:
            preds = to_device(self.get_preds([(X, y)])[0][0], 'cpu')
            for i in range(len(y)):
                answer, conf = task.decode(nth(preds, i))
                if show:
                    fig, ax = plt.subplots()
                    self.data.show(ax, nth(X, i), task.encode(answer), conf)
                    plt.show()
                results.append((answer, conf))
        return results[0] if one else results

    def show_results(self, dl=None, n=4):
        data, ds = self.data, (dl or self.valid_dl).dataset
        idx = random.sample(range(len(ds)), min(n, len(ds)))
        results = self.predict(DataLoader(Subset(ds, idx), batch_size=len(idx)))

        fig, axes = plt.subplots(len(idx), 2, figsize=(6, 3 * len(idx)), squeeze=False)
        fig.suptitle('target | prediction')
        for (left, right), i, (answer, conf) in zip(axes, idx, results):
            x, target = ds[i]
            data.show(left, x, target)
            data.show(right, x, data.task.encode(answer), conf)
        plt.tight_layout()
        plt.show()

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def plot_loss(self):
        avg, smooth = 0, []
        for i, loss in enumerate(self.batch_losses):
            avg = 0.98 * avg + 0.02 * loss
            smooth.append(avg / (1 - 0.98 ** (i + 1)))

        valid = self.results['valid_loss']
        n = len(self.train_dl)
        ends = [n * (e + 1) for e in range(len(valid))]

        plt.plot(smooth, label='train')
        plt.plot(ends, valid, 'o-', label='valid')
        plt.xlabel('batch')
        plt.ylabel('loss')
        plt.legend()
        plt.show()

    def confusion_matrix(self, dl=None, **kwargs):
        all_preds, all_y = self.get_preds(dl)
        preds, y = torch.cat(all_preds), torch.cat(all_y)
        confmat = ConfusionMatrix(num_classes=preds.shape[1], task="multiclass")
        confmat_tensor = confmat(preds=preds.argmax(dim=1).cpu(), target=y.cpu())

        plot_confusion_matrix(conf_mat=confmat_tensor.numpy(),
                              class_names=self.classes,
                              **kwargs)
        return confmat_tensor
