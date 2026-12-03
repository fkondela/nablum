import copy
import random
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.transforms import v2
from timeit import default_timer as timer
from PIL import Image
import matplotlib.pyplot as plt
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix
from fastprogress.fastprogress import master_bar, progress_bar
from fastprogress.core import format_time


def get_image_files(path):
    return sorted(p for p in Path(path).rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.tif', '.tiff'))


def open_image(p):
    img = Image.open(p).convert('RGB')
    return v2.ToDtype(torch.float32, scale=True)(v2.ToImage()(img))


default_image_item_tfms = (
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
)

default_image_item_aug = (
    v2.Compose([v2.Resize(224), v2.RandomCrop(224), v2.RandomHorizontalFlip(), v2.RandomRotation(10)]),
    v2.Compose([v2.Resize(224), v2.CenterCrop(224)]),
)


def parent_label(p):
    return p.parent.name


def folder_split(items):
    train = [p for p in items if p.parent.parent.name == 'train']
    test = [p for p in items if p.parent.parent.name in ('valid', 'val', 'test')]
    return train, test


def random_split(pct=0.8, seed=42):
    def split(items):
        items = random.Random(seed).sample(items, len(items))
        n = int(len(items) * pct)
        return items[:n], items[n:]
    return split


def balanced_sampler(ds):
    labels = [ds.y(p) for p in ds.items]
    counts = Counter(labels)
    weights = [1 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class ItemsDataset(Dataset):
    def __init__(self, items, x, y, classes, item_tfms):
        self.items = items
        self.x = x
        self.y = y
        self.classes = classes
        self.item_tfms = item_tfms

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        x, y = self.x(item), self.y(item)
        if self.classes is not None:
            y = self.classes.index(y)
        if self.item_tfms:
            x, y = self.item_tfms(x, y)
        return x, y


class Data:
    def __init__(self, path, get_items=get_image_files, x=open_image, y=parent_label,
                 item_tfms=None, batch_tfms=None, split=folder_split, categorize=True,
                 batch_size=32, **dl_kwargs):
        self.path = path
        self.get_items = get_items
        self.x = x
        self.y = y
        self.item_tfms = item_tfms
        self.batch_tfms = batch_tfms
        self.split = split
        self.categorize = categorize
        self.batch_size = batch_size
        self.dl_kwargs = dl_kwargs

        self.make_datasets()
        self.make_dataloaders()

    def make_datasets(self):
        items = self.get_items(self.path)

        train_items, test_items = self.split(items)

        classes = sorted({self.y(p) for p in train_items + test_items}) if self.categorize else None

        t = self.item_tfms
        train_item, test_item = t if isinstance(t, tuple) else (t, t)
        self.train_ds = ItemsDataset(train_items, self.x, self.y, classes, train_item)
        self.test_ds = ItemsDataset(test_items, self.x, self.y, classes, test_item)

        t = self.batch_tfms
        self.train_batch_tfms, self.test_batch_tfms = t if isinstance(t, tuple) else (t, t)

    def make_dataloaders(self):
        kwargs = dict(self.dl_kwargs)
        for key in ('sampler', 'batch_sampler'):
            if callable(kwargs.get(key)):
                kwargs[key] = kwargs[key](self.train_ds)
        test_kwargs = {k: v for k, v in kwargs.items() if k not in ('sampler', 'batch_sampler')}

        if 'batch_sampler' not in kwargs:
            kwargs['batch_size'] = self.batch_size
            kwargs['shuffle'] = 'sampler' not in kwargs

        self.train_dl = DataLoader(dataset=self.train_ds, **kwargs)
        self.test_dl = DataLoader(dataset=self.test_ds, batch_size=self.batch_size,
                                  shuffle=False, **test_kwargs)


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


def decode_class(out, classes):
    probs = out.softmax(dim=0)
    i = probs.argmax().item()
    return (classes[i] if classes else i), probs[i].item()


def decode_multilabel(out, classes, thresh=0.5):
    probs = out.sigmoid()
    return [classes[i] if classes else i for i, p in enumerate(probs) if p > thresh]


def decode_regression(out, classes):
    return out.tolist()


def add_batch(b):
    if isinstance(b, (list, tuple)):
        return type(b)(add_batch(o) for o in b)
    if isinstance(b, dict):
        return {k: add_batch(v) for k, v in b.items()}
    return b.unsqueeze(0) if torch.is_tensor(b) else b


def first(b):
    if isinstance(b, (list, tuple)):
        return type(b)(first(o) for o in b)
    if isinstance(b, dict):
        return {k: first(v) for k, v in b.items()}
    return b[0] if torch.is_tensor(b) else b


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


class Learner:
    def __init__(self, model, data, loss_fn=nn.CrossEntropyLoss(), opt_fn=torch.optim.Adam,
                 lr=0.001, metrics=(accuracy,), cbs=(), decode=decode_class, device=None):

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
        self.train_dl, self.test_dl = data.train_dl, data.test_dl
        self.train_batch_tfms, self.test_batch_tfms = data.train_batch_tfms, data.test_batch_tfms
        self.classes = data.train_ds.classes

        self.loss_fn = loss_fn
        self.decode = decode
        self.opt_fn = opt_fn
        self.lr = lr
        self.optimizer = self.opt_fn(self.model.parameters(), lr=self.lr)

        self.metrics = list(metrics)
        for m in self.metrics:
            if hasattr(m, 'to'):
                m.to(self.device)
        self.columns = ['train_loss', 'test_loss'] + [metric_name(m) for m in self.metrics]
        self.results = {c: [] for c in self.columns}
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
        self.preds = self.model(self.X)
        self.loss = self.loss_fn(self.preds, self.y)
        self.run_cbs('after_loss')
        self.optimizer.zero_grad()
        self.loss.backward()
        self.run_cbs('before_step')
        self.optimizer.step()
        self.run_cbs('after_batch')

    def train_step(self):
        self.model.train()
        if hasattr(self.model, 'reset'):
            self.model.reset()
        train_loss = 0
        for X, y in self.train_dl:
            self.one_batch(X, y)
            train_loss += self.loss.item()
        return train_loss / len(self.train_dl)

    def get_preds(self):
        self.model.eval()
        if hasattr(self.model, 'reset'):
            self.model.reset()
        all_preds, all_y = [], []
        with torch.inference_mode():
            for X, y in self.test_dl:
                X, y = to_device((X, y), self.device)
                if self.test_batch_tfms:
                    X, y = self.test_batch_tfms(X, y)
                all_preds.append(self.model(X))
                all_y.append(y)
        return all_preds, all_y

    def test_step(self):
        all_preds, all_y = self.get_preds()

        test_loss = 0
        for p, y in zip(all_preds, all_y):
            test_loss += self.loss_fn(p, y).item()
        scores = {'test_loss': test_loss / len(all_preds)}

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

    def fit(self, epochs, lr=None):
        if lr is not None:
            self.optimizer.param_groups[0]['lr'] = lr

        self.epochs = epochs
        self.run_cbs('before_fit')
        for _ in range(epochs):
            self.run_cbs('before_epoch')
            start = timer()
            row = {'train_loss': self.train_step()}
            row.update(self.test_step())
            for c in self.columns:
                self.results[c].append(row[c])
            self.seconds = timer() - start
            self.run_cbs('after_epoch')
        self.run_cbs('after_fit')
        return self.results

    def lr_find(self, start_lr=1e-7, end_lr=10, num_it=100):
        model_state = copy.deepcopy(self.model.state_dict())
        opt_state = copy.deepcopy(self.optimizer.state_dict())
        cbs, self.cbs = self.cbs, []

        try:
            self.model.train()
            if hasattr(self.model, 'reset'):
                self.model.reset()

            mult = (end_lr / start_lr) ** (1 / num_it)
            lr, avg, best = start_lr, 0, float('inf')
            lrs, losses = [], []
            batches = iter(self.train_dl)

            for i in progress_bar(range(num_it), leave=False):
                try:
                    X, y = next(batches)
                except StopIteration:
                    batches = iter(self.train_dl)
                    X, y = next(batches)

                for g in self.optimizer.param_groups:
                    g['lr'] = lr
                self.one_batch(X, y)

                avg = 0.98 * avg + 0.02 * self.loss.item()
                loss = avg / (1 - 0.98 ** (i + 1))
                lrs.append(lr)
                losses.append(loss)

                best = min(best, loss)
                if loss > 4 * best:
                    break
                lr *= mult
        finally:
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(opt_state)
            self.cbs = cbs

        lo, hi = num_it // 10, len(losses) - 5
        if hi <= lo:
            lo, hi = 0, len(losses) - 1
        diffs = [losses[i + 1] - losses[i] for i in range(lo, hi)]
        suggestion = lrs[lo + diffs.index(min(diffs))]

        plt.plot(lrs, losses)
        plt.xscale('log')
        plt.xlabel('learning rate')
        plt.ylabel('loss')
        plt.axvline(suggestion, color='red', linestyle='--')
        plt.show()
        return suggestion

    def predict(self, path):
        ds = self.data.test_ds
        x = ds.x(path)
        if ds.item_tfms:
            x, _ = ds.item_tfms(x, None)

        self.model.eval()
        with torch.inference_mode():
            x = to_device(add_batch(x), self.device)
            if self.test_batch_tfms:
                x, _ = self.test_batch_tfms(x, None)
            preds = self.model(x)
            out = first(preds)
        return self.decode(out, self.classes)

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def confusion_matrix(self, **kwargs):
        all_preds, all_y = self.get_preds()
        preds, y = torch.cat(all_preds), torch.cat(all_y)
        confmat = ConfusionMatrix(num_classes=preds.shape[1], task="multiclass")
        confmat_tensor = confmat(preds=preds.argmax(dim=1).cpu(), target=y.cpu())

        plot_confusion_matrix(conf_mat=confmat_tensor.numpy(),
                              class_names=self.classes,
                              **kwargs)
        return confmat_tensor
