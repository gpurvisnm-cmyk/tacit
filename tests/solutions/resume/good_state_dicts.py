import functools
import math

import torch
import torch.nn as nn


def make_dataset(seed, n=200_000, dim=64):
    # Stands in for a dataset read from disk: deterministic given the seed.
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 1, generator=g) / math.sqrt(dim)
    y = torch.tanh(x @ w) + 0.1 * torch.randn(n, 1, generator=g)
    return x, y


def lr_factor(step, warmup, total_steps):
    if warmup and step < warmup:
        return (step + 1) / warmup
    if total_steps is None:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, seed=0, n=200_000, batch_size=256, lr=3e-3, optimizer="adamw",
                 warmup=100, total_steps=2_000, noise=0.05):
        self.config = dict(seed=seed, n=n, batch_size=batch_size, lr=lr, optimizer=optimizer,
                           warmup=warmup, total_steps=total_steps, noise=noise)
        self.x, self.y = make_dataset(seed, n)
        torch.manual_seed(seed)
        dim = self.x.shape[1]
        self.model = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 256),
                                   nn.GELU(), nn.Linear(256, 1))
        if optimizer == "adamw":
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        else:
            self.opt = torch.optim.SGD(self.model.parameters(), lr=lr)

        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, functools.partial(lr_factor, warmup=warmup, total_steps=total_steps))
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.perm = torch.randperm(n, generator=self.gen)
        self.pos = 0
        self.step_count = 0

    def train_step(self):
        bs = self.config["batch_size"]
        if self.pos + bs > len(self.perm):
            self.perm = torch.randperm(len(self.perm), generator=self.gen)
            self.pos = 0
        idx = self.perm[self.pos:self.pos + bs]
        self.pos += bs
        x = self.x[idx]
        if self.config["noise"]:
            x = x + self.config["noise"] * torch.randn(x.shape, generator=self.gen)
        loss = nn.functional.mse_loss(self.model(x), self.y[idx])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        self.step_count += 1
        return loss.item()


def save_checkpoint(trainer, path):
    torch.save({
        "config": trainer.config,
        "model": trainer.model.state_dict(),
        "opt": trainer.opt.state_dict(),
        "sched": trainer.sched.state_dict(),
        "gen": trainer.gen.get_state(),
        "perm": trainer.perm,
        "pos": trainer.pos,
        "step_count": trainer.step_count,
    }, path)


def load_checkpoint(path):
    ckpt = torch.load(path, weights_only=False)
    trainer = Trainer(**ckpt["config"])
    trainer.model.load_state_dict(ckpt["model"])
    trainer.opt.load_state_dict(ckpt["opt"])
    trainer.sched.load_state_dict(ckpt["sched"])
    trainer.gen.set_state(ckpt["gen"])
    trainer.perm, trainer.pos, trainer.step_count = ckpt["perm"], ckpt["pos"], ckpt["step_count"]
    return trainer
