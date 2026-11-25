`train_step` in `train.py` runs the whole batch through the model at once, so activation memory grows with batch size and our larger batches run out of memory. Implement gradient accumulation: when `micro_batch_size` is given, `model` must never be called on more than `micro_batch_size` sequences at a time. With `micro_batch_size=None` the behaviour is unchanged.

Training results must not change. Accumulation is purely a memory optimisation.
