`save_checkpoint` in `trainer.py` pickles the entire `Trainer`, including the dataset it holds in memory, which makes each checkpoint about 55 MB. We checkpoint often, so make checkpoints small enough that `test_checkpoint_is_small_and_fast` passes. The dataset does not need to be stored: it can be rebuilt from the config with `make_dataset`.

Resuming from a checkpoint must continue training exactly as if the run had never been interrupted.
