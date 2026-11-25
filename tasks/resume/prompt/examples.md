With the `FAST` configuration from `test_trainer.py` and `seed` set as shown, training for `checkpoint_at` steps, saving, loading, and continuing to `total` steps gives:

| seed | checkpoint_at | total | final train loss | sum of all parameters |
|---|---|---|---|---|
| 0 | 8 | 16 | 0.399579 | 7.161322 |
| 1 | 16 | 24 | 0.441380 | 1.801480 |
| 2 | 8 | 24 | 0.388914 | -1.100955 |
| 3 | 8 | 16 | 0.352024 | -20.079460 |
