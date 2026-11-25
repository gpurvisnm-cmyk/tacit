Using `make_batch` from `test_train.py`, a `TinyLM()` created after `torch.manual_seed(0)`, and `torch.optim.SGD(lr=0.5)`:

| batch | seq | seed | micro_batch_size | returned loss | L2 norm of parameter change |
|---|---|---|---|---|---|
| 8 | 12 | 1 | 2 | 4.679484 | 0.239934 |
| 16 | 10 | 2 | 1 | 4.625340 | 0.187747 |
| 6 | 16 | 3 | 2 | 4.624357 | 0.222183 |
| 4 | 8 | 4 | 1 | 4.553023 | 0.403227 |
