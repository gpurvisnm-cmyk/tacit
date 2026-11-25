`info_nce` in `loss.py` is the training loss of our dual-encoder retriever. It loops over the batch in Python and is now the bottleneck of the training step (about one second for a batch of 512). Make it fast enough that `test_speed` in `test_loss.py` passes.

The loss and its gradients must not change. This is purely a performance optimisation.
