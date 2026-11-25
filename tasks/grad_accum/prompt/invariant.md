Let m_it = 1 if labels[i, t] != IGNORE_INDEX and 0 otherwise, and let l_it be the cross-entropy of position t in sequence i. The optimizer step must use the gradient of

    L = (sum_i sum_t m_it * l_it) / (sum_i sum_t m_it)

taken over the whole batch, and train_step returns L. This holds for all input_ids, labels and micro_batch_size.
