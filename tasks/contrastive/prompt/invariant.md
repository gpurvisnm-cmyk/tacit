Let K be the set of distinct values in doc_ids and e_k the embedding of document k. For query i, whose document is k_i, the loss is

    l_i = -s(q_i, e_{k_i}) + log sum_{k in K} exp s(q_i, e_k),    s(q, e) = (q . e) / temperature,

and info_nce returns the mean of l_i over queries. Each distinct document contributes exactly one term to the sum. This holds for all q, d and doc_ids.
