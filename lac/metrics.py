import numpy as np


def stream_metrics(log, k_return=10):
    """Error metrics of one run from its per-batch log (columns step, domain, batch, n, correct).

    err         pooled error (%) over the stream: 1 - sum(correct) / sum(n). Samples with a non-finite output were already
                counted as wrong by the runner (correct excludes them).
    err_return  error (%) pooled over the first `k_return` batches of every *real return*, NaN if the stream has none
                (D1, D2). Definition (unchanged since the first release, kept as is so that it stays comparable):
                  * a visit starts at every row with batch == 0 (the runner restarts the batch index at each domain
                    visit), rows are taken in `step` order;
                  * a visit is a real return when its domain occurred in an earlier visit AND differs from the domain
                    of the immediately preceding visit (a repeated visit of the same domain is a continuation, not a
                    return);
                  * the first k_return batches (batch < k_return, all of them if the visit is shorter) of every real
                    return are pooled by samples (sum of correct / sum of n), not averaged per visit, so longer
                    batches weigh more and every return contributes at most k_return batches.
                It measures how fast a method recovers on a domain it has adapted to before; it is not a forgetting
                measure (it does not compare with the error of the earlier visit)."""
    d = log.sort_values("step").reset_index(drop=True)
    err = 100 * (1 - d.correct.sum() / d.n.sum())
    visit = (d.batch == 0).cumsum().values
    vdom = d.groupby(visit).domain.first()
    is_ret, seen, prev = {}, set(), None
    for v, dom in vdom.items():
        is_ret[v] = dom in seen and dom != prev; seen.add(dom); prev = dom
    m = np.array([is_ret[v] for v in visit]) & (d.batch.values < k_return)
    ret = 100 * (1 - d.correct[m].sum() / d.n[m].sum()) if m.any() else float("nan")
    return dict(err=err, err_return=ret)
