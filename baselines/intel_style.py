"""Intel-style: the tutorial's two documented principles (physical cores only, core pinning)
applied to the equal split, because the tutorial gives no DataLoader rule (paper Table VII)."""


def select(sess, ctx):
    n_p = sess.N // 2
    return {"n_p": n_p, "n_t": sess.N - n_p, "mode": "pinned", "tuning_s": 0.0, "log": {}}
