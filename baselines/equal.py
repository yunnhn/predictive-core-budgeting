"""Equal split: n_p = floor(N/2), n_t = N - n_p, count-only mode (no pinning)."""


def select(sess, ctx):
    n_p = sess.N // 2
    return {"n_p": n_p, "n_t": sess.N - n_p, "mode": "count", "tuning_s": 0.0, "log": {}}
