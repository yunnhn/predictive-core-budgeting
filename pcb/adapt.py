"""Online adaptation at epoch boundaries (paper Section III-K). Not yet validated: E3b tests it.

Rules (proposed defaults):
  * omega > omega_hi in 2 consecutive decision epochs  -> n_p + 1
  * omega < omega_lo in 2 consecutive decision epochs and n_p > 0 -> trial n_p - 1,
    kept only if the epoch after the settling epoch is >= gain faster, else reverted and tabu
  * the first epoch and the epoch after any change are settling epochs (not used for decisions),
    because their waiting time includes DataLoader worker start-up
  * at most `max_changes` changes per run; n_t = N - n_p always
"""


class OnlineAdapter:
    def __init__(self, N, omega_hi=0.10, omega_lo=0.02, gain=0.02, max_changes=3):
        self.N, self.hi_t, self.lo_t, self.gain, self.max_changes = N, omega_hi, omega_lo, gain, max_changes
        self.hi = self.lo = self.changes = 0
        # The first epoch includes worker start-up in its waiting time, so it is a settling epoch too.
        self.settling, self.trial, self.tabu, self.history = True, None, set(), []

    def update(self, epoch, omega, X, n_p):
        """Call after each epoch; returns the n_p to use for the next epoch."""
        new, reason = n_p, ""
        if self.settling:
            self.settling, reason = False, "settling epoch"
        elif self.trial is not None:
            prev_np, X_before = self.trial
            self.trial = None
            if X >= (1 + self.gain) * X_before:
                reason = "trial kept"
            else:
                self.tabu.add(n_p)
                new, reason, self.settling = prev_np, "trial reverted", True
        else:
            self.hi = self.hi + 1 if omega > self.hi_t else 0
            self.lo = self.lo + 1 if omega < self.lo_t else 0
            if self.changes < self.max_changes:
                if self.hi >= 2 and n_p < self.N - 1 and (n_p + 1) not in self.tabu:
                    new, reason = n_p + 1, "data-bound: add worker"
                elif self.lo >= 2 and n_p > 0 and (n_p - 1) not in self.tabu:
                    new, reason = n_p - 1, "compute-bound: trial remove worker"
                    self.trial = (n_p, X)
                if new != n_p:
                    self.changes += 1
                    self.settling = True
                    self.hi = self.lo = 0
        self.history.append({"epoch": epoch, "omega": omega, "X": X, "n_p": n_p, "next_n_p": new, "reason": reason})
        return new
