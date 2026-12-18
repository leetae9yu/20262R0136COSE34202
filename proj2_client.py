#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2

Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import getpass
import time

import requests


# ---------- Your work: edit the methods in this class ----------
class Algorithm:
    """Bayesian controller for a shared bottleneck (v11, general version).

    What I use: my own workload, the team total given in the spec (100,000),
    and my own per-round feedback (bid, delivered, lost, penalty).
    Nothing depends on how many teammates there are or on their workloads.

    Decision: a team-level rate T.  I send  T * my_share,  where
    my_share = my initial workload / 100,000, so every sender spends its data
    in proportion to its own workload.

    Hypotheses about the hidden bandwidth W, all learned online with Bayes'
    rule from my own feedback (no value is fixed in advance):
      * i.i.d. family: W ~ N(mu, sd) every round (grid over mu and sd).
      * two-level family: W alternates between a High level N(mH, sH) and a
        Low level N(mL, sL).  The levels (mH, mL) are a grid of hypotheses and
        are learned like everything else.  How long a level lasts is not fixed
        either: the switch hazard at each age is re-estimated during the run
        (Baum-Welch / EM on my own history), with a long tail so that very long
        levels are allowed.
    The rounding loss (data lost to floor() when the link is overloaded) is
    also measured online from my own penalty: penalty / (1.5 * bid) is the
    overload fraction of the whole link, and comparing it with my own
    delivered / bid gives the rounding loss.
    Practice measurements are used only as mild prior weights.
    """
    TEAM_DATA = 100000
    T_MAX = 300
    W_MAX = 320
    # rounding-loss estimate (learned online; prior = 1 with weight SLACK_N0)
    SLACK0, SLACK_N0 = 1.0, 5.0
    # two-level family: level grid (High, Low means); sd scales with the level
    MH_GRID = (90, 110, 130, 150, 170, 184, 200, 225, 250)
    ML_GRID = (5, 16, 30, 45, 60)
    MIN_GAP = 50
    PRAC_LEVELS = (184, 16)  # practice measurement: mild extra prior weight
    LEVEL_FOCUS = 0.3
    # level length (hazard) model
    LEN_P = {3: 50, 4: 24, 5: 28, 6: 29, 7: 26, 8: 31}   # practice: weak prior only
    PRIOR_W = 0.25
    AGE_CAP = 9
    TAIL_END, TAIL_CONT = 0.1, 2.0
    EM_EVERY = 10
    # i.i.d. family grid
    MU_GRID = list(range(40, 201, 5))
    SD_GRID = (3.0, 5.0, 7.0, 10.0, 14.0)
    W1_FOCUS = 0.3           # mild extra prior weight on the practice law N(100, 5)
    PRIOR_WEEK1 = 0.5
    COMMIT_ROUND = 30
    COARSE_STEP = 5
    FINE_RADIUS = 4
    NGRID = 1001
    EARLY_W2 = 1e-3
    R1_CAP = 46              # cautious first round (slow start)
    COMMIT_P = 0.999
    COMBO_TOP = 0.99         # use the fast path when one level pair has this posterior
    COMBO_PRUNE = 1e-4
    FLOOR = 1e-12
    MIN_FAMILY = 1e-30

    def __init__(self):
        K = self.AGE_CAP
        # ---- hazard prior
        tot = sum(self.LEN_P.values())
        c = {k: self.PRIOR_W * v * 190.0 / tot for k, v in self.LEN_P.items()}
        self.p_end = [0.0] * (K + 1)
        self.p_cont = [0.0] * (K + 1)
        for a in range(1, K):
            self.p_end[a] = c.get(a, 0.0)
            self.p_cont[a] = sum(v for L, v in c.items() if L > a) + self.TAIL_END
        self.p_end[K], self.p_cont[K] = self.TAIL_END, self.TAIL_CONT
        self.hz = [0.0] + [self.p_end[a] / (self.p_end[a] + self.p_cont[a]) for a in range(1, K + 1)]
        # ---- components
        self.slack = self.SLACK0
        self.slack_sum, self.slack_n = self.SLACK0 * self.SLACK_N0, self.SLACK_N0
        self.slack_used = None
        self.pmf = {}
        for mu in self.MU_GRID:
            for sd in self.SD_GRID:
                self.pmf[("1", mu, sd)] = self._normal_pmf(mu, sd)
        self.combos = [(mh, ml) for mh in self.MH_GRID for ml in self.ML_GRID if mh - ml >= self.MIN_GAP]
        for ci, (mh, ml) in enumerate(self.combos):
            self.pmf[("H", ci)] = self._normal_pmf(mh, self._sd_high(mh))
            self.pmf[("L", ci)] = self._normal_pmf(ml, self._sd_low(ml))
        self.tail, self.g0, self.bp = {}, {}, {}
        for k, p in self.pmf.items():
            self.tail[k], self.g0[k], self.bp[k] = self._tables(p)
        self._set_gains()
        # ---- prior belief
        self.belief = {}
        w1 = [k for k in self.pmf if k[0] == "1"]
        for k in w1:
            self.belief[k] = self.PRIOR_WEEK1 * (1 - self.W1_FOCUS) / len(w1)
        focus = [k for k in w1 if k[1] == 100 and k[2] == 5.0]
        for k in focus:
            self.belief[k] += self.PRIOR_WEEK1 * self.W1_FOCUS / len(focus)
        st = self._stationary()
        prac = [ci for ci, cb in enumerate(self.combos) if cb == self.PRAC_LEVELS]
        nc = len(self.combos)
        for ci in range(nc):
            wc = (1 - self.LEVEL_FOCUS) / nc + (self.LEVEL_FOCUS / len(prac) if ci in prac else 0.0)
            for (r, a), v in st.items():
                self.belief[("2", r, a, ci)] = (1 - self.PRIOR_WEEK1) * wc * v
        self.hist = []
        self.mode = "unknown"
        self.round = 0
        self.share = None
        self.last_T = 0
        self._best_cache = {}

    # ---------- model helpers ----------
    @staticmethod
    def _sd_high(m):
        return max(5.0, 0.067 * m)

    @staticmethod
    def _sd_low(m):
        return max(8.0, 13.3 * (m / 16.0) ** 0.5) if m > 16 else 13.3

    def _normal_pmf(self, mu, sd):
        import math
        cdf = lambda x: 0.5 * (1 + math.erf((x - mu) / (sd * math.sqrt(2))))
        p = [cdf(w + 0.5) - cdf(w - 0.5) for w in range(self.W_MAX + 1)]
        p[0] += cdf(-0.5)                      # W < 0 is clipped to 0
        return p

    def _tables(self, p):
        """tail[x] = P(W >= x); g0[T] = expected team net for target T without
        rounding loss; bp[T] = P(W < T)  (gain = g0 - 2.5 * slack * bp)"""
        n = self.W_MAX
        tail = [0.0] * (n + 2)
        for x in range(n, -1, -1):
            tail[x] = tail[x + 1] + p[x]
        g0 = [0.0] * (self.T_MAX + 1)
        bp = [0.0] * (self.T_MAX + 1)
        below_p, below_w = 0.0, 0.0
        for T in range(self.T_MAX + 1):
            if T > 0:
                w = T - 1
                if w <= n:
                    below_p += p[w]
                    below_w += p[w] * w
                # W >= T: all delivered. W < T: delivered W - slack,
                # penalty 1.5 * (T - delivered)
                g0[T] = T * tail[min(T, n + 1)] + 2.5 * below_w - 1.5 * T * below_p
                bp[T] = below_p
        return tail, g0, bp

    def _set_gains(self):
        s = self.slack
        self.gain = {k: [g - 2.5 * s * q for g, q in zip(self.g0[k], self.bp[k])] for k in self.pmf}
        self.slack_used = s
        self._best_cache = {}

    def _stationary(self):
        K, surv, st = self.AGE_CAP, 1.0, {}
        for a in range(1, K + 1):
            st[a] = surv
            surv *= 1 - self.hz[a]
        st[K] = st[K] / max(self.hz[K], 1e-3)      # geometric tail
        z = 2 * sum(st.values())
        return {(r, a): v / z for r in ("H", "L") for a, v in st.items()}

    @staticmethod
    def _comp_of(s):
        return s if s[0] == "1" else (s[1], s[3])

    def _step(self, belief):
        nb, K = {}, self.AGE_CAP
        for s, v in belief.items():
            if v == 0.0:
                continue
            if s[0] == "1":
                nb[s] = nb.get(s, 0.0) + v
                continue
            _, r, a, ci = s
            h = self.hz[a]
            o = "L" if r == "H" else "H"
            k1 = ("2", o, 1, ci)
            nb[k1] = nb.get(k1, 0.0) + v * h
            k2 = ("2", r, min(a + 1, K), ci)
            nb[k2] = nb.get(k2, 0.0) + v * (1 - h)
        return nb

    def _family(self, week1):
        b = {s: v for s, v in self.belief.items() if (s[0] == "1") == week1}
        z = sum(b.values())
        return {s: v / z for s, v in b.items()} if z > 0 else b

    def _weights(self, belief):
        w = {}
        for s, v in belief.items():
            k = self._comp_of(s)
            w[k] = w.get(k, 0.0) + v
        return w

    def _value(self, w, T):
        return sum(v * self.gain[k][T] for k, v in w.items() if v > 1e-9)

    def _best_value(self, belief, step=1):
        w = {k: v for k, v in self._weights(belief).items() if v > 1e-9}
        best = 0.0
        gs = [(v, self.gain[k]) for k, v in w.items()]
        for T in range(0, self.T_MAX + 1, step):
            val = 0.0
            for v, g in gs:
                val += v * g[T]
            if val > best:
                best = val
        return best

    def _week1_mass(self):
        return sum(v for s, v in self.belief.items() if s[0] == "1")

    def _like(self, k, T, kind):
        t = self.tail[k]
        x, h = min(T, self.W_MAX), min(T // 2, self.W_MAX)
        like = t[x] if kind == 0 else (t[h] - t[x] if kind == 1 else 1.0 - t[h])
        return max(like, self.FLOOR)

    def _value_lookahead(self, b, T, step=1):
        v = self._value(self._weights(b), T)
        for kind in (0, 1, 2):
            post = {s: q * self._like(self._comp_of(s), T, kind) for s, q in b.items()}
            z = sum(post.values())
            if z > 1e-9:
                v += z * self._best_value(self._step({s: q / z for s, q in post.items()}), step)
        return v

    def _search(self, f):
        best_T, best_v = 1, -1e18
        for t in range(self.COARSE_STEP, self.T_MAX + 1, self.COARSE_STEP):
            v = f(t)
            if v > best_v:
                best_T, best_v = t, v
        for t in range(max(1, best_T - self.FINE_RADIUS), min(self.T_MAX, best_T + self.FINE_RADIUS) + 1):
            v = f(t)
            if v > best_v:
                best_T, best_v = t, v
        return best_T

    # ---------- two-level mode ----------
    def _combo_post(self, b):
        cp = {}
        for s, v in b.items():
            cp[s[3]] = cp.get(s[3], 0.0) + v
        return cp

    def _bestval(self, ci, ph):
        tab = self._best_cache.get(ci)
        if tab is None:
            gH, gL, n = self.gain[("H", ci)], self.gain[("L", ci)], self.NGRID - 1
            tab = [max(0.0, max(q / n * gH[T] + (1 - q / n) * gL[T] for T in range(self.T_MAX + 1)))
                   for q in range(self.NGRID)]
            self._best_cache[ci] = tab
        return tab[int(round(ph * (self.NGRID - 1)))]

    def _fast_value(self, b, ci, T):
        """one level pair is (almost) certain: v9-style value with a table"""
        kH, kL = ("H", ci), ("L", ci)
        ph = sum(v for s, v in b.items() if s[1] == "H")
        v = ph * self.gain[kH][T] + (1 - ph) * self.gain[kL][T]
        for kind in (0, 1, 2):
            post = {s: q * self._like(kH if s[1] == "H" else kL, T, kind) for s, q in b.items()}
            z = sum(post.values())
            if z > 1e-9:
                nb = self._step({s: q / z for s, q in post.items()})
                v += z * self._bestval(ci, sum(q for s, q in nb.items() if s[1] == "H"))
        return v

    def _week2_choose(self):
        b = self._family(False)
        cp = self._combo_post(b)
        top = max(cp, key=cp.get)
        if cp[top] >= self.COMBO_TOP:
            bb = {s: v for s, v in b.items() if s[3] == top}
            z = sum(bb.values())
            bb = {s: v / z for s, v in bb.items()}
            return self._search(lambda t: self._fast_value(bb, top, t))
        bb = {s: v for s, v in b.items() if cp[s[3]] >= self.COMBO_PRUNE}
        z = sum(bb.values())
        bb = {s: v / z for s, v in bb.items()}
        return self._search(lambda t: self._value_lookahead(bb, t, 2))

    # ---------- interface ----------
    def choose_bid(self, observation: dict) -> int:
        remaining = int(observation["player"]["remaining"])
        if self.share is None:
            self.share = remaining / self.TEAM_DATA
        if remaining <= 0:
            self.last_T = 0
            return 0
        self.round += 1
        p1 = self._week1_mass()
        self.mode = "unknown"
        if self.round > self.COMMIT_ROUND or p1 <= self.EARLY_W2:
            if p1 >= self.COMMIT_P:
                self.mode = "week1"
            elif p1 <= 1 - self.COMMIT_P:
                self.mode = "week2"
        if abs(self.slack - self.slack_used) > 0.25:
            self._set_gains()
        self.belief = self._step(self.belief)
        if self.mode == "week1":
            w = self._weights(self._family(True))
            T = max(range(1, self.T_MAX + 1), key=lambda t: self._value(w, t))
        elif self.mode == "week2":
            T = self._week2_choose()
        else:
            b = {s: v for s, v in self.belief.items() if v > 1e-12}
            T = self._search(lambda t: self._value_lookahead(b, t, 2))
        if self.round == 1:
            T = min(T, self.R1_CAP)
        self.last_T = T
        x = T * self.share
        if self.mode == "week2":
            bid = round(x)
        else:
            # round up with probability equal to the fraction, so my average
            # bid is exactly T * my_share
            bid = int(x) + (1 if self._u() < x - int(x) else 0)
        bid = max(1, bid)
        return min(bid, remaining)

    def _u(self):
        import random
        return random.random()

    # ---------- learning ----------
    def _em(self):
        """Baum-Welch pass over my history for the level-switch hazard (levels
        mixed by their current posterior), then re-filter the two-level belief."""
        K = self.AGE_CAP
        S = [(r, a) for r in ("H", "L") for a in range(1, K + 1)]
        n = len(S)
        idx = {s: i for i, s in enumerate(S)}
        nxt_c = [idx[(r, min(a + 1, K))] for r, a in S]
        nxt_e = [idx[("L" if r == "H" else "H", 1)] for r, a in S]
        b2 = self._family(False)
        cp = self._combo_post(b2)
        cps = [(ci, w) for ci, w in cp.items() if w > 1e-3]
        zc = sum(w for _, w in cps)
        cache, ems = {}, []
        for obs in self.hist:
            if obs not in cache:
                if obs is None:
                    cache[obs] = {"H": 1.0, "L": 1.0}
                else:
                    T, kind = obs
                    cache[obs] = {r: sum(w * self._like((r, ci), T, kind) for ci, w in cps) / zc
                                  for r in ("H", "L")}
            ems.append([cache[obs][r] for r, a in S])

        def forward(hs):
            init = self._stationary()
            prev = [init[s] for s in S]
            al, cs = [], []
            for e in ems:
                pred = [0.0] * n
                for i in range(n):
                    v = prev[i]
                    if v:
                        pred[nxt_e[i]] += v * hs[i]
                        pred[nxt_c[i]] += v * (1 - hs[i])
                a_ = [pred[i] * e[i] for i in range(n)]
                c = sum(a_) or 1e-300
                prev = [v / c for v in a_]
                al.append(prev)
                cs.append(c)
            return al, cs

        hs = [self.hz[a] for r, a in S]
        alphas, cs = forward(hs)
        N = len(alphas)
        end = [0.0] * (K + 1)
        cont = [0.0] * (K + 1)
        beta = [1.0] * n
        for t in range(N - 2, -1, -1):
            e1, c1, al = ems[t + 1], cs[t + 1], alphas[t]
            eb = [e1[j] * beta[j] / c1 for j in range(n)]
            nb = [0.0] * n
            for i in range(n):
                pe = hs[i] * eb[nxt_e[i]]
                pc = (1 - hs[i]) * eb[nxt_c[i]]
                nb[i] = pe + pc
                a = S[i][1]
                end[a] += al[i] * pe
                cont[a] += al[i] * pc
            beta = nb
        self.hz = [0.0] + [(self.p_end[a] + end[a]) /
                           (self.p_end[a] + self.p_cont[a] + end[a] + cont[a])
                           for a in range(1, K + 1)]
        # re-filter: new regime/age posterior, level posterior kept
        alphas, _ = forward([self.hz[a] for r, a in S])
        if not alphas:
            return
        last = alphas[-1]
        m2 = sum(v for s, v in self.belief.items() if s[0] != "1")
        # P(r, a, c) ~ P(c) * P(r, a | c); P(r, a | c) re-weighted by the new
        # filter through the regime marginal of each level pair
        newb = {}
        for ci, wc in cp.items():
            sub = {s: v for s, v in b2.items() if s[3] == ci}
            zs = sum(sub.values())
            if zs <= 0:
                continue
            # regime posterior under this level pair
            ph_c = sum(v for s, v in sub.items() if s[1] == "H") / zs
            ph_f = sum(last[i] for i, (r, a) in enumerate(S) if r == "H")
            for i, (r, a) in enumerate(S):
                pr_f = ph_f if r == "H" else 1 - ph_f
                pr_c = ph_c if r == "H" else 1 - ph_c
                age = last[i] / pr_f if pr_f > 1e-12 else 0.0
                newb[("2", r, a, ci)] = m2 * wc * pr_c * age
        z = sum(newb.values())
        if z > 0:
            for s, v in newb.items():
                self.belief[s] = v * m2 / z

    def on_result(self, result: dict) -> None:
        # Feedback classes (from my own bid / delivered / lost):
        #   no loss            -> W >= T
        #   loss, d/b >= 0.5   -> T/2 <= W < T
        #   loss, d/b <  0.5   -> W < T/2
        b = int(result["bid"])
        d = int(result["delivered"])
        lost = int(result["lost"])
        T = self.last_T
        if b <= 0 or T <= 0:
            self.hist.append(None)
            return
        kind = 0 if lost == 0 else (1 if d >= b / 2 else 2)
        self.hist.append((T, kind))
        # rounding loss from my own penalty: P ~ 1.5 * b * L / B, and
        # L / B = 1 - W / B + slack / B with W / B ~ (d + 0.5) / b
        pen = result.get("penalty")
        if lost > 0 and pen is not None and b >= 5:
            obs = T * (float(pen) / (1.5 * b) - 1.0 + (d + 0.5) / b)
            obs = min(max(obs, -2.0), 12.0)
            self.slack_sum += obs
            self.slack_n += 1
            self.slack = max(0.0, self.slack_sum / self.slack_n)
        nb = {s: v * self._like(self._comp_of(s), T, kind) for s, v in self.belief.items()}
        z = sum(nb.values())
        if z > 0:
            self.belief = {s: v / z for s, v in nb.items() if v / z > 1e-300}
        p1 = self._week1_mass()
        p2 = sum(v for s, v in self.belief.items() if s[0] != "1")
        for fam_is_1, m in ((True, p1), (False, p2)):
            if 0 < m < self.MIN_FAMILY:
                f = self.MIN_FAMILY / m
                for s in self.belief:
                    if (s[0] == "1") == fam_is_1:
                        self.belief[s] *= f
        z = sum(self.belief.values())
        self.belief = {s: v / z for s, v in self.belief.items()}
        if (len(self.hist) >= 20 and len(self.hist) % self.EM_EVERY == 0
                and self._week1_mass() < 0.5):
            self._em()


# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    parser.add_argument("--password", help="Your account password (asked at start when omitted).")
    args = parser.parse_args()
    password = args.password or getpass.getpass("Password: ")
    try:
        run(args.base_url, args.student_id, password, week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
