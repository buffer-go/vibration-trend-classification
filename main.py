"""Vibration Trend Classification and Onset Estimation.

Reads a UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR (default
/input) and writes a UTF-8 JSON line to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), same stem. Python 3.13 stdlib only.

Method (log10 amplitudes throughout):
  * floor/inactive readings: values far below the q90 level that sit in
    runs flanked by much higher readings are excluded as inactive;
    single low readings stay as active glitches.
  * rules A (<15 active readings) and B (active span <14 days) give
    insufficient_data.
  * spike_recovery: a direct episode scan for a multi-reading, multi-day
    elevation above the local baseline that is bounded and recovers
    toward the baseline, with no other bounded episode elsewhere.
  * step_stable / sustained_rise: pooled q80 levels over +/-7 days,
    best two-segment L1 fit; upward only. A step is localised by the
    7-vs-7 median split and verified on binned levels 5-25 days either
    side (cycles revert, steps persist). A rise is localised by the
    earliest forward window whose low quantile clears the history high
    quantile, refined by fitting parametric rise shapes (linear, accel,
    two-stage) to backward-pooled levels, then walked back over raw
    readings while the first 10 days after the candidate onset stay
    above the deep pre-rise baseline (guards against walking past the
    true onset; falls back forward to the first confirming onset).
  * rule C: a clear upward departure only at the very end, 2-6 elevated
    active readings, last-active minus the midpoint between the last
    pre-departure and first elevated tail reading under 7 days, with a
    flat pre-window (a rising pre-window means the tail is the end of
    a rise, not a rule-C tail).
  * otherwise no_change.
Confirmed changes need >=6 pre-onset readings spanning >=10 days and
>=7 post-onset readings spanning >=14 days, with readings close to the
onset on both sides.
"""
import bisect, json, math, os


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def qnt(a, q):
    a = sorted(a)
    if not a:
        return 0.0
    i = q * (len(a) - 1)
    lo = int(i)
    hi = min(lo + 1, len(a) - 1)
    f = i - lo
    return a[lo] * (1 - f) + a[hi] * f


def seg_resid(lvl, a, b):
    s = lvl[a:b]
    m = med(s)
    return sum(abs(x - m) for x in s), m


def _shape_g(shape, u):
    if u <= 0:
        return 0.0
    if shape == 'linear':
        return u
    if shape == 'accel':
        return u ** 1.5
    # two-stage: slow first half, fast second half
    return 0.5 * u if u < 0.5 else 1.5 * u - 0.5


def _fit_rise_onset(bt, lvl, lo, hi, t_end):
    """Grid-search the rise onset by fitting parametric rise shapes to the
    binned levels. Returns (err, onset, shape, amplitude) or None."""
    best = None
    for shape in ('linear', 'accel', 'two-stage'):
        for k in range(len(bt)):
            on = bt[k]
            if on < lo or on > hi:
                continue
            D = max(1.0, t_end - on)
            pre = [lvl[j] for j in range(len(bt)) if bt[j] < on - 5.0]
            if len(pre) < 2:
                continue
            base = med(pre)
            # amplitude: median of (lvl-base)/g over post bins with g>0.15
            rs = []
            for j in range(len(bt)):
                if bt[j] < on:
                    continue
                g = _shape_g(shape, (bt[j] - on) / D)
                if g > 0.15:
                    rs.append((lvl[j] - base) / g)
            if len(rs) < 3:
                continue
            A = med(rs)
            if A <= 0.05:
                continue
            # L1 residual over all bins from on-20 to the end
            err = 0.0
            cnt = 0
            for j in range(len(bt)):
                if bt[j] < on - 20.0:
                    continue
                g = _shape_g(shape, (bt[j] - on) / D) if bt[j] >= on else 0.0
                err += abs(lvl[j] - (base + A * g))
                cnt += 1
            if cnt == 0:
                continue
            err /= cnt
            if best is None or err < best[0]:
                best = (err, on, shape, A)
    return best


def classify(t, v):
    n = len(t)
    y = [math.log10(x) if x > 0 else -6.0 for x in v]
    # ---------- floor / inactive detection ----------
    R = qnt(y, 0.90)
    cand = [yy < R - 0.75 for yy in y]
    active = [True] * n
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cand[j + 1]:
            j += 1
        run = y[i:j + 1]
        rmed = med(run)
        span = t[j] - t[i]
        ln = j - i + 1
        is_floor = False
        if ln >= 3 or span >= 1.0:
            before = [y[k] for k in range(max(0, i - 6), i) if not cand[k]]
            after = [y[k] for k in range(j + 1, min(n, j + 7)) if not cand[k]]
            bm = med(before) if before else None
            am = med(after) if after else None
            if bm is not None and am is not None:
                is_floor = bm >= rmed + 0.75 and am >= rmed + 0.75
            elif am is not None:
                is_floor = am >= rmed + 1.2 and span >= 7
            elif bm is not None:
                is_floor = bm >= rmed + 1.2 and span >= 7
        if is_floor:
            for k in range(i, j + 1):
                active[k] = False
        i = j + 1
    ta = [t[k] for k in range(n) if active[k]]
    ys = [y[k] for k in range(n) if active[k]]
    m = len(ta)
    # ---------- rules A / B ----------
    if m < 15 or ta[-1] - ta[0] < 14:
        return "insufficient_data", None

    def confirm(on, post_min_n=7, post_min_span=14.0,
                pre_min_n=6, pre_min_span=10.0):
        pre = [k for k in range(m) if ta[k] < on]
        post = [k for k in range(m) if ta[k] >= on]
        if len(pre) < pre_min_n or len(post) < post_min_n:
            return False
        if ta[pre[-1]] - ta[pre[0]] < pre_min_span:
            return False
        if ta[post[-1]] - ta[post[0]] < post_min_span:
            return False
        # readings must sit close to the onset on both sides (the rules
        # guarantee active readings near every true onset)
        if on - ta[pre[-1]] > 7.0 or ta[post[0]] - on > 7.0:
            return False
        return True

    # ---------- spike: direct episode scan ----------
    # an episode = run of readings clearly above the local baseline,
    # allowing up to 2 consecutive below-threshold readings inside it
    def episodes(thr_extra=0.18):
        eps = []
        k = 0
        while k < m:
            # local baseline: q70 of the up-to-20 readings before k
            hist = ys[max(0, k - 20):k]
            if len(hist) < 6:
                k += 1
                continue
            base = qnt(hist, 0.7)
            thr = base + thr_extra
            if ys[k] <= thr:
                k += 1
                continue
            # extend run, tolerating <=2 consecutive below-threshold
            start = k
            last_hi = k
            below = 0
            cnt_hi = 0
            j = k
            bounded = False
            while j < m:
                if ys[j] > thr:
                    last_hi = j
                    below = 0
                    cnt_hi += 1
                else:
                    below += 1
                    if below > 2:
                        bounded = True
                        break
                j += 1
            end = last_hi
            if cnt_hi >= 4 and ta[end] - ta[start] >= 2.0:
                eps.append((start, end, base, bounded))
            k = max(end + 1, k + 1)
        return eps

    eps = episodes()
    for (s0, e0, base, bounded) in eps:
        if not bounded:
            continue
        on = ta[s0]
        # pre-history
        pre = [k for k in range(m) if ta[k] < on]
        if len(pre) < 6 or ta[pre[-1]] - ta[pre[0]] < 10:
            continue
        # recovery: readings after the episode return near baseline
        after = [k for k in range(m) if ta[k] > ta[e0]]
        if len(after) < 5:
            continue
        rec = ys[after[0]:after[0] + 12]
        if abs(qnt(rec, 0.7) - base) > 0.08:
            continue
        # no other bounded episode elsewhere (cycles repeat; spikes do not)
        others = [e for e in eps if e[0] != s0 and e[3]]
        if others:
            continue
        # post-onset group spans >= 14 days with >= 7 readings
        post = [k for k in range(m) if ta[k] >= on]
        if len(post) >= 7 and ta[post[-1]] - ta[post[0]] >= 14:
            return "spike_recovery", on

    # ---------- binning (pooled q80 levels) ----------
    span = ta[-1] - ta[0]
    W = max(3.0, span / 25.0)
    bins = {}
    for k in range(m):
        b = int((ta[k] - ta[0]) // W)
        bins.setdefault(b, []).append(ys[k])
    bidx = sorted(bins)
    B = len(bidx)
    lvl = []
    for b in bidx:
        c = ta[0] + (b + 0.5) * W
        lo = bisect.bisect_left(ta, c - 7.0)
        hi = bisect.bisect_right(ta, c + 7.0)
        lvl.append(qnt(ys[lo:hi], 0.8))
    bt = [ta[0] + (b + 0.5) * W for b in bidx]
    base = med(lvl)
    r1 = sum(abs(x - base) for x in lvl)
    best2 = None
    for k in range(2, B - 1):
        r_a, m_a = seg_resid(lvl, 0, k)
        r_b, m_b = seg_resid(lvl, k, B)
        g = r1 - (r_a + r_b)
        if best2 is None or g > best2[0]:
            best2 = (g, k, m_a, m_b, r_a + r_b)
    g2, k2, L1, L2, r2 = best2
    # within-segment scale for a z-like test
    res = []
    for ii in range(B):
        res.append(lvl[ii] - (L1 if ii < k2 else L2))
    mad = med([abs(x - med(res)) for x in res]) or 0.01
    n1 = k2
    n2 = B - k2
    se = 1.4826 * mad * math.sqrt(1.0 / max(n1, 1) + 1.0 / max(n2, 1))

    def refine_step(approx_t):
        cands = [k for k in range(7, m - 7) if abs(ta[k] - approx_t) <= 14.0]
        if not cands:
            cands = [k for k in range(7, m - 7)]
        best = None
        for s in cands:
            d = abs(med(ys[s - 7:s]) - med(ys[s:s + 7]))
            if best is None or d > best[0]:
                best = (d, s)
        s = best[1]
        return 0.5 * (ta[s - 1] + ta[s])

    # ---------- step / rise (upward only) ----------
    # trend: last bins vs first bins (catches steep rises the
    # two-constant fit under-rates)
    _h3 = max(1, B // 6)
    trend = med(lvl[-_h3:]) - med(lvl[:_h3])
    if (g2 > 0.20 * r1 or trend > 0.30) and L2 - L1 > 0.08 and abs(L2 - L1) > 3 * se:
        post_lvl = lvl[k2:]
        h = max(1, len(post_lvl) // 3)
        first3 = med(post_lvl[:h])
        last3 = med(post_lvl[-h:])
        rising = (last3 - first3) > 0.12
        if rising:
            # onset = earliest T (with >=10d history) whose forward 14d
            # q20 stays above the history q90; coarse grid, then walk back
            def _dep(T, margin=0.02):
                si = bisect.bisect_left(ta, T)
                if T - ta[0] < 10 or si < 6:
                    return False
                hist = ys[max(0, si - 40):si]
                hi = bisect.bisect_right(ta, T + 14.0)
                fwd = ys[si:hi]
                if len(hist) < 6 or len(fwd) < 4:
                    return False
                return qnt(fwd, 0.2) > qnt(hist, 0.9) + margin

            def _dep2(T):
                return _dep(T)

            on = None
            step = 1 if m <= 2000 else max(1, m // 1500)
            for si in range(0, m, step):
                if _dep2(ta[si]):
                    on = ta[si]
                    break
            if on is not None:
                # refine: walk back while departure still holds
                si = bisect.bisect_left(ta, on)
                while si > 0 and _dep2(ta[si - 1]):
                    si -= 1
                on = ta[si]
            if on is None:
                on = refine_step(bt[k2] - W / 2)
            on = max(ta[0], min(ta[-1], on))
            # shape-fit refinement: the _dep trigger fires late on
            # slow-starting (accel / two-stage) rises; fitting the rise
            # shape to the binned levels recovers the true onset.
            # Backward bins for the shape fit: forward bins pool +/-7d,
            # so they leak future (rise) readings and bias the onset early.
            _lvl_bk = []
            for _c in bt:
                _lo = bisect.bisect_left(ta, _c - 14.0)
                _hi = bisect.bisect_right(ta, _c)
                if _hi - _lo >= 3:
                    _lvl_bk.append(qnt(ys[_lo:_hi], 0.8))
                else:
                    _lvl_bk.append(_lvl_bk[-1] if _lvl_bk else 0.0)
            _fit = _fit_rise_onset(bt, _lvl_bk, on - 30.0, on, ta[-1])
            _fit_dep = _fit_rise_onset(bt, _lvl_bk, on - 2.0, on + 2.0, ta[-1])
            if _fit is not None and _fit_dep is not None:
                _err, _on, _shape, _A = _fit
                # only override the _dep onset when the shape fit is
                # clearly better there (a late _dep on a slow-starting
                # rise leaves a poor fit at the _dep onset itself)
                if _err < 0.85 * _fit_dep[0] and on - _on <= 25.0 and _on >= ta[0]:
                    on = _on
            # slow-start walk-back: the _dep trigger fires late on
            # slow-starting rises (the first days barely clear the
            # history quantiles). Walk the onset back over raw readings
            # while the first 10 days after the candidate onset stay
            # clearly above the deep pre-rise baseline. Guard against
            # walking back past the true onset: the window right after
            # the true onset holds no pre-onset readings, so its 2nd
            # lowest (glitch-filtered) reading must still clear the
            # baseline; a window straddling the onset contains base
            # readings and stops the walk. If the walked-back onset
            # fails confirm(), step forward to the first onset that
            # confirms, else fall back to the _dep onset.
            _on_dep = on
            _bw = [ys[k] for k in range(m) if on - 45.0 <= ta[k] < on - 15.0]
            # only walk back on a near-flat baseline: with cyclic levels
            # a cycle up-block looks exactly like a slow rise start, so
            # the walk-back would overshoot (dev-1: IQR ~0.10).
            _flat = len(_bw) >= 6 and (qnt(_bw, 0.75) - qnt(_bw, 0.25)) < 0.08
            if _flat:
                _base0 = med(_bw)
                _si = bisect.bisect_left(ta, on)
                while _si > 0:
                    _T = ta[_si - 1]
                    if on - _T > 25.0:
                        break
                    _hi = bisect.bisect_right(ta, _T + 10.0)
                    _fwd = ys[_si - 1:_hi]
                    if len(_fwd) < 4:
                        break
                    _lo2 = sorted(x for x in _fwd if x > _base0 - 0.3)
                    if len(_lo2) < 4:
                        break
                    if med(_fwd) > _base0 + 0.04 and _lo2[1] > _base0 + 0.01:
                        on = _T
                        _si -= 1
                    else:
                        break
            if confirm(on):
                return "sustained_rise", on
            if on != _on_dep:
                _j = bisect.bisect_right(ta, on)
                while _j < m and ta[_j] <= _on_dep:
                    if confirm(ta[_j]):
                        return "sustained_rise", ta[_j]
                    _j += 1
                if confirm(_on_dep):
                    return "sustained_rise", _on_dep
        else:
            on = refine_step(bt[k2] - W / 2)
            # verify on binned levels: bins 5-25 days either side must
            # differ (cycles revert within ~15d, steps persist)
            _pb = [lvl[k] for k in range(B) if on - 25.0 <= bt[k] < on - 5.0]
            _qb = [lvl[k] for k in range(B) if on + 5.0 < bt[k] <= on + 25.0]
            if len(_pb) >= 2 and len(_qb) >= 2:
                if (med(_qb) - med(_pb)) * (1 if L2 > L1 else -1) <= 0.05:
                    on = None
            if on is not None and confirm(on):
                return "step_stable", on
    # ---------- rule C / no change ----------
    for j in range(m - 1, 1, -1):
        tail = ys[j:]
        if len(tail) > 6 or len(tail) < 2:
            if len(tail) > 6:
                break
            continue
        pre = ys[max(0, j - 15):j]
        if not pre:
            continue
        # the pre-window must be flat: if it is already climbing, the tail
        # is the end of a rise, not a rule-C tail
        _hp = max(1, len(pre) // 3)
        if med(pre[-_hp:]) - med(pre[:_hp]) > 0.05:
            continue
        if med(tail) - med(pre) > 0.10 and min(tail) > med(pre) + 0.05:
            mid = 0.5 * (ta[j - 1] + ta[j])
            if ta[-1] - mid < 7:
                return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        lab, on = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                d = json.load(f)
            t = d["timestamps"]
            v = d["values"]
            lab, on = classify(t, v)
            if on is not None and t:
                on = round(max(float(t[0]), min(float(t[-1]), float(on))), 6)
        except Exception:
            lab, on = "insufficient_data", None
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
