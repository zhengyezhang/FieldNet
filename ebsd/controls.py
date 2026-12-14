import numpy as np
import pandas as pd

if __package__:
    from .crystal import RESULTS, arrays, compare, data, edge, scale
    from .estimate import directions, observables
    from .experiment import offset
else:
    from crystal import RESULTS, arrays, compare, data, edge, scale
    from estimate import directions, observables
    from experiment import offset
import sys


def randomvar(y, shape, den):

    N = np.prod(shape)
    m = N // den
    p2, p3, p4 = np.cumprod([(m - i) / (N - i) for i in range(4)])[1:]
    inc = y.reshape(*shape, 3).copy()
    for d in range(3):
        inc[..., d] += np.roll(inc[..., d], 1, d)
    W = directions(np.eye(3))
    D = (y * y).sum(0) @ (W**2)
    P = np.sum((inc.reshape(-1, 3) @ W) ** 2, 0) - 2 * D
    T = (y.sum(0) @ W) ** 2
    return ((p2 - p4) * D + (p3 - p4) * P + (p4 - p2 * p2) * T) / (N * p2) ** 2


def run(k):
    RESULTS.mkdir(exist_ok=True)
    D = data(k)
    shape = D["phase"].shape
    N = np.prod(shape)
    E = edge(D)
    r = []
    loss = []
    shifts = []
    full = np.arange(N, dtype=np.int32).reshape(shape)
    bits = [("H", 1), ("I", 2), ("S", 4)]
    for name, y in observables(E, D):
        if not np.any(y):
            continue
        for den in (4, 8, 16):
            for t, v in zip("zyxmda", randomvar(y, shape, den)):
                r.append(dict(name=k, den=den, mark=name, axis=t, sd_random=max(v, 0) ** 0.5))
    for d in (2, 4, 8, 16):
        for a in range(d):
            S = np.arange(a, shape[0], d)
            temp = D.copy()
            temp["quat"] = D["quat"][S]
            temp["phase"] = D["phase"][S]
            P = edge(temp)[:, 0].reshape(len(S), -1)[:-1]

            def chunk(b):
                return (
                    ((E[:, 0] & b) > 0)
                    .reshape(shape[0], -1)[S[0] : S[-1]]
                    .reshape(len(S) - 1, d, -1)
                    .sum(1)
                )

            valid = chunk(128) == d
            prev = np.roll(full, -d, axis=0).ravel()
            a10 = (compare(*arrays(D), prev) <= 10).reshape(shape[0], -1)[S[:-1]]
            for label, bit in bits:
                A = chunk(bit)
                T = ((P & bit) > 0).astype(int)
                short = (A - T).clip(0)
                hidden = short[valid & a10].sum()
                loss.append(
                    dict(
                        name=k,
                        mark=label,
                        den=d,
                        off=a,
                        n=valid.sum(),
                        fine=A[valid].sum(),
                        coarse=T[valid].sum(),
                        hidden=hidden,
                        other=short[valid].sum() - hidden,
                        created=(T - A).clip(0)[valid].sum(),
                        allfine=int(((E[:, 0] & bit) > 0).sum()),
                        allcoarse=T.sum(),
                    )
                )

    for prob in (0.0, 0.1, 0.25, 0.5, 1.0):
        for i in range(16 if prob else 1):
            rng = np.random.default_rng(offset(k, 8) + i)
            move = rng.choice([0, 1, 2, 3, 4], size=shape[0], p=[1 - prob] + [prob / 4] * 4)
            shift = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])[move]
            tmp = D.copy()
            for s in ["quat", "phase"]:
                tmp[s] = np.stack(
                    [
                        a[1 + b : shape[1] - 1 + b, 1 + c : shape[2] - 1 + c]
                        for a, (b, c) in zip(D[s], shift)
                    ]
                )
            H = edge(tmp)
            for name, bit in bits:
                y = ((H & bit) > 0).mean(0) * scale(tmp)
                shifts.append(dict(name=k, prob=prob, rep=i, mark=name, z=y[0], y=y[1], x=y[2]))
    for name, l in [("random", r), ("loss", loss), ("jitter", shifts)]:
        pd.DataFrame(l).to_csv(RESULTS / f"{name}_{k}.csv", index=False)
    print(k, flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        run(k)
