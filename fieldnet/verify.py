from itertools import product
import numpy as np
import torch
from data import load, patches, DEVS
from predict import getnet, decode
from adapt import adapt
from design import make
from scipy.spatial.transform import Rotation
from project import flag
from crystal import marks


def check_flip():
    d, m = load("zrnb", "val")
    refs, g, r, y = patches(d, m, np.flatnonzero(~m)[::800])
    phase = d["phase"].ravel()[refs]
    s = np.log(d["spacing"]) - np.log(d["spacing"]).mean()
    g, r, ph, sp = [torch.tensor(x) for x in (g, r, phase, np.tile(s.astype("f"), (len(g), 1)))]
    net = getnet("field61", "cpu")
    with torch.no_grad():
        ref = net(g, r, ph, sp)
        for bits in product((0, 1), repeat=3):
            flips = [a + 1 for a in range(3) if bits[a]]
            comp = net(torch.flip(g, flips), r, ph, sp)
            order = [0] + [1 + 2 * a + (sign ^ bits[a]) for a in range(3) for sign in (0, 1)]
            torch.testing.assert_close(comp, ref[:, order], rtol=1e-5, atol=2e-5)
    print("All eight coordinate reflections on encoded patches passed")


def check_blind():
    d, m = load("zrnb", "val")
    d = {**d, "phase": d["phase"][:, :16, :16], "quat": d["quat"][:, :16, :16]}
    m = make(d["phase"].shape, 8, "mixed", 49)
    d2 = {
        **d,
        "phase": np.where(m, d["phase"], 7),
        "quat": np.where(m[..., None], d["quat"], np.nan),
    }
    outputs = []
    for data in (d, d2):
        net = adapt(getnet("field61", "cpu"), data, m, 12, void_weight=0.60)
        ids, (_, _, z) = decode(data, m, net, "cpu")
        outputs.append((ids, z))
    for a, b in zip(*outputs):
        np.testing.assert_array_equal(a, b)
    print(
        "Changing all hidden orientations and phases left adapted logits and predictions identical"
    )
    rows = np.flatnonzero(m)
    refs, g, dist, y = patches(d, m, rows, True)
    assert not (refs == rows[:, None]).any() and not g[:, 4, 4, 4].any()
    for i in (1, 57, 98):
        data = {k: np.copy(v) for k, v in d.items()}
        data["phase"].flat[rows[i]] = 7
        data["quat"].reshape(-1, 4)[rows[i]] = np.nan
        result = patches(data, m, rows[i : i + 1], True)
        for a, b in zip((refs, g, dist), result):
            np.testing.assert_array_equal(a[i], b[0])
    print("Withheld centre cannot change its own predictors")


def check_marks():
    rng = np.random.default_rng(4131)
    q = Rotation.random(4000, random_state=rng).as_quat(scalar_first=True)
    p = rng.choice(np.array([0, 1, 2], np.int8), len(q), p=[0.05, 0.6, 0.35])
    truth = marks(q, p, 2, (10, 20, 20), np.arange(len(q), dtype="i"))
    for a, step in enumerate((400, 20, 1)):
        for i in range(len(q)):
            if i // step % (10, 20, 20)[a] == (10, 20, 20)[a] - 1:
                continue
            assert (truth[i, a] & 7) == flag(q, p, 2, i, i + step) == flag(q, p, 2, i + step, i)
    print("Local counts match full H/I/S event logic, including reversed endpoints")


if __name__ == "__main__":
    check_flip()
    check_blind()
    check_marks()
