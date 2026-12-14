import argparse
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

base = Path(__file__).resolve().parents[1] / "ebsd"
sys.path.insert(0, str(base))
from crystal import edge, scale

here = base / "results"
shape = (80, 96, 96)


def event_rates(q, ph, pitch, valid):
    d = dict(quat=q, phase=np.where(valid, ph, 0).astype("i1"), spacing=pitch, hex=1)
    bits = edge(d)
    out = {}
    for k, b in [("H", 1), ("I", 2)]:
        z, y, x = ((bits & b) > 0).mean(0) * scale(d) * 1000
        out[k] = [z, y, x, (z + y + x) / 3, z - (y + x) / 2, x - y]
    return out


def run(raw_file, final_file):
    here.mkdir(exist_ok=True)
    with raw_file.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "1ba705a1d716ee9b51e3224868ade7a70b57527facd0a7da1cf3e905261ffa46"
        )
    with final_file.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "f90e5b658dfbfa7c202c6284499a8b065dd79f54d67f9a32c4cf9cd9f460d5b2"
        )
    with h5py.File(final_file) as proc, h5py.File(raw_file) as raw:
        container = proc["DataContainers/ImageDataContainer"]
        c = container["CellData"]
        pyx = c["Phases"].shape[1:3]
        num = shape[0]
        sample_keys = [int(k) for k in raw if k.isdigit()]
        assert len(sample_keys) == 121
        views = [
            np.load(base / "cache" / ("ti64" + ("_" + str(j) if j else "") + ".npz"))
            for j in range(5)
        ]
        startz = int(views[0]["start"][0])
        pitch = views[0]["spacing"]

        outshape = (5, *shape)
        Q = np.zeros((*outshape, 4), np.float32)
        P = np.zeros(outshape, np.int8)
        CI = np.zeros(outshape, np.float32)
        CIp = np.zeros(outshape, np.float32)
        iqOK = np.zeros(outshape, bool)
        native = np.zeros(outshape, bool)

        rawpitch = float(raw["X Resolution"][0])
        assert np.isclose(rawpitch, 0.6)
        yy, xx = np.indices(pyx)
        sy, sx = np.meshgrid(
            np.arange(28, pyx[0] - 26, 9), np.arange(20, pyx[1] - 22, 9), indexing="ij"
        )
        ids = sorted(sample_keys)
        ny = int(raw[str(ids[0]) + "/Header/NROWS"][0])
        nx = int(raw[str(ids[0]) + "/Header/NCOLS_EVEN"][0])
        C = np.stack([raw[str(k) + "/Data/Confidence Index"][:].reshape(ny, nx) for k in ids])
        IQ = np.stack([raw[str(k) + "/Data/Image Quality"][:].reshape(ny, nx) for k in ids])
        rows = []
        for iz, z in enumerate(range(startz, startz + num)):
            X = np.rint(c["X Position"][z, :, :, 0] / rawpitch).astype(int)
            Y = np.rint(c["Y Position"][z, :, :, 0] / rawpitch).astype(int)

            dx = X + xx
            dy = Y - yy
            keys_, cnt = np.unique(
                np.stack([dx, dy], axis=-1).reshape(-1, 2), axis=0, return_counts=True
            )
            xoff, yoff = keys_[cnt.argmax()]
            Xr = xoff - xx
            Yr = yoff + yy
            original = (X == Xr) & (Y == Yr)
            iq = c["Image Quality"][z, :, :, 0]
            ci = c["Confidence Index"][z, :, :, 0]
            ix = (sy, sx)
            ux = X[ix]
            uy = Y[ix]
            ok = (ux >= 0) & (ux < nx) & (uy >= 0) & (uy < ny) & original[ix]
            score = np.mean(
                (C[:, uy[ok], ux[ok]] == ci[ix][ok]) & (IQ[:, uy[ok], ux[ok]] == iq[ix][ok]), axis=1
            )
            plane = 121 - z
            ix0 = ids.index(plane)
            runner = np.max(np.delete(score, ix0))
            top = score[ix0]
            assert top > 0.65 and top >= runner, (z, plane, runner, top)

            ties = [ids[k] for k in np.flatnonzero(score >= top - 1.0e-10) if k != ix0]
            for other in ties:
                for field in (
                    "PhaseData",
                    "Confidence Index",
                    "Image Quality",
                    "Phi1",
                    "Phi",
                    "Phi2",
                ):
                    assert np.array_equal(
                        raw[f"{other}/Data/{field}"][:], raw[f"{plane}/Data/{field}"][:]
                    ), (z, plane, other, field)

            g = raw[str(plane) + "/Data"]
            rphase = g["PhaseData"][:].reshape(ny, nx)
            eu = np.stack([g[key][:].reshape(ny, nx) for key in ("Phi1", "Phi", "Phi2")], axis=-1)
            for j, d in enumerate(views):
                _, a, b = d["start"]
                sl = np.s_[a : a + 96, b : b + 96]
                rawsl = Yr[sl], Xr[sl]
                assert (
                    (rawsl[0] >= 0).all()
                    and (rawsl[0] < ny).all()
                    and (rawsl[1] >= 0).all()
                    and (rawsl[1] < nx).all()
                )
                q = Rotation.from_euler("ZXZ", eu[rawsl].reshape(-1, 3)).as_quat(scalar_first=True)
                Q[j, iz] = q.reshape(96, 96, 4).astype("f4")
                P[j, iz] = rphase[rawsl]
                CI[j, iz] = C[ix0][rawsl]
                CIp[j, iz] = ci[sl]
                iqOK[j, iz] = IQ[ix0][rawsl] == iq[sl]
                native[j, iz] = original[sl]
            rows.append(
                dict(
                    z=z,
                    raw_plane_id=plane,
                    origin_x=xoff,
                    origin_y=yoff,
                    modal_xy_fraction=original.mean(),
                    exact_twofield_match_at_modal_sites=top,
                    next_best_match=runner,
                    identical_tied_records=len(ties),
                )
            )
    pd.DataFrame(rows).to_csv(here / "raw_alignment.csv", index=False)
    assert np.all(np.abs(np.diff([r["raw_plane_id"] for r in rows])) == 1)
    rate = []
    qa = []
    for j, d in enumerate(views):
        dp = d["phase"]
        dq = d["quat"]
        np.savez(
            base / "cache" / f"raw_ti64_{j}.npz",
            quat=Q[j],
            phase=P[j],
            confidence=CI[j],
            spacing=pitch,
            hex=1,
        )

        stable = (CI[j] == CIp[j]) & iqOK[j] & native[j]
        qa.append(
            dict(
                window=j,
                stage_coordinate_mode_fraction=native[j].mean(),
                exact_quality_pair_fraction=stable.mean(),
                phase_agreement_if_unchanged=np.mean(P[j][stable] == dp[stable]),
                raw_zero_phase=(P[j] == 0).mean(),
                beta_raw=np.mean(P[j] == 2),
                beta_final=np.mean(dp == 2),
                phase_disagreement=np.mean(P[j] != dp),
                ci_pass_fraction=np.mean((CI[j] >= 0.01) & (P[j] > 0)),
            )
        )
        assert qa[-1]["phase_agreement_if_unchanged"] > 0.998

        rr = dict(quat=Q[j], phase=P[j], spacing=pitch, hex=1)
        before = edge(rr)
        after = edge(dict(quat=dq, phase=dp, spacing=pitch, hex=1))
        num = dis = pos = inter = 0
        for dim in range(3):
            a = tuple(slice(0, -1) if d_ == dim else slice(None) for d_ in range(3))
            b = tuple(slice(1, None) if d_ == dim else slice(None) for d_ in range(3))
            ok = (
                stable[a]
                & stable[b]
                & (P[j][a] == P[j][b])
                & (P[j][a] > 0)
                & (P[j][a] == dp[a])
                & (P[j][b] == dp[b])
            )
            h1 = (before[:, dim].reshape(shape)[a][ok] & 1) > 0
            h2 = (after[:, dim].reshape(shape)[a][ok] & 1) > 0
            num += len(h1)
            dis += (h1 != h2).sum()
            pos += (h1 | h2).sum()
            inter += (h1 & h2).sum()
        qa[-1].update(
            stable_samephase_edges=num, H_discordant=dis, H_union=pos, H_intersection=inter
        )

        for cut in ("all", "ci001", "ci010"):
            support = P[j] > 0
            if cut != "all":
                support &= CI[j] >= (0.01 if cut == "ci001" else 0.10)
            for view, q, ph, mask in [
                ("raw", Q[j], P[j], support),
                ("final_matched", dq, dp, support),
            ]:
                result = event_rates(q, ph, pitch, mask)
                for k, v in result.items():
                    rate.append(
                        dict(window=j, support=cut, view=view, mark=k, **dict(zip("zyxmda", v)))
                    )
        final = event_rates(dq, dp, pitch, np.ones(shape, bool))
        for k, v in final.items():
            rate.append(
                dict(
                    window=j, support="archive", view="final_full", mark=k, **dict(zip("zyxmda", v))
                )
            )
    df = pd.DataFrame(rate)
    df.to_csv(here / "cleanup_windows.csv", index=False)
    df.groupby(["support", "view", "mark"])[list("zyxmda")].mean().to_csv(
        here / "cleanup_summary.csv"
    )
    pd.DataFrame(qa).to_csv(here / "cleanup_qa.csv", index=False)
    print(pd.DataFrame(qa).mean(), flush=True)
    print(df[df.mark == "I"].groupby(["support", "view"])[list("zyxmda")].mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_h5ebsd", type=Path)
    parser.add_argument("final_dream3d", type=Path)
    a = parser.parse_args()
    run(a.raw_h5ebsd, a.final_dream3d)
