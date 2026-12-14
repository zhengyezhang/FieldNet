import hashlib
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from experiments import aluminium, local_data, masks, probes, registration

ROOT = Path(__file__).resolve().parent
JOBS = ("masks", "probes", "in718", "aa6014")


def main():
    parser = ArgumentParser(description="FieldNet manuscript revision experiments")
    parser.add_argument(
        "job", nargs="?", choices=["all", *JOBS, "download"], default="all"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--raw", type=Path, help="Folder with IA.dream3d and NoIA.dream3d"
    )
    parser.add_argument(
        "--data", type=Path, help="Local experiment ZIP or extracted directory"
    )
    parser.add_argument("--draws", type=int, default=16384)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.job == "download":
        from experiments.download import fetch

        fetch(args.raw or ROOT / "raw")
        return
    if args.draws < 2:
        parser.error("At least two draws are required.")
    with local_data(args.data) as data:
        if args.verify or args.job != "aa6014" or not args.raw:
            if not (data / "inputs").is_dir():
                parser.error("Provide an experiment ZIP or extracted directory via --data.")
        if args.job in ("all", "probes") and (args.verify or args.seed is None):
            config = data / "reference" / "ti_probes.csv"
            if not config.is_file():
                parser.error("Specify --seed when the reference table is unavailable.")
            reference = pd.read_csv(config, usecols=["seed", "repetitions"], nrows=1)
            seed = int(reference.seed.iloc[0])
            if args.verify and (
                args.seed not in (None, seed) or args.draws != reference.repetitions.iloc[0]
            ):
                parser.error("Verification requires the reference seed and draw count.")
            args.seed = seed
        out = args.out.resolve()
        if out in (ROOT, data, data / "inputs", data / "reference"):
            parser.error("Select a separate results directory.")
        run(args, data, out)


def run(args, data, out):
    inputs = data / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    if args.verify:
        for line in (data / "sha256.txt").read_text().splitlines():
            digest, name = line.split("  ")
            path = data / name
            if path.parent not in (inputs, data / "reference"):
                raise ValueError("Unexpected checksum path")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Checksum failed for " + name)
    jobs = JOBS if args.job == "all" else [args.job]
    for job in jobs:
        if job == "masks":
            masks.run(inputs, out)
        if job == "probes":
            probes.run(inputs, out, args.draws, args.seed)
        if job == "in718":
            registration.run(inputs, out)
        if job == "aa6014":
            aluminium.run(inputs, out, args.raw)
        if args.verify:
            verify(job, out, data)


def verify(job, out, data):
    expected = {
        "masks": ["mask_reductions", "error_statistics", "figure5_errors"],
        "probes": [
            "ti_regions",
            "ti_probes",
            "ti_draws",
            "figure4_examples",
            "figure9_edge_contact",
        ],
        "in718": ["in718_registration", "in718_shifts"],
        "aa6014": [
            "aa6014_table2",
            "aa6014_placements",
            "aa6014_registration",
            "IA_shifts",
            "NoIA_shifts",
        ],
    }
    for stem in expected[job]:
        got = pd.read_csv(out / (stem + ".csv"))
        want = pd.read_csv(data / "reference" / (stem + ".csv"))
        pd.testing.assert_frame_equal(
            got, want, check_dtype=False, rtol=1.0e-7, atol=1.0e-7
        )
    print(job, "verified", flush=True)


if __name__ == "__main__":
    main()
