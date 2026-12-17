"""Print the summary's Table 1 (headline comparison) recomputed from the committed per-frame logs.

Standard library only. Missing and whole PSNR are equal means over the 4 development sequences (391 frames);
the routed gain is the headline row minus each baseline with its 95% 4-sequence cluster-bootstrap interval and
the number of sequences won. replay_pvs_hw.py asserts that these values match SUMMARY_2PAGE.md.
"""
import csv
import gzip
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE / "pvs_hw"))
import replay_pvs_hw as rph  # noqa: E402

HEADLINE = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
TABLE1 = (
    ("B50", "50% scan-time budget (100.0 of 200 line-times)", (
        (HEADLINE, "Adaptive scanner + routed network ensemble"),
        ("pvs_rows__biharmonic", "Adaptive scanner + biharmonic fill"),
        ("pvs_shipped", "Adaptive scanner + spatial filler"),
        ("uniform__ayar_paper", "Uniform row skipping + Ayar et al. (2025) network"),
        ("uniform__biharmonic", "Uniform row skipping + biharmonic fill"),
    )),
    ("B25", "25% scan-time budget (50.0 of 200 line-times)", (
        (HEADLINE, "Adaptive scanner + routed network ensemble"),
        ("pvs_rows__biharmonic", "Adaptive scanner + biharmonic fill"),
        ("pvs_shipped", "Adaptive scanner + spatial filler"),
        ("uniform__ayar_10recipe", "Uniform row skipping + Ayar et al. (2025) network (10-recipe)"),
        ("uniform__biharmonic", "Uniform row skipping + biharmonic fill"),
        ("uniform__bridge", "Uniform row skipping + spatial filler"),
    )),
)


def read_gz(path: Path) -> list:
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    logs = SPIKE / "side_102_pvs_vs_ayar"
    rows = read_gz(logs / "results" / "primary_per_frame.csv.gz")
    rows += read_gz(logs / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz")
    by = {}
    for r in rows:
        by.setdefault((r["budget_tag"], r["arm"]), []).append(r)

    def m4(rs: list, col: str) -> float:
        per_seq = [[float(x[col]) for x in rs if x["sequence"] == s] for s in rph.SCORED_SEQS]
        return sum(sum(v) / len(v) for v in per_seq) / len(per_seq)

    print("Table 1 recomputed from per-frame logs (development, 4 sequences, 391 frames)")
    print(f"{'Method':<63} {'Rows %':>6} {'Missing':>8} {'Whole':>8}  Routed gain [95% interval] (sequences won)")
    for btag, header, arms in TABLE1:
        print(header)
        for arm, label in arms:
            rs = by[(btag, arm)]
            rows_pct = (1.0 - sum(float(x["missing_fraction"]) for x in rs) / len(rs)) * 100.0
            line = f"  {label:<61} {rows_pct:6.1f} {m4(rs, 'PSNR'):8.3f} {m4(rs, 'full_PSNR'):8.3f}  "
            if arm == HEADLINE:
                line += "reference"
            else:
                st = rph._routed_boot_pair(by[(btag, HEADLINE)], rs, "PSNR")
                line += f"{st['pt_eq']:+.3f} dB [{st['lo_eq']:+.3f}, {st['hi_eq']:+.3f}] ({st['seqs_pos']}/4)"
            print(line)


if __name__ == "__main__":
    main()
