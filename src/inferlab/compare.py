"""Side-by-side table of benchmark result files.  inferlab-compare results/*.json"""
import json
import sys


def main(paths):
    runs = [json.load(open(p)) for p in paths]
    if not runs:
        print("no results")
        return
    levels = sorted({r["concurrency"] for run in runs for r in run["rows"]})
    print(f"\n{'variant':<16}{'conc':>6}{'tok/s total':>13}{'tok/s/user':>12}"
          f"{'TTFT p50 ms':>13}{'TPOT p50 ms':>13}   vs first")
    for c in levels:
        base = None
        for run in runs:
            row = next((r for r in run["rows"] if r["concurrency"] == c), None)
            if not row:
                continue
            base = base or row
            gain = row["output_tok_s"] / base["output_tok_s"]
            print(f"{run.get('variant', run['label']):<16}{c:>6}{row['output_tok_s']:>13.0f}"
                  f"{row['per_user_tok_s']:>12.1f}{row['ttft_p50_ms']:>13.1f}"
                  f"{row['tpot_p50_ms']:>13.2f}   {gain:.2f}x")
        print()


def cli():
    main(sys.argv[1:])


if __name__ == "__main__":
    cli()
