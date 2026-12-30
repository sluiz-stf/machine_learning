import argparse
import json
from pathlib import Path

from .dataset import simulate
from .experiment import evaluate, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classic", action="store_true", help="Skip optional PyTorch model"
    )
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for calendar, seed in [("business", 42), ("continuous", 43)]:
        bars = simulate(calendar, seed)
        rows = evaluate(bars, seed, deep=not args.classic)
        rows.to_csv(out / f"{calendar}.csv")
        results[calendar] = {
            "seed": seed,
            "metrics": [summary(rows)] + [summary(g) for _, g in rows.groupby("fold")],
            "series": rows[
                ["fold", "target_time", "next_high", "Persistence", "Ridge"]
                + ([] if args.classic else ["LSTM"])
            ]
            .assign(target_time=rows.target_time.astype(str))
            .to_dict("records"),
        }
        print(calendar, results[calendar]["metrics"][0])
    payload = json.dumps(results, allow_nan=False)
    (out / "results.json").write_text(payload, encoding="utf8")
    page = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    (out / "index.html").write_text(page.replace("/*DATA*/", payload), encoding="utf8")


if __name__ == "__main__":
    main()
