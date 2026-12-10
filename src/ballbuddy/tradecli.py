import argparse, json
from .execution import Execution


def main():
    p = argparse.ArgumentParser(prog="ballbuddy-execution")
    p.add_argument("--root", default="data")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("orders")
    a = s.add_parser("submit")
    a.add_argument("--ticker", required=True)
    a.add_argument("--side", choices=["bid", "ask"], required=True)
    a.add_argument("--count", type=int, required=True)
    a.add_argument("--price", required=True)
    a.add_argument("--confirm-live", action="store_true")
    a = s.add_parser("cancel")
    a.add_argument("--order-id", required=True)
    a.add_argument("--confirm-live", action="store_true")
    args = p.parse_args()
    e = Execution(args.root)
    if args.cmd == "submit":
        r = e.submit(args.ticker, args.side, args.count, args.price, args.confirm_live)
    elif args.cmd == "cancel":
        r = e.cancel(args.order_id, args.confirm_live)
    else:
        r = e.orders()
    print(json.dumps(r, indent=2, default=str))


if __name__ == "__main__":
    main()
