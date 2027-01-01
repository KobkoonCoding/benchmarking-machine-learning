"""Fetch every data file once. `download.py --record` writes the fingerprints instead of checking them."""
import sys

from fiveideas import data
from fiveideas.common import stock_prices

if __name__ == "__main__":
    wanted = [n for n in data.SOURCES if stock_prices() and "--no-prices" not in sys.argv or not n.startswith("prices")]
    for name in wanted:
        print(name, data.fetch(name).stat().st_size, flush=True)
    if "--record" in sys.argv:
        data.record_fingerprints()
