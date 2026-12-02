"""Generate data/orders.csv deterministically (fixed seed).

The file is deliberately a little messy, the way real exports are, so the
agent has to look at the data before it can answer correctly:
  - region values vary in case and have stray spaces ("North", " north", "NORTH ")
  - discount is blank for about a third of rows (blank means no discount)
  - status mixes completed / refunded / cancelled
Run:  python data/make_data.py
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 7
N_ORDERS = 1500
OUT = Path(__file__).with_name("orders.csv")

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.32, 0.22, 0.26, 0.20]
PRODUCTS = {
    "Electronics": [("Headphones", 89.0), ("Keyboard", 49.5), ("Monitor", 219.0), ("Webcam", 64.0)],
    "Home": [("Lamp", 34.0), ("Kettle", 42.5), ("Blender", 79.0)],
    "Office": [("Notebook", 4.5), ("Pen Set", 12.0), ("Desk Organizer", 27.0)],
    "Outdoor": [("Water Bottle", 18.0), ("Backpack", 59.0), ("Tent", 189.0)],
}
REFUND_RATE = {"Electronics": 0.09, "Home": 0.06, "Office": 0.03, "Outdoor": 0.14}


def messy_region(r: str, rng: random.Random) -> str:
    """Return the region spelled one of several inconsistent ways."""
    variant = rng.random()
    if variant < 0.70:
        return r
    if variant < 0.82:
        return r.lower()
    if variant < 0.90:
        return r.upper()
    if variant < 0.95:
        return " " + r
    return r + " "


def main() -> None:
    rng = random.Random(SEED)
    start = date(2024, 7, 1)
    span_days = (date(2025, 12, 31) - start).days
    customers = [f"C{n:04d}" for n in range(1, 301)]
    # A few heavy customers so "top customers" questions have a clear answer.
    cust_weights = [1.0] * len(customers)
    for i, w in [(16, 9.0), (41, 7.5), (87, 6.0), (122, 4.8)]:
        cust_weights[i] = w

    rows = []
    for i in range(N_ORDERS):
        category = rng.choice(list(PRODUCTS))
        product, price = rng.choice(PRODUCTS[category])
        roll = rng.random()
        if roll < REFUND_RATE[category]:
            status = "refunded"
        elif roll < REFUND_RATE[category] + 0.05:
            status = "cancelled"
        else:
            status = "completed"
        discount = "" if rng.random() < 0.35 else f"{rng.choice([0.05, 0.1, 0.15, 0.2]):.2f}"
        rows.append(
            {
                "order_id": f"O{100000 + i}",
                "order_date": (start + timedelta(days=rng.randint(0, span_days))).isoformat(),
                "customer_id": rng.choices(customers, weights=cust_weights)[0],
                "region": messy_region(rng.choices(REGIONS, weights=REGION_WEIGHTS)[0], rng),
                "category": category,
                "product": product,
                "quantity": rng.choices([1, 2, 3, 4, 5], weights=[50, 25, 12, 8, 5])[0],
                "unit_price": f"{price:.2f}",
                "discount": discount,
                "status": status,
            }
        )
    rows.sort(key=lambda r: r["order_date"])

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
