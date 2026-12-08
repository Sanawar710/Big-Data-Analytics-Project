# DataCo Smart Supply Chain: Data Profile

Every number here was computed with PySpark by `python scripts/run_profile.py`
(`src/ingestion/profiling.py`) on the raw files. Machine-readable outputs are in
[`results/profile/`](../results/profile/): `profile_summary.json` plus one CSV per table.
Profiling run: Spark 4.1.4 / Scala 2.13.17 / Java 17.0.12 / Python 3.13.14, `local[*]` (8 cores), 251 s.

Source: Kaggle `shashwatwork/dataco-smart-supply-chain-for-big-data-analysis`
(Constante, Silva & Pereira, Mendeley Data, 2019). Copied from `archive.zip` into `data/raw/` unmodified.

## 1. Files and encoding

| File | Size | Physical lines | Rows | Encoding |
|---|---|---|---|---|
| `DataCoSupplyChainDataset.csv` | 91.5 MB | 180,520 | 180,519 + header | **Windows-1252** |
| `tokenized_access_logs.csv` | 91.0 MB | 469,978 | 469,977 + header | ASCII |
| `DescriptionDataCoSupplyChain.csv` | 3.4 KB | 53 | 52 field descriptions | ASCII |

**Encoding evidence.** The main CSV is not UTF-8: the first invalid byte is at offset 1709 (`Rajast\xe1n`).
It is also not strictly ISO-8859-1. The file contains 28 distinct non-ASCII byte values. Three of them,
0x8A, 0x8E and 0x92, are control characters in latin-1 but `Š`, `Ž` and `’` in cp1252 (`Šiauliai`,
`Žilina`, `Cox’s B?z?r`). `charset_normalizer` guessed cp1250, but cp1250 would turn `São` into `Săo`
and `ñ` into `ń`, so it is wrong.

- Read as UTF-8, **66,332 rows** contain the U+FFFD replacement character. Read as windows-1252, **0 rows** do.
- Spark 4 accepts only utf-8 / iso-8859-1 / us-ascii / utf-16 / utf-32 for CSV unless
  `spark.sql.legacy.javaCharsets=true`. That flag is set in `configs/config.yaml`.
- The source is already lossy in a few places: 6 distinct `Order City` values contain a literal `?`
  (e.g. `Cox’s B?z?r`). This cannot be repaired.
- No quoted field spans lines (physical lines = rows + 1), so the faster line-based reader is safe.

## 2. Shape and quality

- **180,519 rows × 53 columns.** Inferred types: 25 string, 16 int, 12 double. Both date columns are
  strings in `M/d/yyyy H:mm` format and parse with 0 failures.
- **Duplicates:** 0 exact duplicate rows, and still 0 when `Order Item Id` is ignored.
- **Nulls** are almost absent: `Order Zipcode` 155,679 (86.2%), `Product Description` 180,519 (100%),
  `Customer Lname` 8, `Customer Zipcode` 3. Every other column is complete.
- **Synthetic placeholders.** `Customer Fname`=`Mary` in 65,150 rows, `Customer Lname`=`Smith` in 64,104,
  `Customer City`=`Caguas` in 66,770. Each of the 18 `Order Item Discount Rate` levels appears in about
  10,029 rows, and real shipping days are uniformly spread within each shipping mode (§6). The
  data was generated, not logged.

### Target: `Late_delivery_risk`

| Value | Rows | Share |
|---|---|---|
| 1 (late) | 98,977 | **54.83%** |
| 0 (not late) | 81,542 | **45.17%** |

This is the **opposite** of the commonly quoted "55% not late / 45% late". Late is the majority class.
The classes are mildly imbalanced, so accuracy alone is not enough and PR-AUC / F1 are reported too.

## 3. Time coverage, granularity, entities

- **Order dates:** 2015-01-01 00:00 → 2018-01-31 23:38 (1,127 calendar days, all with orders).
  Shipping dates: 2015-01-03 → 2018-02-06.
- **Daily volume is almost flat:** 47–69 orders per day, median 58. Total weekly quantity has a
  coefficient of variation of 5.7% and lag-1 autocorrelation 0.28.
- **Granularity:** one row per order item. 65,752 orders; rows per order are 1 (19,850 orders) or 2–5
  (about 11.4k each). Within every order, the target, order timestamp, shipping mode, order status,
  customer, real shipping days and destination city are constant (100% of orders). So splitting by
  order date automatically keeps all items of an order together.
- **Entities:** 20,652 customers · 118 products · 50 category names (51 ids) · 11 departments ·
  5 markets · 23 order regions · 164 order countries · 1,089 order states · 3,597 order cities.
  Customers (and stores) are only in 2 countries (`EE. UU.`, `Puerto Rico`). Orders ship worldwide.

### Two generator artifacts that shape every experiment

1. **Markets rotate in time blocks.** Most months contain orders from a single market:
   LATAM (2015-01→05) → Europe (2015-05→10) → Pacific Asia (2015-10→2016-04) → USCA (2016-04→08) →
   all five markets (2016-08→2017-01) → LATAM (2017-02→06) → Europe (2017-06→11) → Pacific Asia (2017-11→2018-01).
   See `results/figures/profile_monthly_orders_by_market.png` and `monthly_orders_by_market.csv`.
   As a result, Market / Region / Country are strongly confounded with time.
2. **Regime break on 2017-10-01.** From October 2017, rows equal orders (one item per order),
   only 8–20 products are sold per month (54 before), and monthly sales fall from about 1.1M to 0.33M.
   Of the 8,403 customers after the break, only 81 appear before it. Of the 31 products, only 13 do.

## 4. Columns to drop and why

| Group | Columns | Reason |
|---|---|---|
| PII | Customer Email, Customer Password, Customer Fname, Customer Lname, Customer Street, Customer Zipcode | Personal / quasi-identifying. Email and Password are also constant (`XXXXXXXXX`). |
| Constant / empty | Product Description (100% null), Product Status (always 0), Email, Password | No information |
| Near-empty | Order Zipcode | 86.2% null |
| Exact duplicates | Benefit per order (= Order Profit Per Order, 100% equal), Sales per customer (= Order Item Total, 100%), Order Item Product Price (= Product Price, 100%), Order Customer Id (= Customer Id), Order Item Cardprod Id (= Product Card Id), Product Category Id (= Category Id), Product Image (1:1 with Product Name) | Redundant copies |
| Derived monetary | Sales = Order Item Product Price × Quantity (100%); Order Item Total = Sales − Discount (100%); Discount ≈ Sales × Discount Rate (94.4% within 0.02) | Keep only the components a model needs, to avoid exact collinearity in LR |
| ID-like | Order Item Id (unique per row), Order Id, Customer Id | Identifiers. Order Id vs Order Item Id r = 0.9996, so IDs are sequential **in time** and would leak the time order. Kept only as keys for joins, grouping and splits. |
| Id ↔ name | Category Id, Department Id | Redundant with names (except `Electronics`, which has 2 ids: 13 and 37) |

## 5. Leakage audit: which columns are known when the order is placed?

`Late_delivery_risk` is (by construction) **real shipping days > scheduled shipping days, except for cancelled shipments**:

- The rule `late == (Days for shipping (real) > Days for shipment (scheduled))` holds for 97.55% of rows.
  **All 4,423 exceptions have `Delivery Status = Shipping canceled`**, where the target is always 0.
- `Delivery Status` determines the target exactly: `Late delivery` ⇔ 1. `Advance shipping`, `Shipping on time`
  and `Shipping canceled` ⇔ 0 (`crosstab_delivery_status_x_target.csv`).
- `shipping date (DateOrders)` − `order date` = real shipping days exactly in 94.6% of rows, and ±0.5 day
  for the rest. The ship date therefore encodes the real days.
- `Order Status` is the order's lifecycle state, recorded **after** placement. `CANCELED` (3,692) and
  `SUSPECTED_FRAUD` (4,062) rows always have target 0 and Delivery Status `Shipping canceled`.

**Decision (late-delivery task).** Features are built only from information available when the order is placed:

| Status | Columns |
|---|---|
| **Excluded: target leak** | Days for shipping (real), Delivery Status, shipping date (DateOrders), Late_delivery_risk |
| **Excluded: post-placement state** | Order Status |
| **Excluded by default, ablation in Phase 2** | Order Item Profit Ratio, Order Profit Per Order. Realised profit may include fulfilment costs and the field description doesn't say. |
| **Allowed (order-time)** | Shipping Mode, Days for shipment (scheduled) (the promised SLA, fully determined by mode: Same Day=0, First=1, Second=2, Standard=4), Type (payment), Customer Segment, customer/store location (Customer Country/State/City, Latitude, Longitude), destination (Market, Order Region, Order Country, Order State/City), product (Department, Category, Product Name), Product Price, Order Item Quantity, Order Item Discount Rate, Order Item Discount, Sales, Order Item Total, and calendar features of the order timestamp (month, day of week, hour) |

A code-level leakage guard (Phase 2) will assert that no excluded column reaches any feature vector.
A clearly labelled "leaky" run will show how much the metrics inflate when these columns are included.

## 6. Where the learnable signal actually is

These checks (`signal_checks` in `profile_summary.json`) decide which subproblems are worth modelling.

**Late delivery: the signal is the shipping mode, and little else.**

| Shipping mode | Scheduled days | Real days observed | Late rate (all) | Late rate (excl. cancelled) |
|---|---|---|---|---|
| First Class | 1 | always 2 | 0.953 | **1.000** |
| Second Class | 2 | 2–6, uniform | 0.766 | 0.798 |
| Same Day | 0 | 0 or 1, ~50/50 | 0.457 | 0.479 |
| Standard Class | 4 | 2–6, uniform | 0.381 | 0.398 |

- Real shipping days look **uniformly random within each mode**. Late rate barely moves across Market
  (0.544–0.552), Customer Segment (0.547–0.551) or Department (0.544–0.589). Order Region varies
  0.488–0.580 and Type 0.485–0.575; part of Type's spread is because only TRANSFER orders get cancelled.
- A customer's previous order being late does not predict the next one (0.545 vs 0.553).
- The trivial rule "predict the majority class of the order's shipping mode" scores **accuracy 0.6953**
  on the full data. This is the realistic reference point. Without leaky columns, every baseline
  should land close to it, and Phase 2 reports it alongside the learned models. Near-perfect accuracy on
  this target is only reachable with the leaky columns in §5; Phase 2's labelled leaky run will measure how much.

**Suspected fraud: almost no signal beyond payment type.**
- `SUSPECTED_FRAUD`: 4,062 rows / **1,488 orders = 2.26% of orders**. It occurs **only** with `Type = TRANSFER`
  (8.14% of TRANSFER rows; 0% for CASH, DEBIT and PAYMENT).
- Within TRANSFER, the fraud rate is flat across Market (0.074–0.086), Segment (0.075–0.086) and Shipping Mode
  (0.079–0.088). Department (0.071–0.107) and Order Region (0.044–0.109) vary slightly over small groups.
- An earlier fraud order by the same customer does not raise the next TRANSFER order's fraud rate (0.075 vs 0.080).
- `Delivery Status = Shipping canceled` and `Late_delivery_risk = 0` hold for every fraud row, so both leak this label too.

**Demand: near-constant series.** Weekly quantity per department before the break has CV 7–35% and
lag-1 autocorrelation from −0.12 to 0.59 (`weekly_demand_by_department.csv`). Per-market series switch on
and off with the rotation, and the last 4 months are a different regime.

**Market basket: no complementarity.** Among the 43 category pairs with support ≥ 1%, the largest lift is
**0.96**. All are at or below independence. The 99th-percentile lift (9.3) comes from rare pairs that
merely share a time block of the product catalogue.

**Recommendation: popularity dominates.** The customer×product matrix (20,652 × 118) has 101,196 non-zero
cells (density 4.15%). The top 10 products account for 77% of customer–product pairs. 43% of customers
order only once. Only 23.0% of a customer's later products repeat their first order, which is about what
popularity alone predicts. After the regime break, 99% of customers are new, so a time-based evaluation
would be almost entirely cold-start.

## 7. Access logs (`tokenized_access_logs.csv`)

469,977 web page-view events, 2017-09-01 11:00 → 2018-02-01 04:58. Columns: Product, Category, Date, Month, Hour,
Department, ip, url. 76 products, 72 of which match a `Product Name` in the main file. 3,340 distinct IPs.
There is no customer or order key, so it can only be joined by product and date. The window overlaps the
regime break, so it is not used by the four core subproblems. It is noted as an optional extension.

## 8. Is this "big data"?

No. 180,519 rows and 91.5 MB fit comfortably in a laptop's memory, and pandas would handle it. The project
therefore demonstrates **big-data engineering** rather than claiming big data:

- one raw CSV read, then partitioned Parquet for every downstream job;
- Spark SQL / DataFrame pipelines with no row-level pandas;
- MLlib `Pipeline`s;
- broadcast joins, window functions and caching;
- a scalability benchmark on synthetically replicated data (1×, 10×, 50×; clearly labelled synthetic,
  never used for reported accuracy) across `local[N]` core counts and shuffle-partition settings.

The data is also synthetic (§2, §3, §6), which caps what any model can learn. That limitation is reported
rather than hidden.

## 9. Reproduce

```bash
.venv/Scripts/python scripts/run_profile.py      # Windows; ~4 min on 8 cores
```
