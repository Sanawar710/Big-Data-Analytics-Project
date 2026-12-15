# Market basket analysis (FPGrowth)

## product level

| item_col | min_support | min_confidence | baskets | baskets_with_2plus_items | frequent_itemsets | frequent_itemsets_size_ge_2 | rules | max_lift | min_lift | rules_lift_gt_1 | max_confidence | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| product_name | 0.0100 | 0.1000 | 57349 | 44517 | 108 | 99 | 261 | 0.9540 | 0.7535 | 0 | 0.3342 | 5.2000 |

Top rules by lift:

| antecedent | consequent | support | confidence | lift |
|---|---|---|---|---|
| O'Brien Men's Neoprene Life Vest | Nike Men's Free 5.0+ Running Shoe | 0.0533 | 0.1842 | 0.9540 |
| Nike Men's Free 5.0+ Running Shoe | O'Brien Men's Neoprene Life Vest | 0.0533 | 0.2762 | 0.9540 |
| Perfect Fitness Perfect Rip Deck | O'Brien Men's Neoprene Life Vest | 0.0968 | 0.2730 | 0.9428 |
| O'Brien Men's Neoprene Life Vest | Perfect Fitness Perfect Rip Deck | 0.0968 | 0.3342 | 0.9428 |
| Nike Men's CJ Elite 2 TD Football Cleat | Under Armour Girls' Toddler Spine Surge Runni | 0.0527 | 0.1612 | 0.9421 |
| Under Armour Girls' Toddler Spine Surge Runni | Nike Men's CJ Elite 2 TD Football Cleat | 0.0527 | 0.3081 | 0.9421 |
| Pelican Sunstream 100 Kayak | Diamondback Women's Serene Classic Comfort Bi | 0.0482 | 0.2015 | 0.9407 |
| Diamondback Women's Serene Classic Comfort Bi | Pelican Sunstream 100 Kayak | 0.0482 | 0.2248 | 0.9407 |
| Perfect Fitness Perfect Rip Deck | Diamondback Women's Serene Classic Comfort Bi | 0.0714 | 0.2014 | 0.9400 |
| Diamondback Women's Serene Classic Comfort Bi | Perfect Fitness Perfect Rip Deck | 0.0714 | 0.3332 | 0.9400 |
| Nike Men's CJ Elite 2 TD Football Cleat | Field & Stream Sportsman 16 Gun Fire Safe | 0.0810 | 0.2476 | 0.9375 |
| Field & Stream Sportsman 16 Gun Fire Safe | Nike Men's CJ Elite 2 TD Football Cleat | 0.0810 | 0.3066 | 0.9375 |
| Nike Men's Dri-FIT Victory Golf Polo | Pelican Sunstream 100 Kayak | 0.0694 | 0.2232 | 0.9338 |
| Pelican Sunstream 100 Kayak | Nike Men's Dri-FIT Victory Golf Polo | 0.0694 | 0.2906 | 0.9338 |
| Nike Men's Dri-FIT Victory Golf Polo | Nike Men's CJ Elite 2 TD Football Cleat | 0.0948 | 0.3046 | 0.9314 |

## category level

| item_col | min_support | min_confidence | baskets | baskets_with_2plus_items | frequent_itemsets | frequent_itemsets_size_ge_2 | rules | max_lift | min_lift | rules_lift_gt_1 | max_confidence | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| category_name | 0.0100 | 0.1000 | 57349 | 44502 | 123 | 106 | 268 | 0.9622 | 0.7564 | 0 | 0.3346 | 1.8000 |

Top rules by lift:

| antecedent | consequent | support | confidence | lift |
|---|---|---|---|---|
| Electronics | Camping & Hiking | 0.0110 | 0.2061 | 0.9622 |
| Cardio Equipment | Indoor/Outdoor Games | 0.0544 | 0.2753 | 0.9511 |
| Indoor/Outdoor Games | Cardio Equipment | 0.0544 | 0.1880 | 0.9511 |
| Electronics | Indoor/Outdoor Games | 0.0146 | 0.2738 | 0.9456 |
| Cleats | Indoor/Outdoor Games | 0.0969 | 0.2729 | 0.9428 |
| Indoor/Outdoor Games | Cleats | 0.0969 | 0.3346 | 0.9428 |
| Electronics | Women's Apparel | 0.0156 | 0.2927 | 0.9408 |
| Water Sports | Camping & Hiking | 0.0483 | 0.2015 | 0.9406 |
| Camping & Hiking | Water Sports | 0.0483 | 0.2253 | 0.9406 |
| Cleats | Camping & Hiking | 0.0715 | 0.2015 | 0.9404 |
| Camping & Hiking | Cleats | 0.0715 | 0.3338 | 0.9404 |
| Men's Footwear | Fishing | 0.0810 | 0.2476 | 0.9375 |
| Fishing | Men's Footwear | 0.0810 | 0.3066 | 0.9375 |
| Men's Footwear | Shop By Sport | 0.0541 | 0.1655 | 0.9370 |
| Shop By Sport | Men's Footwear | 0.0541 | 0.3064 | 0.9370 |
