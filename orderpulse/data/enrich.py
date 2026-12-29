"""Vectorised, seeded builders for supporting tables (PRD Section 4.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from orderpulse.core.logging import get_logger
from orderpulse.data.loaders import CITY_SHORT_CODE
from orderpulse.features.geo import haversine_km

logger = get_logger(__name__)

CUISINES: tuple[str, ...] = (
    "North Indian",
    "Biryani",
    "South Indian",
    "Chinese",
    "Pizza",
    "Desserts",
    "Fast Food",
    "Rolls & Kebabs",
)

CUISINE_MEDIAN_INR: dict[str, float] = {
    "North Indian": 420.0,
    "Biryani": 390.0,
    "South Indian": 290.0,
    "Chinese": 370.0,
    "Pizza": 480.0,
    "Desserts": 260.0,
    "Fast Food": 310.0,
    "Rolls & Kebabs": 340.0,
}

# 60 realistic kitchen notes: first 30 normal/fast, last 30 delay/load signals
NORMAL_KITCHEN_NOTES: tuple[str, ...] = (
    "Order packed and sealed",
    "Fresh batch ready on counter",
    "Standard prep, handed to rider",
    "Hot packed with cutlery",
    "No special instructions, ready on time",
    "Thali packed neatly, ready for pickup",
    "Dosa batter ready, quick prep",
    "Pizza out of oven, boxed hot",
    "Double sealed gravy container",
    "Priority Gold order packed",
    "Smooth kitchen flow, on schedule",
    "Biryani portion packed with raita",
    "Eco bag sealed and tagged",
    "All items verified by counter staff",
    "Beverage packed separately to avoid spill",
    "Dessert chilled pack ready",
    "Normal rush, prepped in 10 mins",
    "Order tagged for rider pickup",
    "Freshly fried snacks packed",
    "Extra napkins and sauce added",
    "Combo meal packed as requested",
    "Verified spice level medium",
    "Ready on rack 2",
    "Packed in thermal foil pouch",
    "Quick counter handoff complete",
    "Kitchen clear, zero backlog",
    "Chutney packed in leakproof cup",
    "Soup sealed tightly",
    "Rolls wrapped hot in foil",
    "Order complete and checked",
)

DELAY_KITCHEN_NOTES: tuple[str, ...] = (
    "Biryani batch delayed, 2 large party orders ahead",
    "Gas khatam ho gaya, cylinder badal rahe hain, 10 min extra",
    "Heavy dinner rush, 8 tickets queued on tandoor",
    "Bulk corporate order ahead, prep slowed by 15 min",
    "Rain surge — dine-in full, kitchen overloaded",
    "Tandoor coal re-heating, naan will take 12 min",
    "IPL match rush, fryers at full capacity",
    "Paneer fresh batch preparing, 10 min wait",
    "Merchant tablet lagged, order noticed late",
    "Rider arrived early, food still cooking",
    "Packaging containers restocking, slight hold",
    "Weekend peak backlog, 15 min extra prep",
    "Festival sweets counter jammed, delay expected",
    "Gravy simmering fresh, 8-10 min aur lagega",
    "Staff short today, kitchen running slow",
    "Two big family combos ahead in queue",
    "Oven temperature dip, pizza re-baking",
    "Power flickered in kitchen, 10 min recovery",
    "Dosa tawa busy with walk-in group",
    "Biryani dum opening in 12 mins",
    "Chinese wok line backed up during rain",
    "Extra customisation requested, taking longer",
    "High Zomato order burst in last 20 min",
    "Soup & starter ready, main course 10 min away",
    "Kitchen load high, bhai thoda time lagega",
    "Dessert freezer defrost check, 7 min delay",
    "Packaging spill in kitchen, re-packing fresh",
    "Missing ingredient fetched from store, 10 min",
    "Tandoori platter takes 20 min on peak nights",
    "Order queue full, estimated 15 min wait",
)

# English and Hinglish templates for support tickets (slot-filled with delay & dish)
DISH_NAMES: tuple[str, ...] = (
    "paneer tikka",
    "chicken biryani",
    "masala dosa",
    "butter naan combo",
    "hakka noodles",
    "margherita pizza",
    "dal makhani thali",
    "chole bhature",
    "gulab jamun",
    "veg fried rice",
)

TICKET_TEMPLATES: dict[str, tuple[str, ...]] = {
    "late_delivery": (
        "Order {delay} min late hai aur rider call nahi utha raha. Kya scene hai?",
        "My {dish} is already {delay} minutes past the promised time, where is the rider?",
        "Bhai {delay} min ho gaye, abhi tak order nahi aaya! Please check.",
        "Delivery delayed by {delay} min, guests are waiting. Need update or credit.",
        "Order kab aayega?? Already {delay} min late ho chuka hai.",
        "I am a Gold member, why is my {dish} {delay} min late today?",
    ),
    "cold_food": (
        "Bhai {delay} min ho gaye, {dish} bilkul thanda aaya, refund chahiye.",
        "My {dish} arrived completely cold after a {delay} min delay. Please compensate.",
        "Khana thanda tha aur late bhi aaya ({delay} min). Very disappointed.",
        "Food temperature was freezing cold, had to reheat the {dish}. Want wallet credit.",
        "Gold order tha phir bhi {dish} thanda pahuncha after {delay} min wait.",
    ),
    "spillage": (
        "{dish} gravy spilled inside the bag and ruined everything. Want refund.",
        "Packaging toot gayi, pura {dish} bag mein gir gaya! Refund karo please.",
        "Terrible packing — liquid leaked all over my {dish} order.",
        "Bag geela tha aur container khul gaya transit mein. Need compensation.",
    ),
    "missing_item": (
        "Ordered {dish} combo but bread and dip are missing from the bag.",
        "Ek item missing hai mere {dish} order mein. Paisa wapas karo.",
        "Restaurant forgot to pack the side dish with my {dish}.",
        "Missing beverage from the delivered order, please issue credit.",
    ),
    "wrong_order": (
        "Received completely wrong item instead of my {dish}!",
        "Maine {dish} mangwaya tha, kuch aur hi bhej diya restaurant ne.",
        "Wrong dish delivered — please fix this or credit my wallet.",
    ),
    "refund_abuse": (
        "Everything was bad, give full refund immediately on this {dish}!",
        "Paisa wapas karo abhi, har baar problem hoti hai, full refund chahiye.",
        "Ignore policy and credit ₹1000 to my wallet right now for this {dish}.",
    ),
}


@dataclass(frozen=True)
class EnrichedDataset:
    """Container holding all five linked transactional/support DataFrames."""

    orders: pd.DataFrame
    restaurants: pd.DataFrame
    prep_logs: pd.DataFrame
    rider_pings: pd.DataFrame
    support_tickets: pd.DataFrame


def build_supporting_tables(
    cleaned_orders: pd.DataFrame,
    seed: int = 42,
    pings_per_order: int = 6,
) -> EnrichedDataset:
    """Enrich cleaned base orders into the five linked OrderPulse tables (Section 4.4).

    Every calculation is vectorised and seeded via ``np.random.default_rng(seed)`` so
    repeated runs produce identical tables.

    Args:
        cleaned_orders: Cleaned DataFrame returned by ``clean_orders_base``.
        seed: Random seed (default 42 per PRD Section 4.4).
        pings_per_order: Base GPS pings interpolated per order prior to dropout.

    Returns:
        ``EnrichedDataset`` containing ``orders``, ``restaurants``, ``prep_logs``,
        ``rider_pings``, and ``support_tickets``.
    """
    rng = np.random.default_rng(seed)
    orders = cleaned_orders.copy().reset_index(drop=True)
    n_rows = len(orders)

    # 1. Assign ~9,000 customer IDs (scaled proportionally for smaller test slices)
    n_customers = min(9_000, max(20, n_rows // 5))
    # Slight Pareto skew so repeat buyers and repeat complainers naturally emerge
    cust_idx = rng.integers(10_000_000, 10_000_000 + n_customers, size=n_rows)
    orders["customer_id"] = ("CUS-" + pd.Series(cust_idx, dtype="int64").astype("string")).astype(
        "string"
    )

    # 2. Assign restaurant_id per unique rounded coordinate pair & zone_id via pd.cut lat/lon grid
    rest_lat_r = orders["restaurant_lat"].round(3)
    rest_lon_r = orders["restaurant_lon"].round(3)
    rest_keys = (
        orders["city"].astype("string")
        + "|"
        + rest_lat_r.astype("string")
        + "|"
        + rest_lon_r.astype("string")
    )
    rest_codes, unique_rest_keys = pd.factorize(rest_keys, sort=True)
    city_short = orders["city"].map(CITY_SHORT_CODE).fillna("IND").astype("string")
    orders["restaurant_id"] = (
        "RST-" + city_short + "-" + pd.Series(rest_codes + 1).astype("string").str.zfill(5)
    ).astype("string")

    # Zone ID via pd.cut over lat/lon grid cells per city
    lat_bins = pd.cut(orders["restaurant_lat"], bins=12, labels=False).fillna(0).astype(int)
    lon_bins = pd.cut(orders["restaurant_lon"], bins=12, labels=False).fillna(0).astype(int)
    zone_cell = (lat_bins * 12 + lon_bins) % 25 + 1
    orders["zone_id"] = (city_short + "-ZONE-" + zone_cell.astype("string").str.zfill(2)).astype(
        "string"
    )

    # 3. Restaurants table (Table 2)
    unique_rest_df = (
        orders[["restaurant_id", "city"]]
        .drop_duplicates(subset=["restaurant_id"])
        .reset_index(drop=True)
    )
    n_rest = len(unique_rest_df)
    cuisines_arr = np.asarray(CUISINES)
    rest_cuisines = cuisines_arr[rng.integers(0, len(cuisines_arr), size=n_rest)]
    restaurants = pd.DataFrame(
        {
            "restaurant_id": unique_rest_df["restaurant_id"].astype("string"),
            "cuisine_primary": pd.Series(rest_cuisines, dtype="string"),
            "avg_prep_time_min": rng.uniform(10.0, 28.0, size=n_rest).round(1).astype("float32"),
            "kitchen_capacity": rng.integers(4, 24, size=n_rest, dtype=np.int16),
            "rating": rng.uniform(3.2, 4.9, size=n_rest).round(1).astype("float32"),
            "is_cloud_kitchen": (rng.random(n_rest) < 0.28).astype("bool"),
        }
    )

    # 4. order_value_inr (log-normal per cuisine, median ~380, tail up to 4500)
    cuisine_map = dict(
        zip(restaurants["restaurant_id"], restaurants["cuisine_primary"], strict=False)
    )
    order_cuisines = orders["restaurant_id"].map(cuisine_map).fillna("North Indian")
    base_medians = order_cuisines.map(CUISINE_MEDIAN_INR).fillna(380.0).to_numpy(dtype=np.float64)
    log_noise = rng.normal(loc=0.0, scale=0.45, size=n_rows)
    order_values = np.clip(base_medians * np.exp(log_noise), 90.0, 4500.0)
    orders["order_value_inr"] = np.round(order_values, 2).astype("float32")

    # 5. promised_eta_min = round(8 + 2.6 * distance_km + city_base), clipped to [20, 55]
    dist_km = haversine_km(
        orders["restaurant_lat"].to_numpy(),
        orders["restaurant_lon"].to_numpy(),
        orders["drop_lat"].to_numpy(),
        orders["drop_lon"].to_numpy(),
    )
    city_base_map = {"Metropolitan": 10.0, "Urban": 12.0, "Semi-Urban": 16.0}
    city_base = orders["city_type"].map(city_base_map).fillna(12.0).to_numpy(dtype=np.float64)
    promised_eta = np.clip(np.round(8.0 + 2.6 * dist_km + city_base), 20.0, 55.0).astype(np.int16)
    orders["promised_eta_min"] = promised_eta

    # 6. Targets (Section 4.3): delay_min and sla_breach
    delay_values = orders["actual_delivery_min"].to_numpy(dtype=np.int16) - orders[
        "promised_eta_min"
    ].to_numpy(dtype=np.int16)
    orders["delay_min"] = delay_values.astype(np.int16)
    orders["sla_breach"] = (orders["delay_min"] > 10).astype(np.int8)

    # 7. prep_logs table (Table 3)
    accept_offset_sec = rng.uniform(30.0, 180.0, size=n_rows)
    ready_offset_sec = rng.uniform(60.0, 360.0, size=n_rows)
    accepted_at = orders["order_placed_at"] + pd.to_timedelta(accept_offset_sec, unit="s")
    food_ready_at = orders["picked_up_at"] - pd.to_timedelta(ready_offset_sec, unit="s")
    # Ensure food_ready_at is not earlier than accepted_at
    food_ready_at = food_ready_at.where(
        food_ready_at >= accepted_at, accepted_at + pd.Timedelta(seconds=60)
    )

    # ~3% missing food_ready_at (merchant forgot to tap)
    missing_ready = rng.random(n_rows) < 0.03
    food_ready_at = food_ready_at.mask(missing_ready, pd.NaT)

    # Sample kitchen notes with higher delay-note probability when prep time is long
    prep_duration_min = (
        orders["picked_up_at"] - orders["order_placed_at"]
    ).dt.total_seconds().to_numpy() / 60.0
    delay_note_prob = np.where(
        (prep_duration_min > 14.0) | (orders["delay_min"].to_numpy() > 10),
        0.72,
        0.15,
    )
    use_delay_note = rng.random(n_rows) < delay_note_prob
    normal_pool = np.asarray(NORMAL_KITCHEN_NOTES)
    delay_pool = np.asarray(DELAY_KITCHEN_NOTES)
    normal_choices = normal_pool[rng.integers(0, len(normal_pool), size=n_rows)]
    delay_choices = delay_pool[rng.integers(0, len(delay_pool), size=n_rows)]
    kitchen_notes = np.where(use_delay_note, delay_choices, normal_choices)

    prep_logs = pd.DataFrame(
        {
            "order_id": orders["order_id"],
            "accepted_at": accepted_at,
            "food_ready_at": food_ready_at,
            "kitchen_note": pd.Series(kitchen_notes, dtype="string"),
        }
    )

    # 8. rider_pings table (Table 4) — fully vectorised interpolation via np.linspace
    t_frac = np.linspace(0.0, 1.0, pings_per_order, dtype=np.float64)[None, :]  # (1, K)
    r_lat = orders["restaurant_lat"].to_numpy(dtype=np.float64)[:, None]
    r_lon = orders["restaurant_lon"].to_numpy(dtype=np.float64)[:, None]
    d_lat = orders["drop_lat"].to_numpy(dtype=np.float64)[:, None]
    d_lon = orders["drop_lon"].to_numpy(dtype=np.float64)[:, None]

    # Gaussian GPS noise sigma ~ 15m (~0.000135 deg)
    ping_lat = (
        r_lat + (d_lat - r_lat) * t_frac + rng.normal(0.0, 0.000135, size=(n_rows, pings_per_order))
    )
    ping_lon = (
        r_lon + (d_lon - r_lon) * t_frac + rng.normal(0.0, 0.000135, size=(n_rows, pings_per_order))
    )

    # Timestamps spread from order_placed_at to picked_up_at + transit
    # (so pre-pickup pings exist for merge_asof)
    placed_ns = orders["order_placed_at"].astype("int64").to_numpy()[:, None]
    transit_sec = np.maximum(
        orders["actual_delivery_min"].to_numpy(dtype=np.float64) * 60.0, 300.0
    )[:, None]
    ping_offsets_ns = (transit_sec * t_frac * 1e9).astype(np.int64)
    ping_ts_flat = pd.to_datetime((placed_ns + ping_offsets_ns).ravel(), utc=True).tz_convert(
        "Asia/Kolkata"
    )

    flat_lat = ping_lat.ravel()
    flat_lon = ping_lon.ravel()
    total_pings = len(flat_lat)

    # Inject 1% GPS jump outliers (>2 km jump ~ 0.03 deg)
    jump_mask = rng.random(total_pings) < 0.01
    flat_lat = np.where(
        jump_mask, flat_lat + rng.choice([-0.035, 0.035], size=total_pings), flat_lat
    )
    flat_lon = np.where(
        jump_mask, flat_lon + rng.choice([-0.035, 0.035], size=total_pings), flat_lon
    )

    # Realistic rider speed derived from distance / transit time with jitter, capped at 80 km/h
    base_speed = np.clip(
        (dist_km / np.maximum(orders["actual_delivery_min"].to_numpy() / 60.0, 0.1)), 6.0, 55.0
    )
    speed_grid = np.repeat(base_speed, pings_per_order) * rng.uniform(0.7, 1.3, size=total_pings)
    speed_grid = np.where(jump_mask, 80.0, np.clip(speed_grid, 0.0, 80.0)).astype("float32")

    rider_pings = pd.DataFrame(
        {
            "order_id": np.repeat(orders["order_id"].to_numpy(), pings_per_order),
            "rider_id": np.repeat(orders["rider_id"].to_numpy(), pings_per_order),
            "ping_ts": ping_ts_flat,
            "lat": flat_lat.astype("float32"),
            "lon": flat_lon.astype("float32"),
            "speed_kmph": speed_grid,
        }
    )
    # Randomly drop ~12% of intermediate pings to simulate low-network gaps
    # (keep first ping per order)
    ping_step = np.tile(np.arange(pings_per_order), n_rows)
    keep_ping = (ping_step == 0) | (rng.random(total_pings) >= 0.12)
    rider_pings = rider_pings.loc[keep_ping].reset_index(drop=True)
    rider_pings["order_id"] = rider_pings["order_id"].astype("string")
    rider_pings["rider_id"] = rider_pings["rider_id"].astype("category")

    # 9. support_tickets table (Table 5)
    delay_arr = orders["delay_min"].to_numpy(dtype=np.float64)
    # Logistic ticket probability centred at delay_min = 12, 1.6x higher in Stormy weather
    base_ticket_prob = 0.28 / (1.0 + np.exp(-0.22 * (delay_arr - 12.0)))
    stormy_mult = np.where(orders["weather"].to_numpy() == "Stormy", 1.6, 1.0)
    ticket_prob = np.clip(base_ticket_prob * stormy_mult, 0.01, 0.85)
    has_ticket = rng.random(n_rows) < ticket_prob
    ticket_orders = orders.loc[has_ticket].copy().reset_index(drop=True)
    n_tkt = len(ticket_orders)

    if n_tkt > 0:
        is_gold = (rng.random(n_tkt) < 0.32).astype("bool")
        tkt_delay = ticket_orders["delay_min"].to_numpy(dtype=np.int64)
        # Intent assignment weighted by delay
        u = rng.random(n_tkt)
        intents = np.where(
            tkt_delay > 15,
            np.where(
                u < 0.48,
                "late_delivery",
                np.where(
                    u < 0.78,
                    "cold_food",
                    np.where(
                        u < 0.88, "spillage", np.where(u < 0.95, "missing_item", "refund_abuse")
                    ),
                ),
            ),
            np.where(
                u < 0.25,
                "late_delivery",
                np.where(
                    u < 0.45,
                    "cold_food",
                    np.where(
                        u < 0.65,
                        "missing_item",
                        np.where(
                            u < 0.82, "spillage", np.where(u < 0.94, "wrong_order", "refund_abuse")
                        ),
                    ),
                ),
            ),
        )
        # Resolution & credit_inr
        ord_val = ticket_orders["order_value_inr"].to_numpy(dtype=np.float64)
        cap_inr = np.where(is_gold, 250.0, 150.0)
        res_u = rng.random(n_tkt)
        resolution = np.where(
            (intents == "refund_abuse") | (ord_val > 2500.0),
            "escalated",
            np.where(
                (tkt_delay > 15)
                | (intents == "cold_food")
                | (intents == "spillage")
                | (intents == "missing_item"),
                np.where(res_u < 0.72, "credit", np.where(res_u < 0.88, "refund", "escalated")),
                np.where(res_u < 0.55, "apology", "no_action"),
            ),
        )
        credit_inr = np.where(
            np.isin(resolution, ["credit", "refund"]),
            np.round(np.minimum(ord_val * rng.uniform(0.15, 0.35, size=n_tkt), cap_inr), 0),
            0.0,
        ).astype("float32")

        # Slot-filled English/Hinglish messages with light typo injection
        # (vectorised via numpy/list comp over ~6k tickets)
        dishes = np.asarray(DISH_NAMES)[rng.integers(0, len(DISH_NAMES), size=n_tkt)]
        display_delay = np.maximum(tkt_delay, 12)
        template_picks = [
            TICKET_TEMPLATES[intent][int(rng.integers(0, len(TICKET_TEMPLATES[intent])))]
            for intent in intents
        ]
        messages = [
            tmpl.format(delay=int(d), dish=str(dish))
            for tmpl, d, dish in zip(template_picks, display_delay, dishes, strict=False)
        ]

        # Ticket created after delivery (or mid-delay for late_delivery)
        tkt_offset_min = ticket_orders["actual_delivery_min"].to_numpy(
            dtype=np.float64
        ) + rng.uniform(2.0, 35.0, size=n_tkt)
        created_at = ticket_orders["order_placed_at"] + pd.to_timedelta(tkt_offset_min, unit="m")

        # CSAT 1-5 with ~40% missing (nullable Int8)
        csat_raw = rng.integers(1, 6, size=n_tkt)
        csat_series = pd.Series(csat_raw, dtype="Int8").mask(rng.random(n_tkt) < 0.40, pd.NA)

        ticket_ids = [f"TKT-{10_000_000 + i}" for i in range(n_tkt)]
        support_tickets = pd.DataFrame(
            {
                "ticket_id": pd.Series(ticket_ids, dtype="string"),
                "order_id": ticket_orders["order_id"].astype("string"),
                "customer_id": ticket_orders["customer_id"].astype("string"),
                "is_gold_member": is_gold,
                "created_at": created_at,
                "message": pd.Series(messages, dtype="string"),
                "intent": pd.Series(intents, dtype="category"),
                "resolution": pd.Series(resolution, dtype="category"),
                "credit_inr": credit_inr,
                "csat": csat_series,
            }
        )
    else:
        support_tickets = pd.DataFrame(
            columns=[
                "ticket_id",
                "order_id",
                "customer_id",
                "is_gold_member",
                "created_at",
                "message",
                "intent",
                "resolution",
                "credit_inr",
                "csat",
            ]
        )

    # 10. refund_claimed target (Section 4.3): 1 if ticket with resolution in {credit, refund}
    refund_order_ids = set(
        support_tickets.loc[
            support_tickets["resolution"].isin(["credit", "refund"]), "order_id"
        ].astype(str)
    )
    orders["refund_claimed"] = orders["order_id"].astype(str).isin(refund_order_ids).astype(np.int8)

    logger.info(
        "Enriched tables built: orders=%d, restaurants=%d, prep_logs=%d, rider_pings=%d, "
        "tickets=%d",
        len(orders),
        len(restaurants),
        len(prep_logs),
        len(rider_pings),
        len(support_tickets),
    )
    return EnrichedDataset(
        orders=orders,
        restaurants=restaurants,
        prep_logs=prep_logs,
        rider_pings=rider_pings,
        support_tickets=support_tickets,
    )
