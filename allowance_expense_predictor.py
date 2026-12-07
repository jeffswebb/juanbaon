import csv
import json
import os
import random
from nicegui import ui
from db_history import get_history, save_prediction, update_actual_spent

try:
    from db_history import delete_prediction as _db_delete_prediction
except ImportError:
    _db_delete_prediction = None

try:
    from db_history import clear_all_predictions as _db_clear_all_predictions
except ImportError:
    _db_clear_all_predictions = None


def delete_prediction(record_id: int):
    if callable(_db_delete_prediction):
        _db_delete_prediction(int(record_id))
        return
    raise RuntimeError("delete_prediction is not available in db_history.py")


def clear_all_predictions():
    if callable(_db_clear_all_predictions):
        _db_clear_all_predictions()
        return
    rows = get_history(limit=500)
    for row in rows:
        rec_id = row.get("id") if isinstance(row, dict) else None
        if rec_id is not None:
            delete_prediction(int(rec_id))


def _map_student_spending_row(row):
    m = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k}
    if "total_budget" in m and "actual_spent" in m:
        try:
            return {
                "total_budget": float(m["total_budget"]),
                "days": int(float(m.get("days", 5))),
                "fare": float(m["fare"]),
                "school_load": float(m["school_load"]),
                "actual_spent": float(m["actual_spent"]),
            }
        except (ValueError, TypeError):
            return None

    def num(key):
        try:
            val = m.get(key, "0").replace(",", "").replace("$", "").replace("₱", "").replace("?", "").strip()
            return float(val) if val else 0.0
        except Exception:
            return 0.0

    inc = num("monthly_income")
    transpo = num("transportation")
    food = num("food")
    books = num("books_supplies")
    tech = num("technology")
    misc = (
        num("entertainment")
        + num("personal_care")
        + num("health_wellness")
        + num("miscellaneous")
    )
    days = 5
    fare = round(max(10.0, transpo / 20.0), 2)
    school_load = round(max(0.0, (books + tech) / 20.0), 2)
    actual_spent = round(max(15.0, (transpo + food + books + tech + misc) / 20.0), 2)
    weekly_budget = round(
        max((inc / 4.0) if inc > 0 else actual_spent * days * 1.15, actual_spent * days * 1.05, 100.0),
        2,
    )
    return {
        "total_budget": weekly_budget,
        "days": days,
        "fare": fare,
        "school_load": school_load,
        "actual_spent": actual_spent,
    }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "student_spending (1).csv")
WEIGHTS_CACHE_PATH = os.path.join(BASE_DIR, "model_weights_nosavings.json")


def custom_rule_prediction(
    total_budget: float,
    days: int,
    fare: float,
    school_load: float,
) -> dict:
    days_safe = max(1, int(days))
    fare_safe = max(0.0, float(fare))
    load_safe = max(0.0, float(school_load))
    daily_load_safe = load_safe / max(1.0, float(days_safe))
    fixed_daily = fare_safe + daily_load_safe
    daily_budget = max(0.0, float(total_budget)) / days_safe
    discretionary = max(0.0, daily_budget - fixed_daily)
    pred = fixed_daily + (0.90 * discretionary)
    return {
        "daily_budget": daily_budget,
        "fare": fare_safe,
        "school_load": load_safe,
        "custom_pred": round(max(0.0, pred), 2),
    }


def generate_or_load_dataset(path: str, n_rows: int = 4000) -> list[dict]:
    if os.path.exists(path):
        rows = []
        with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                mapped = _map_student_spending_row(r)
                if mapped is not None:
                    rows.append(mapped)
        if rows:
            return rows

    rng = random.Random(42)
    rows = []
    for _ in range(n_rows):
        total_budget = round(rng.uniform(400.0, 2500.0), 2)
        days = rng.randint(2, 7)
        fare = round(rng.uniform(10.0, 120.0), 2)
        school_load = round(rng.uniform(0.0, 80.0), 2)

        rule_info = custom_rule_prediction(total_budget, days, fare, school_load)
        noise = rng.gauss(0.0, 8.0)
        actual_spent = round(max(15.0, rule_info["custom_pred"] * 0.96 + noise), 2)

        rows.append({
            "total_budget": total_budget,
            "days": days,
            "fare": fare,
            "school_load": school_load,
            "actual_spent": actual_spent,
        })

    fieldnames = ["total_budget", "days", "fare", "school_load", "actual_spent"]
    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


DATASET = generate_or_load_dataset(DATASET_PATH, 4000)
SPLIT_IDX = int(len(DATASET) * 0.8) if len(DATASET) > 1 else len(DATASET)
TRAIN_DATA = DATASET[:SPLIT_IDX]
TEST_DATA = DATASET[SPLIT_IDX:]
TRAIN_ROWS = TRAIN_DATA


def extract_features(row: dict) -> list[float]:
    days_safe = max(1.0, float(row["days"]))
    daily_budget = float(row["total_budget"]) / days_safe
    return [
        1.0,
        daily_budget / 100.0,
        float(row["fare"]) / 50.0,
        float(row["school_load"]) / 50.0,
    ]


def train_gradient_descent(train_rows: list[dict], lr: float = 0.015, epochs: int = 250) -> list[float]:
    if not train_rows:
        return [10.0, 85.0, 15.0, 12.0]
    w = [0.0] * len(extract_features(train_rows[0]))
    n = float(len(train_rows))
    for _ in range(epochs):
        grad = [0.0] * len(w)
        for r in train_rows:
            x = extract_features(r)
            pred = sum(wj * xj for wj, xj in zip(w, x))
            err = pred - float(r["actual_spent"])
            for j in range(len(w)):
                grad[j] += (2.0 / n) * err * x[j]
        for j in range(len(w)):
            w[j] -= lr * grad[j]
    return w


def save_weights_to_cache(weights: list[float], path: str = WEIGHTS_CACHE_PATH):
    try:
        with open(path, mode="w", encoding="utf-8") as f:
            json.dump({"weights": weights, "train_rows": len(TRAIN_DATA)}, f)
    except OSError:
        pass


def load_or_train_weights(force_retrain: bool = False) -> list[float]:
    if not force_retrain and os.path.exists(WEIGHTS_CACHE_PATH):
        try:
            with open(WEIGHTS_CACHE_PATH, mode="r", encoding="utf-8") as f:
                payload = json.load(f)
            cached = payload.get("weights")
            if isinstance(cached, list) and len(cached) == 4 and all(isinstance(v, (int, float)) for v in cached):
                return [float(v) for v in cached]
        except (OSError, ValueError, TypeError):
            pass
    weights = train_gradient_descent(TRAIN_DATA)
    save_weights_to_cache(weights)
    return weights


ML_WEIGHTS = load_or_train_weights(force_retrain=False)


def ml_predict_row(row: dict, weights: list[float]) -> float:
    x = extract_features(row)
    val = sum(wj * xj for wj, xj in zip(weights, x))
    return max(0.0, val)


def compute_single_prediction(
    total_budget: float,
    days: int,
    fare: float,
    school_load: float,
) -> dict:
    days_safe = max(1, int(days))
    fare_safe = max(0.0, float(fare))
    load_safe = max(0.0, float(school_load))

    sample = {
        "total_budget": float(total_budget),
        "days": days_safe,
        "fare": fare_safe,
        "school_load": load_safe,
    }
    base = custom_rule_prediction(
        sample["total_budget"],
        sample["days"],
        sample["fare"],
        sample["school_load"],
    )
    ml_val = round(ml_predict_row(sample, ML_WEIGHTS), 2)
    hybrid_val = round(0.45 * base["custom_pred"] + 0.55 * ml_val, 2)

    daily_load_safe = round(load_safe / max(1.0, float(days_safe)), 2)
    fixed_daily = round(fare_safe + daily_load_safe, 2)
    est_food = round(max(0.0, hybrid_val - fixed_daily), 2)
    daily_budget = round(base["daily_budget"], 2)
    remaining_vs_budget = round(daily_budget - hybrid_val, 2)
    projected_period_spend = round(hybrid_val * days_safe, 2)
    estimated_week_leftover = round(max(0.0, float(total_budget) - projected_period_spend), 2)

    if fixed_daily > daily_budget:
        alert_level = "high_fixed"
    elif remaining_vs_budget < 0:
        alert_level = "over"
    elif est_food < 55.0 or remaining_vs_budget < max(12.0, daily_budget * 0.12):
        alert_level = "tight"
    else:
        alert_level = "safe"

    return {
        "days": days_safe,
        "daily_budget": daily_budget,
        "fare": fare_safe,
        "school_load": load_safe,
        "fixed_daily": fixed_daily,
        "est_food": est_food,
        "remaining_vs_budget": remaining_vs_budget,
        "projected_period_spend": projected_period_spend,
        "estimated_week_leftover": estimated_week_leftover,
        "alert_level": alert_level,
        "custom_pred": base["custom_pred"],
        "ml_pred": ml_val,
        "hybrid_pred": hybrid_val,
    }


def build_tipid_advice(r: dict, lang: str) -> list[str]:
    tips = []
    if lang == "tl":
        if r["alert_level"] == "high_fixed":
            shortfall = r["fixed_daily"] - r["daily_budget"]
            tips.append(f"• Kulang ng ₱{shortfall:.2f}/araw ang daily budget para sa pamasahe at load pa lang—mag-weekly load promo o bawasan ang hindi kailangang biyahe.")
        elif r["alert_level"] == "over":
            excess = abs(r["remaining_vs_budget"])
            tips.append(f"• Bawasan ng ₱{excess:.2f}/araw ang gastos sa pagkain at snacks para magkasya ang baon hanggang {r['days']} araw ng pasok.")
        elif r["alert_level"] == "tight":
            tips.append(f"• ₱{r['est_food']:.2f}/araw lang ang natitira para sa pagkain—magbaon ng sariling tubig at lutong ulam/kanin mula sa bahay para makatipid.")
        else:
            tips.append(f"• Maganda ang hati ng baon mo para sa {r['days']} araw: kung susundin ang ₱{r['hybrid_pred']:.2f}/araw limit, may matitirang ₱{r['estimated_week_leftover']:.2f} sa dulo ng linggo.")

        if r["school_load"] >= 20.0:
            tips.append(f"• Tip sa Load (₱{r['school_load']:.2f}/araw): Mas mura ang weekly data/student promo kaysa araw-araw na pagpapaload.")
        if r["fare"] >= 40.0:
            tips.append(f"• Tip sa Pamasahe (₱{r['fare']:.2f}/araw): Laging ipakita ang Student ID para sa student discount at maglakad na lang sa malalapit na lakad.")
        if r["est_food"] > 0:
            snack_cap = round(r["est_food"] * 0.25, 2)
            meal_cap = round(r["est_food"] - snack_cap, 2)
            tips.append(f"• Hati ng Pagkain (₱{r['est_food']:.2f}): Ilaan ang ₱{meal_cap:.2f} sa pangunahing pagkain at ₱{snack_cap:.2f} lang sa meryenda o school printing.")
    else:
        if r["alert_level"] == "high_fixed":
            shortfall = r["fixed_daily"] - r["daily_budget"]
            tips.append(f"• Daily budget is short by ₱{shortfall:.2f}/day for fare and load alone—switch to a weekly load promo or cut extra trips.")
        elif r["alert_level"] == "over":
            excess = abs(r["remaining_vs_budget"])
            tips.append(f"• Trim ₱{excess:.2f}/day from food and snacks so your allowance lasts across all {r['days']} school days.")
        elif r["alert_level"] == "tight":
            tips.append(f"• Only ₱{r['est_food']:.2f}/day is left for meals—bring refillable water and packed food from home to stay within budget.")
        else:
            tips.append(f"• Healthy plan for {r['days']} school days: keeping daily spend near ₱{r['hybrid_pred']:.2f}/day can leave around ₱{r['estimated_week_leftover']:.2f} unspent.")

        if r["school_load"] >= 20.0:
            tips.append(f"• Data Load Tip (₱{r['school_load']:.2f}/day): Weekly student/data promos usually cost less than daily load top-ups.")
        if r["fare"] >= 40.0:
            tips.append(f"• Fare Tip (₱{r['fare']:.2f}/day): Present your Student ID for student fare discounts and walk short distances.")
        if r["est_food"] > 0:
            snack_cap = round(r["est_food"] * 0.25, 2)
            meal_cap = round(r["est_food"] - snack_cap, 2)
            tips.append(f"• Meal Split (₱{r['est_food']:.2f}): Allocate ₱{meal_cap:.2f} for main meals and cap snacks/printing at ₱{snack_cap:.2f}.")
    return tips


STATE = {
    "lang": "tl",
    "dark": True,
    "tab": "predictor",
    "nav_expanded": False,
    "acc_allocation_open": True,
    "acc_tips_open": True,
    "acc_limits_open": True,
    "session_computed_count": 0,
}
PRED_HOLDER = {"data": compute_single_prediction(1000.0, 5, 40.0, 20.0)}

I18N = {
    "tl": {
        "brand": "JuanBaon",
        "brand_sign": "JB",
        "collapse_btn": "«",
        "expand_btn": "»",
        "hero_l1": "Smart Weekly Baon",
        "hero_l2": "Budget & Tipid Planner",
        "hero_sub": "Tinutulungan ang estudyante na pagkasyahin ang baon sa mga araw ng pasok sa isang linggo at nagbibigay ng tip kung paano makakatipid.",
        "how_btn": "? Paano Gamitin",
        "how_title": "Paano Gumagana ang JuanBaon",
        "how_s1_t": "1. Ilagay ang Weekly Baon at Araw ng Pasok",
        "how_s1_d": "Hinahati ang kabuuang baon sa mga araw ng pasok at inuuna ang pamasahe at school/data load.",
        "how_s2_t": "2. Kuwentahin ang Safe Daily Spend Limit",
        "how_s2_d": "Pinagsasama ang Budget Rule Engine at ML Model upang malaman ang ligtas na gastos kada araw nang hindi kinakapos bago matapos ang linggo.",
        "how_s3_t": "3. Sundin ang Smart Tipid Tips",
        "how_s3_d": "Nagbibigay ang system ng konkretong payo sa pagkain at load base sa eksaktong budget mo.",
        "how_close": "Isara",
        "lang_btn": "⇄ English",
        "lang_sign": "⇄ EN",
        "mode_light_sign": "☀",
        "mode_dark_sign": "☾",
        "tab_pred": "① Budget & Tips",
        "tab_hist": "② History",
        "tab_pred_mini": "① Budget",
        "tab_hist_mini": "② History",
        "sec1_title": "Weekly Baon & School Days Planner",
        "sec1_step": "Ilagay ang iyong baon sa isang linggo at araw ng pasok, tapos i-click ang 'Compute Budget & Tips'.",
        "total": "Kabuuang Baon sa Isang Linggo (₱)",
        "days": "Ilang Araw ang Pasok",
        "fare": "Pamasahe Balikan / Araw (₱)",
        "load": "Weekly School / Data Load (₱)",
        "ph_total": "Hal. 1000",
        "ph_days": "Hal. 5",
        "ph_fare": "Hal. 40",
        "ph_load": "Hal. 100 / linggo",
        "cb_no_fare": "Naka-BH / Hindi namamasahe (?0)",
        "cb_no_load": "May WiFi / Hindi nagloload (?0)",
        "predict_btn": "▶ Compute Budget & Tips",
        "retrain_btn": "⚡ Retrain Model",
        "guide": lambda r: f"Daily Budget: ₱{r['daily_budget']:.2f}   •   Fixed (Pamasahe+Load): ₱{r['fixed_daily']:.2f}",
        "status_ready": "Handa na para planuhin ang iyong weekly baon at makatipid.",
        "status_done": "Na-compute na ang daily budget plan, tipid tips, at na-save sa history.",
        "status_retrained": "Na-retrain ang ML model at na-update ang current compute view.",
        "status_err": "Pakilagay ay valid numbers sa lahat ng fields.",
        "alert_safe": lambda r: f"PASOK SA WEEKLY BAON: May ₱{r['remaining_vs_budget']:.2f}/araw buffer ka pa at tinatayang ₱{r['estimated_week_leftover']:.2f} ang matitipid sa {r['days']} araw.",
        "alert_tight": lambda r: f"SAKTO LANG ANG BAON: ₱{r['est_food']:.2f}/araw lang ang natitira sa pagkain—sundin ang tipid tips sa ibaba para umabot sa huling araw ng pasok.",
        "alert_over": lambda r: f"BABALA SA BUDGET: Lagpas ng ₱{abs(r['remaining_vs_budget']):.2f}/araw ang tinatayang gastos—bawasan ang meryenda o dagdag gastos.",
        "alert_high_fixed": lambda r: f"KULANG SA FIXED COST: Mas malaki ang pamasahe + load (₱{r['fixed_daily']:.2f}) kaysa daily budget (₱{r['daily_budget']:.2f})—mag-weekly load promo o tipirin ang biyahe.",
        "bd_title": "Hati ng Pang-araw-araw na Baon",
        "bd_fare": lambda r: f"Pamasahe: ₱{r['fare']:.2f}",
        "bd_load": lambda r: f"Load: ₱{r['school_load']:.2f}",
        "bd_food": lambda r: f"Safe Food / Needs: ₱{r['est_food']:.2f}",
        "bd_proj": lambda r: f"Est. {r['days']}d Spend: ₱{r['projected_period_spend']:.2f}",
        "tips_title": "Smart Tipid Tips",
        "limits_acc_title": "Daily Spending Limits",
        "c1_badge": "◆ BUDGET RULE",
        "c1_title": "Rule-Based Limit",
        "c1_sub": "Safe daily cap sa mga araw ng pasok",
        "c2_badge": "▲ ML ESTIMATE",
        "c2_title": "ML Spend Guide",
        "c2_sub": f"Student Spending dataset ({len(TRAIN_ROWS):,} train)",
        "c3_badge": "★ RECOMMENDED LIMIT",
        "c3_title": "Recommended Daily Spend",
        "c3_sub": "Pinakamainam na limit kada araw",
        "sec4_title": "Saved Budget Plans & Actual Spent Tracker",
        "sec4_note": "Mga na-compute na budget plans lang ang nakalagay dito. I-log ang Actual Spent pagkatapos ng klase upang makita kung nasunod ang plan.",
        "refresh_hist_btn": "↻ Refresh History",
        "delete_all_btn": "🗑 Delete All",
        "mae_empty": "MAE (Mean Abs. Error): Wala pang na-log na Actual Spent.",
        "mae_val": lambda mae, cnt: f"MAE (Mean Abs. Error): ₱{mae:.2f}  ({cnt} logged record/s)",
        "actual_modal_title": "I-log ang Actual Spent",
        "actual_modal_label": "Totoong Nagastos sa Araw na Ito (₱)",
        "actual_save_btn": "I-save Actual Spent",
        "actual_cancel_btn": "Kanselahin",
    },
    "en": {
        "brand": "JuanBaon",
        "brand_sign": "JB",
        "collapse_btn": "«",
        "expand_btn": "»",
        "hero_l1": "Smart Weekly Baon",
        "hero_l2": "Budget & Saving Planner",
        "hero_sub": "Helps students stretch their weekly allowance across school days with practical money-saving tips.",
        "how_btn": "? How It Works",
        "how_title": "How JuanBaon Works",
        "how_s1_t": "1. Enter Weekly Allowance & School Days",
        "how_s1_d": "Divides your weekly allowance across school days and prioritizes daily fare and school/data load.",
        "how_s2_t": "2. Computes Safe Daily Spend Limit",
        "how_s2_d": "Blends the Budget Rule Engine and ML Model to recommend a safe daily spend cap so you never run short before Friday.",
        "how_s3_t": "3. Follow Smart Money-Saving Tips",
        "how_s3_d": "Gives tailored tips on meals and load based on your exact numbers.",
        "how_close": "Close",
        "lang_btn": "⇄ Tagalog",
        "lang_sign": "⇄ TL",
        "mode_light_sign": "☀",
        "mode_dark_sign": "☾",
        "tab_pred": "① Budget & Tips",
        "tab_hist": "② History",
        "tab_pred_mini": "① Budget",
        "tab_hist_mini": "② History",
        "sec1_title": "Weekly Baon & School Days Planner",
        "sec1_step": "Enter your weekly allowance and school days, then click 'Compute Budget & Tips'.",
        "total": "Total Weekly Allowance (₱)",
        "days": "Number of School Days",
        "fare": "Round-Trip Fare / Day (₱)",
        "load": "Weekly School / Data Load (₱)",
        "ph_total": "e.g. 1000",
        "ph_days": "e.g. 5",
        "ph_fare": "e.g. 40",
        "ph_load": "e.g. 100 / week",
        "cb_no_fare": "Boarding House / No Fare (?0)",
        "cb_no_load": "Has WiFi / No Data Load (?0)",
        "predict_btn": "▶ Compute Budget & Tips",
        "retrain_btn": "⚡ Retrain Model",
        "guide": lambda r: f"Daily Budget: ₱{r['daily_budget']:.2f}   •   Fixed (Fare+Load): ₱{r['fixed_daily']:.2f}",
        "status_ready": "Ready to plan your weekly allowance and saving tips.",
        "status_done": "Daily budget plan and saving tips updated and saved to history.",
        "status_retrained": "ML model retrained and current compute view updated.",
        "status_err": "Please enter valid numbers in all fields.",
        "alert_safe": lambda r: f"ON TRACK: You have ₱{r['remaining_vs_budget']:.2f}/day buffer and an estimated ₱{r['estimated_week_leftover']:.2f} unspent over {r['days']} school days.",
        "alert_tight": lambda r: f"TIGHT ALLOWANCE: Only ₱{r['est_food']:.2f}/day left for meals—follow the saving tips below to last all week.",
        "alert_over": lambda r: f"BUDGET WARNING: Forecast exceeds daily budget by ₱{abs(r['remaining_vs_budget']):.2f}/day—trim snacks or extra spend.",
        "alert_high_fixed": lambda r: f"FIXED COST SHORTFALL: Fare + load (₱{r['fixed_daily']:.2f}) exceeds daily budget (₱{r['daily_budget']:.2f})—use weekly load promos or cut extra trips.",
        "bd_title": "Daily Allowance Allocation",
        "bd_fare": lambda r: f"Fare: ₱{r['fare']:.2f}",
        "bd_load": lambda r: f"Load: ₱{r['school_load']:.2f}",
        "bd_food": lambda r: f"Safe Food / Needs: ₱{r['est_food']:.2f}",
        "bd_proj": lambda r: f"Est. {r['days']}d Spend: ₱{r['projected_period_spend']:.2f}",
        "tips_title": "Smart Money-Saving Tips",
        "limits_acc_title": "Daily Spending Limits",
        "c1_badge": "◆ BUDGET RULE",
        "c1_title": "Rule-Based Limit",
        "c1_sub": "Safe daily cap across school days",
        "c2_badge": "▲ ML ESTIMATE",
        "c2_title": "ML Spend Guide",
        "c2_sub": f"Student Spending dataset ({len(TRAIN_ROWS):,} train)",
        "c3_badge": "★ RECOMMENDED LIMIT",
        "c3_title": "Recommended Daily Spend",
        "c3_sub": "Optimal daily spending cap",
        "sec4_title": "Saved Budget Plans & Actual Spent Tracker",
        "sec4_note": "Only computed budget plans appear here. Log your Actual Spent after class to track how closely you followed your plan.",
        "refresh_hist_btn": "↻ Refresh History",
        "delete_all_btn": "🗑 Delete All",
        "mae_empty": "MAE (Mean Abs. Error): No Actual Spent logged yet.",
        "mae_val": lambda mae, cnt: f"MAE (Mean Abs. Error): ₱{mae:.2f}  ({cnt} logged record/s)",
        "actual_modal_title": "Log Actual Spent",
        "actual_modal_label": "Actual Spent Today (₱)",
        "actual_save_btn": "Save Actual Spent",
        "actual_cancel_btn": "Cancel",
    },
}


def _get_palette():
    if STATE["dark"]:
        return {
            "page_bg": "#120B2E", "hero_bg": "#1B1147", "hero_border": "#7C3AED",
            "card_bg": "#170F3B", "card_border": "#5B21B6", "strip_bg": "#120B2E",
            "sub_bg": "#1E144D", "sub_border": "#6D28D9", "hyb_bg": "#24175E",
            "hyb_border": "#22D3EE", "badge_bg": "#2E1C75", "nav_bg": "#26185C",
            "active_bg": "#7C3AED", "cta_bg": "#F59E0B", "cta_fg": "#0F172A",
            "text_main": "#F8FAFC", "text_sub": "#C4B5FD", "accent": "#22D3EE", "gold": "#FBBF24",
            "ok_bg": "#064E3B", "ok_fg": "#6EE7B7", "warn_bg": "#78350F", "warn_fg": "#FDE68A",
            "bad_bg": "#7F1D1D", "bad_fg": "#FCA5A5",
        }
    return {
        "page_bg": "#F3E8FF", "hero_bg": "#E9D5FF", "hero_border": "#7C3AED",
        "card_bg": "#FAF5FF", "card_border": "#C084FC", "strip_bg": "#F3E8FF",
        "sub_bg": "#FFFFFF", "sub_border": "#A855F7", "hyb_bg": "#EDE9FE",
        "hyb_border": "#0891B2", "badge_bg": "#E9D5FF", "nav_bg": "#DDD6FE",
        "active_bg": "#6D28D9", "cta_bg": "#D97706", "cta_fg": "#FFFFFF",
        "text_main": "#1E1B4B", "text_sub": "#4C1D95", "accent": "#0E7490", "gold": "#B45309",
        "ok_bg": "#D1FAE5", "ok_fg": "#065F46", "warn_bg": "#FEF3C7", "warn_fg": "#92400E",
        "bad_bg": "#FEE2E2", "bad_fg": "#991B1B",
    }


@ui.page("/", title="JuanBaon")
def index_page():
        STATE["session_computed_count"] = 0
        try:
            clear_all_predictions()
        except Exception:
            pass

        ui.add_head_html("""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Playfair+Display:ital,wght@0,700;1,600;1,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
        <style>
        *, *::before, *::after {
        box-sizing: border-box;
    }
    html, body {
        overflow-x: hidden;
        max-width: 100vw;
    }
    body, .q-field, .q-table {
            margin: 0;
            font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif !important;
            transition: background-color 0.25s ease, color 0.25s ease;
        }
        .font-head {
            font-family: "Space Grotesk", "Trebuchet MS", sans-serif !important;
            letter-spacing: -0.02em;
        }
        .font-serif-note {
            font-family: "Playfair Display", Georgia, serif !important;
            font-style: italic;
        }
        .font-mono-num, .font-mono-num input {
            font-family: "JetBrains Mono", Consolas, monospace !important;
            font-variant-numeric: tabular-nums;
        }
        .ui-btn {
            border-radius: 12px !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease, background-color 0.2s ease !important;
        }
        .ui-btn:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 20px rgba(34, 211, 238, 0.25) !important;
            filter: brightness(1.08);
        }
        .circle-mode-btn {
            border-radius: 9999px !important;
            width: 36px !important;
            height: 36px !important;
            min-width: 36px !important;
            min-height: 36px !important;
            padding: 0 !important;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, background-color 0.2s ease !important;
        }
        .circle-mode-btn:hover {
            transform: scale(1.08) rotate(12deg) !important;
            box-shadow: 0 6px 18px rgba(34, 211, 238, 0.3) !important;
        }
        .acc-header-btn {
            border-radius: 12px !important;
            transition: transform 0.15s ease, background-color 0.2s ease !important;
        }
        .acc-header-btn:hover {
            transform: translateY(-1px) !important;
        }
        .acc-chevron {
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .acc-chevron-collapsed {
            transform: rotate(-90deg);
        }
        .tab-rail {
            position: sticky;
            top: 16px;
            align-self: flex-start;
            flex: 0 0 68px;
            width: 68px;
            min-width: 68px;
            z-index: 20;
            transition: flex-basis 0.24s cubic-bezier(0.22, 1, 0.36, 1), width 0.24s cubic-bezier(0.22, 1, 0.36, 1), min-width 0.24s cubic-bezier(0.22, 1, 0.36, 1), padding 0.24s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            overflow: hidden;
        }
        .tab-rail-expanded {
            flex: 0 0 210px;
            width: 210px;
            min-width: 210px;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45) !important;
        }
        @media (min-width: 640px) {
            .tab-rail-expanded {
                flex: 0 0 232px;
                width: 232px;
                min-width: 232px;
            }
        }
        .tab-panel {
            animation: tabGlideIn 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
            will-change: transform, opacity;
        }
        @keyframes tabGlideIn {
            0% {
                opacity: 0;
                transform: translateX(18px) translateY(6px) scale(0.99);
            }
            65% {
                opacity: 1;
            }
            100% {
                opacity: 1;
                transform: translateX(0) translateY(0) scale(1);
            }
        }
        .showcase-card {
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease;
        }
        .showcase-card:hover {
            transform: translateY(-3px);
        }
        </style>
        """)

        dark_view = ui.dark_mode(STATE["dark"])
        actual_target = {"id": None}

        def tr():
            return I18N[STATE["lang"]]

        def pal():
            return _get_palette()

        how_dialog = ui.dialog()
        with how_dialog:
            how_card = ui.column().classes("w-full max-w-[540px] p-6 rounded-2xl gap-4")
            with how_card:
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    how_title_lbl = ui.label("").classes("font-head text-xl font-bold")
                    ui.icon("help_outline").classes("text-2xl").style("color: #22D3EE;")

                how_box_1 = ui.column().classes("w-full p-3 rounded-xl gap-1")
                with how_box_1:
                    how_s1_t = ui.label("").classes("font-head text-sm font-bold")
                    how_s1_d = ui.label("").classes("text-xs")

                how_box_2 = ui.column().classes("w-full p-3 rounded-xl gap-1")
                with how_box_2:
                    how_s2_t = ui.label("").classes("font-head text-sm font-bold")
                    how_s2_d = ui.label("").classes("text-xs")

                how_box_3 = ui.column().classes("w-full p-3 rounded-xl gap-1")
                with how_box_3:
                    how_s3_t = ui.label("").classes("font-head text-sm font-bold")
                    how_s3_d = ui.label("").classes("text-xs")

                with ui.row().classes("w-full justify-end"):
                    how_close_btn = ui.button("", on_click=how_dialog.close).classes("ui-btn font-head font-bold px-4 py-1")

        actual_dialog = ui.dialog()
        with actual_dialog:
            actual_card = ui.column().classes("w-full max-w-[400px] p-5 rounded-2xl gap-3")
            with actual_card:
                actual_title_lbl = ui.label("").classes("font-head text-lg font-bold")
                actual_input = ui.input(value="", placeholder="0.00").props("outlined dense").classes("w-full font-mono-num")
                with ui.row().classes("w-full justify-end gap-2"):
                    actual_cancel_btn = ui.button("", on_click=actual_dialog.close).classes("ui-btn font-head font-bold px-3 py-1")
                    actual_save_btn = ui.button("", on_click=lambda: submit_actual_spent()).classes("ui-btn font-head font-bold px-4 py-1")

        outer_wrap = ui.column().classes("w-full max-w-full overflow-x-hidden px-2 sm:px-6 py-2 sm:py-4 gap-3 sm:gap-4")

        with outer_wrap:
            title_card = ui.column().classes("w-full p-3.5 sm:p-5 rounded-2xl gap-1")
            with title_card:
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-baseline gap-2 flex-wrap"):
                        hero_l1_lbl = ui.label("").classes("font-head text-xl sm:text-3xl font-bold leading-tight")
                        hero_l2_lbl = ui.label("").classes("font-serif-note text-2xl sm:text-4xl font-bold leading-tight")
                    with ui.row().classes("items-center gap-2"):
                        how_btn = ui.button("", icon="help_outline", on_click=how_dialog.open).classes("ui-btn font-head text-[11px] sm:text-xs font-bold px-3 sm:px-4 py-1.5 sm:py-2")
                        mode_btn = ui.button("", on_click=lambda: toggle_mode()).classes("circle-mode-btn font-head text-sm font-bold flex items-center justify-center")

                hero_sub_lbl = ui.label("").classes("text-xs sm:text-sm")
                status_lbl = ui.label("").classes("text-xs font-bold")

            shell = ui.row().classes("w-full max-w-full overflow-x-hidden items-start gap-2 sm:gap-4 flex-nowrap")

            with shell:
                side_box = ui.column().classes("tab-rail p-1.5 rounded-2xl gap-2 items-center")
                with side_box:
                    nav_top_row = ui.row().classes("w-full items-center justify-center gap-1")
                    with nav_top_row:
                        brand_lbl = ui.label("").classes("font-mono-num text-sm font-bold tracking-wider")
                        toggle_nav_btn = ui.button("", on_click=lambda: toggle_nav()).classes("ui-btn font-mono-num text-xs font-bold px-1.5 py-0.5")

                    side_tabs_col = ui.column().classes("w-full gap-1.5 items-center")
                    with side_tabs_col:
                        side_pred_btn = ui.button("", on_click=lambda: set_tab("predictor")).classes("ui-btn font-head text-[10px] font-bold w-full justify-center px-1 py-1.5")
                        side_hist_btn = ui.button("", on_click=lambda: set_tab("history")).classes("ui-btn font-head text-[10px] font-bold w-full justify-center px-1 py-1.5")

                    ui.separator().classes("my-0.5 opacity-30")
                    lang_btn = ui.button("", on_click=lambda: toggle_lang()).classes("ui-btn font-mono-num text-[10px] font-bold w-full justify-center px-1 py-1.5")

                right_col = ui.column().classes("flex-1 min-w-0 max-w-full overflow-x-hidden gap-3 sm:gap-4")
                with right_col:
                    pred_panel = ui.column().classes("w-full p-4 sm:p-6 rounded-2xl gap-3 sm:gap-4 tab-panel")
                    with pred_panel:
                        sec1_title_lbl = ui.label("").classes("font-head text-lg sm:text-xl font-bold")
                        sec1_step_lbl = ui.label("").classes("text-xs sm:text-sm")

                        def _toggle_fare(e):
                            if e.value:
                                fare_in.value = "0"
                                fare_in.disable()
                            else:
                                fare_in.enable()

                        def _toggle_load(e):
                            if e.value:
                                load_in.value = "0"
                                load_in.disable()
                            else:
                                load_in.enable()

                        with ui.grid(columns=2).classes("w-full gap-3 sm:gap-4 items-start"):
                            total_in = ui.input(value="").props("outlined dense").classes("w-full font-mono-num")
                            days_in = ui.input(value="").props("outlined dense").classes("w-full font-mono-num")

                            with ui.column().classes("w-full gap-0.5"):
                                fare_in = ui.input(value="").props("outlined dense").classes("w-full font-mono-num")
                                no_fare_cb = ui.checkbox("Naka-BH / Hindi namamasahe (?0)", on_change=_toggle_fare).props("dense").classes("text-xs pt-0.5 pl-1")

                            with ui.column().classes("w-full gap-0.5"):
                                load_in = ui.input(value="").props("outlined dense").classes("w-full font-mono-num")
                                no_load_cb = ui.checkbox("May WiFi / Hindi nagloload (?0)", on_change=_toggle_load).props("dense").classes("text-xs pt-0.5 pl-1")

                                strip_box = ui.row().classes("w-full p-3 rounded-xl items-center justify-between gap-3 flex-wrap")
                                with strip_box:
                                    with ui.row().classes("items-center gap-2 flex-wrap"):
                                        predict_btn = ui.button("", on_click=lambda: on_predict()).classes("ui-btn font-head font-bold px-3 sm:px-4 py-2 text-xs sm:text-sm")
                                        retrain_btn = ui.button("", on_click=lambda: on_retrain_model()).classes("ui-btn font-head text-xs font-bold px-3 py-2")
                                    guide_lbl = ui.label("").classes("font-mono-num text-xs sm:text-sm font-bold")

                                alert_box = ui.row().classes("w-full p-3 rounded-xl items-center gap-2")
                                with alert_box:
                                    alert_lbl = ui.label("").classes("text-xs font-bold")

                                acc_alloc_wrap = ui.column().classes("w-full p-3 sm:p-4 rounded-2xl gap-2.5")
                                with acc_alloc_wrap:
                                    acc_alloc_toggle = ui.button(on_click=lambda: toggle_accordion("acc_allocation_open")).props("flat no-caps align=left").classes("acc-header-btn w-full p-0")
                                    with acc_alloc_toggle:
                                        with ui.row().classes("w-full items-center justify-between gap-2"):
                                            bd_title_lbl = ui.label("").classes("font-head text-xs sm:text-sm font-bold uppercase tracking-wider")
                                            acc_alloc_icon = ui.icon("expand_more").classes("acc-chevron text-lg")
                                    acc_alloc_body = ui.column().classes("w-full gap-2")
                                    with acc_alloc_body:
                                        with ui.grid(columns=2).classes("w-full gap-2 font-mono-num text-xs font-bold"):
                                            bd_fare_lbl = ui.label("")
                                            bd_load_lbl = ui.label("")
                                            bd_food_lbl = ui.label("")
                                            bd_proj_lbl = ui.label("")

                                acc_tips_wrap = ui.column().classes("w-full p-3 sm:p-4 rounded-2xl gap-2.5")
                                with acc_tips_wrap:
                                    acc_tips_toggle = ui.button(on_click=lambda: toggle_accordion("acc_tips_open")).props("flat no-caps align=left").classes("acc-header-btn w-full p-0")
                                    with acc_tips_toggle:
                                        with ui.row().classes("w-full items-center justify-between gap-2"):
                                            tips_title_lbl = ui.label("").classes("font-head text-sm font-bold")
                                            acc_tips_icon = ui.icon("expand_more").classes("acc-chevron text-lg")
                                    acc_tips_body = ui.column().classes("w-full gap-1.5")
                                    with acc_tips_body:
                                        tips_list_col = ui.column().classes("w-full gap-1.5")

                                acc_limits_wrap = ui.column().classes("w-full p-3 sm:p-4 rounded-2xl gap-2.5")
                                with acc_limits_wrap:
                                    acc_limits_toggle = ui.button(on_click=lambda: toggle_accordion("acc_limits_open")).props("flat no-caps align=left").classes("acc-header-btn w-full p-0")
                                    with acc_limits_toggle:
                                        with ui.row().classes("w-full items-center justify-between gap-2"):
                                            limits_acc_lbl = ui.label("").classes("font-head text-sm font-bold")
                                            acc_limits_icon = ui.icon("expand_more").classes("acc-chevron text-lg")
                                    acc_limits_body = ui.grid(columns=3).classes("w-full gap-2 sm:gap-4")
                                    with acc_limits_body:
                                        c1_card = ui.column().classes("p-3 sm:p-4 rounded-2xl gap-1.5 sm:gap-2 showcase-card")
                                        with c1_card:
                                            c1_badge_lbl = ui.label("").classes("font-mono-num text-[10px] sm:text-[11px] font-bold px-2 py-0.5 sm:py-1 rounded")
                                            c1_title_lbl = ui.label("").classes("font-head text-sm sm:text-base font-bold")
                                            c1_sub_lbl = ui.label("").classes("text-[11px] sm:text-xs")
                                            custom_val_lbl = ui.label(f"₱{PRED_HOLDER['data']['custom_pred']:.2f}").classes("font-mono-num text-lg sm:text-2xl font-bold")

                                        c2_card = ui.column().classes("p-3 sm:p-4 rounded-2xl gap-1.5 sm:gap-2 showcase-card")
                                        with c2_card:
                                            c2_badge_lbl = ui.label("").classes("font-mono-num text-[10px] sm:text-[11px] font-bold px-2 py-0.5 sm:py-1 rounded")
                                            c2_title_lbl = ui.label("").classes("font-head text-sm sm:text-base font-bold")
                                            c2_sub_lbl = ui.label("").classes("text-[11px] sm:text-xs")
                                            ml_val_lbl = ui.label(f"₱{PRED_HOLDER['data']['ml_pred']:.2f}").classes("font-mono-num text-lg sm:text-2xl font-bold")

                                        c3_card = ui.column().classes("p-3 sm:p-4 rounded-2xl gap-1.5 sm:gap-2 showcase-card")
                                        with c3_card:
                                            c3_badge_lbl = ui.label("").classes("font-mono-num text-[10px] sm:text-[11px] font-bold px-2 py-0.5 sm:py-1 rounded")
                                            c3_title_lbl = ui.label("").classes("font-head text-sm sm:text-base font-bold")
                                            c3_sub_lbl = ui.label("").classes("text-[11px] sm:text-xs")
                                            hybrid_val_lbl = ui.label(f"₱{PRED_HOLDER['data']['hybrid_pred']:.2f}").classes("font-mono-num text-xl sm:text-3xl font-bold")

                                            hist_panel = ui.column().classes("w-full p-4 sm:p-6 rounded-2xl gap-3 tab-panel")
                                            with hist_panel:
                                                sec4_title_lbl = ui.label("").classes("font-head text-lg sm:text-xl font-bold")
                                                sec4_note_lbl = ui.label("").classes("text-xs sm:text-sm")

                                                mae_box = ui.row().classes("w-full p-3 rounded-xl items-center justify-between gap-2 flex-wrap")
                                                with mae_box:
                                                    mae_lbl = ui.label("").classes("font-mono-num text-xs font-bold")
                                                    with ui.row().classes("items-center gap-2"):
                                                        refresh_hist_btn = ui.button("", on_click=lambda: refresh_history_ui()).classes("ui-btn font-head text-xs font-bold px-3 py-1")
                                                        delete_all_btn = ui.button("", on_click=lambda: handle_delete_all()).classes("ui-btn font-head text-xs font-bold px-3 py-1")

                                                def open_actual_dialog(row_data: dict):
                                                    if not isinstance(row_data, dict) or row_data.get("id") is None:
                                                        return
                                                    actual_target["id"] = int(row_data["id"])
                                                    cur_val = row_data.get("actual_spent")
                                                    actual_input.value = "" if cur_val in (None, "", "None") else str(cur_val)
                                                    actual_dialog.open()

                                                def submit_actual_spent():
                                                    rec_id = actual_target.get("id")
                                                    if rec_id is None:
                                                        return
                                                    try:
                                                        val = float(actual_input.value)
                                                        if val < 0:
                                                            raise ValueError("Negative value")
                                                    except (ValueError, TypeError):
                                                        ui.notify(tr()["status_err"], type="negative")
                                                        return

                                                    try:
                                                        update_actual_spent(rec_id, val)
                                                        actual_dialog.close()
                                                        ui.notify(f"Saved actual spent ₱{val:.2f} for #{rec_id}", type="positive")
                                                        refresh_history_ui()
                                                    except Exception as e:
                                                        ui.notify(f"Actual spent save error: {e}", type="negative")

                                                def handle_delete_row(row_data: dict):
                                                    if not isinstance(row_data, dict):
                                                        return
                                                    rec_id = row_data.get("id")
                                                    if rec_id is None:
                                                        return
                                                    try:
                                                        delete_prediction(int(rec_id))
                                                        ui.notify(f"Deleted record #{rec_id}", type="positive")
                                                        refresh_history_ui()
                                                    except Exception as e:
                                                        ui.notify(f"Delete error: {e}", type="negative")

                                                def handle_delete_all():
                                                    try:
                                                        clear_all_predictions()
                                                        STATE["session_computed_count"] = 0
                                                        ui.notify("Deleted all history records", type="positive")
                                                        refresh_history_ui()
                                                    except Exception as e:
                                                        ui.notify(f"Delete all error: {e}", type="negative")

                                                history_columns = [
                                                    {"name": "id", "label": "ID", "field": "id", "align": "left"},
                                                    {"name": "total_budget", "label": "Weekly Baon (₱)", "field": "total_budget", "align": "right"},
                                                    {"name": "days", "label": "School Days", "field": "days", "align": "right"},
                                                    {"name": "hybrid_pred", "label": "Daily Limit (₱)", "field": "hybrid_pred", "align": "right"},
                                                    {"name": "actual_spent", "label": "Actual (₱)", "field": "actual_spent_disp", "align": "right"},
                                                    {"name": "abs_err", "label": "Diff (₱)", "field": "abs_err_disp", "align": "right"},
                                                    {"name": "created_at", "label": "Saved At", "field": "created_at", "align": "left"},
                                                    {"name": "actions", "label": "Action", "field": "actions", "align": "center"},
                                                ]
                                                history_table = ui.table(columns=history_columns, rows=[], row_key="id").classes("w-full font-mono-num")
                                                history_table.add_slot(
                                                    "body-cell-actions",
                                                    """
                                                    <q-td :props="props">
                                                        <q-btn
                                                            flat
                                                            dense
                                                            color="cyan"
                                                            icon="edit"
                                                            label="Actual"
                                                            @click="$parent.$emit('log_actual', props.row)"
                                                        />
                                                        <q-btn
                                                            flat
                                                            dense
                                                            color="negative"
                                                            icon="delete"
                                                            label="Delete"
                                                            @click="$parent.$emit('delete_row', props.row)"
                                                        />
                                                    </q-td>
                                                    """,
                                                )
                                                history_table.on("log_actual", lambda e: open_actual_dialog(e.args))
                                                history_table.on("delete_row", lambda e: handle_delete_row(e.args))

                                                def refresh_history_ui():
                                                    d = tr()
                                                    if STATE["session_computed_count"] <= 0:
                                                        history_table.rows = []
                                                        history_table.update()
                                                        mae_lbl.text = d["mae_empty"]
                                                        return

                                                    try:
                                                        rows = get_history(limit=50)
                                                        formatted_rows = []
                                                        abs_errors = []
                                                        for r in rows:
                                                            item = dict(r)
                                                            if "created_at" in item and item["created_at"] is not None:
                                                                item["created_at"] = str(item["created_at"])

                                                            act_raw = item.get("actual_spent")
                                                            hyb_raw = item.get("hybrid_pred")
                                                            if act_raw is not None and str(act_raw) != "":
                                                                act_f = float(act_raw)
                                                                item["actual_spent_disp"] = f"₱{act_f:.2f}"
                                                                if hyb_raw is not None:
                                                                    err_f = abs(float(hyb_raw) - act_f)
                                                                    abs_errors.append(err_f)
                                                                    item["abs_err_disp"] = f"₱{err_f:.2f}"
                                                                else:
                                                                    item["abs_err_disp"] = "-"
                                                            else:
                                                                item["actual_spent_disp"] = "-"
                                                                item["abs_err_disp"] = "-"

                                                            formatted_rows.append(item)

                                                        history_table.rows = formatted_rows
                                                        history_table.update()

                                                        if abs_errors:
                                                            mae_val = sum(abs_errors) / len(abs_errors)
                                                            mae_lbl.text = d["mae_val"](mae_val, len(abs_errors))
                                                        else:
                                                            mae_lbl.text = d["mae_empty"]
                                                    except Exception as e:
                                                        ui.notify(f"History load error: {e}", type="negative")

                                    def trigger_tab_anim(active_panel, inactive_panel):
                                        active_panel.visible = True
                                        inactive_panel.visible = False
                                        active_panel.classes(remove="tab-panel")
                                        ui.timer(0.01, lambda: active_panel.classes(add="tab-panel"), once=True)

                                    def _sync_accordion_icon(icon_el, is_open: bool, color_hex: str):
                                        icon_el.style(f"color: {color_hex};")
                                        if is_open:
                                            icon_el.classes(remove="acc-chevron-collapsed")
                                        else:
                                            icon_el.classes(add="acc-chevron-collapsed")

                                    def _recalculate_current_view(retrain: bool = False) -> bool:
                                        global ML_WEIGHTS
                                        d = tr()
                                        if retrain:
                                            ML_WEIGHTS = load_or_train_weights(force_retrain=True)
                                        try:
                                            tot_val = float((total_in.value or "").strip() or 1000.0)
                                            days_val = int(float((days_in.value or "").strip() or 5))
                                            fare_val = float((fare_in.value or "").strip() or 0.0)
                                            load_val = float((load_in.value or "").strip() or 0.0)
                                            res = compute_single_prediction(tot_val, days_val, fare_val, load_val)
                                        except ValueError:
                                            apply_ui(status_msg=d["status_err"])
                                            return False

                                        PRED_HOLDER["data"] = res
                                        return True

                                    def apply_ui(status_msg: str | None = None, animate_tab: bool = False):
                                        d = tr()
                                        p = pal()
                                        r_now = PRED_HOLDER["data"]
                                        dark_view.value = STATE["dark"]
                                        ui.query("body").style(f"background-color: {p['page_bg']}; color: {p['text_main']};")

                                        is_pred = STATE["tab"] == "predictor"
                                        if animate_tab:
                                            if is_pred:
                                                trigger_tab_anim(pred_panel, hist_panel)
                                            else:
                                                trigger_tab_anim(hist_panel, pred_panel)
                                        else:
                                            pred_panel.visible = is_pred
                                            hist_panel.visible = not is_pred

                                        expanded = bool(STATE["nav_expanded"])
                                        if expanded:
                                            side_box.classes(remove="p-1.5 items-center", add="tab-rail-expanded p-3.5 sm:p-4 items-stretch")
                                        else:
                                            side_box.classes(remove="tab-rail-expanded p-3.5 sm:p-4 items-stretch", add="p-1.5 items-center")

                                        side_box.style(f"background-color: {p['hero_bg']}; border: 1.5px solid {p['hero_border']};")
                                        nav_top_row.classes(
                                            remove="justify-center justify-between flex-col flex-row",
                                            add="flex-row justify-between" if expanded else "flex-col justify-center",
                                        )
                                        brand_lbl.text = d["brand"] if expanded else d["brand_sign"]
                                        brand_lbl.style(f"color: {p['gold']};")
                                        toggle_nav_btn.text = d["collapse_btn"] if expanded else d["expand_btn"]
                                        toggle_nav_btn.style(f"background-color: {p['nav_bg']} !important; color: {p['accent']} !important; border: 1px solid {p['accent']};")

                                        side_tabs_col.classes(remove="items-center items-stretch", add="items-stretch" if expanded else "items-center")
                                        side_pred_btn.text = d["tab_pred"] if expanded else d["tab_pred_mini"]
                                        side_hist_btn.text = d["tab_hist"] if expanded else d["tab_hist_mini"]
                                        side_pred_btn.classes(remove="justify-center justify-start px-1 px-3", add="justify-start px-3" if expanded else "justify-center px-1")
                                        side_hist_btn.classes(remove="justify-center justify-start px-1 px-3", add="justify-start px-3" if expanded else "justify-center px-1")

                                        pred_active_style = f"background-color: {p['active_bg']} !important; color: #FFFFFF !important; border: 1px solid {p['accent']};"
                                        pred_inactive_style = f"background-color: {p['nav_bg']} !important; color: {'#FFFFFF' if STATE['dark'] else p['text_main']} !important; border: 1px solid {p['sub_border']};"
                                        hist_active_style = f"background-color: {p['active_bg']} !important; color: #FFFFFF !important; border: 1px solid {p['accent']};"
                                        hist_inactive_style = f"background-color: {p['nav_bg']} !important; color: {'#FFFFFF' if STATE['dark'] else p['text_main']} !important; border: 1px solid {p['sub_border']};"

                                        side_pred_btn.style(pred_active_style if is_pred else pred_inactive_style)
                                        side_hist_btn.style(hist_active_style if not is_pred else hist_inactive_style)

                                        title_card.style(f"background-color: {p['hero_bg']}; border: 1.5px solid {p['hero_border']};")
                                        pred_panel.style(f"background-color: {p['card_bg']}; border: 1px solid {p['card_border']};")
                                        hist_panel.style(f"background-color: {p['card_bg']}; border: 1px solid {p['card_border']};")
                                        strip_box.style(f"background-color: {p['strip_bg']}; border: 1px solid {p['sub_border']};")
                                        acc_alloc_wrap.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
                                        acc_tips_wrap.style(f"background-color: {p['sub_bg']}; border: 1.5px solid {p['accent']};")
                                        acc_limits_wrap.style(f"background-color: {p['card_bg']}; border: 1px solid {p['sub_border']};")
                                        mae_box.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
                                        mae_lbl.style(f"color: {p['accent']};")

                                        alloc_open = bool(STATE["acc_allocation_open"])
                                        acc_alloc_body.visible = alloc_open
                                        _sync_accordion_icon(acc_alloc_icon, alloc_open, p["accent"])

                                        tips_open = bool(STATE["acc_tips_open"])
                                        acc_tips_body.visible = tips_open
                                        _sync_accordion_icon(acc_tips_icon, tips_open, p["gold"])

                                        limits_open = bool(STATE["acc_limits_open"])
                                        acc_limits_body.visible = limits_open
                                        _sync_accordion_icon(acc_limits_icon, limits_open, p["accent"])

                                        alert_level = r_now.get("alert_level", "safe")
                                        if alert_level == "high_fixed":
                                            alert_box.style(f"background-color: {p['bad_bg']}; border: 1px solid {p['bad_fg']};")
                                            alert_lbl.style(f"color: {p['bad_fg']};")
                                            alert_lbl.text = d["alert_high_fixed"](r_now)
                                        elif alert_level == "over":
                                            alert_box.style(f"background-color: {p['bad_bg']}; border: 1px solid {p['bad_fg']};")
                                            alert_lbl.style(f"color: {p['bad_fg']};")
                                            alert_lbl.text = d["alert_over"](r_now)
                                        elif alert_level == "tight":
                                            alert_box.style(f"background-color: {p['warn_bg']}; border: 1px solid {p['warn_fg']};")
                                            alert_lbl.style(f"color: {p['warn_fg']};")
                                            alert_lbl.text = d["alert_tight"](r_now)
                                        else:
                                            alert_box.style(f"background-color: {p['ok_bg']}; border: 1px solid {p['ok_fg']};")
                                            alert_lbl.style(f"color: {p['ok_fg']};")
                                            alert_lbl.text = d["alert_safe"](r_now)

                                        bd_title_lbl.text = d["bd_title"]
                                        bd_title_lbl.style(f"color: {p['text_sub']};")
                                        bd_fare_lbl.text = d["bd_fare"](r_now)
                                        bd_fare_lbl.style(f"color: {p['text_main']};")
                                        bd_load_lbl.text = d["bd_load"](r_now)
                                        bd_load_lbl.style(f"color: {p['text_main']};")
                                        bd_food_lbl.text = d["bd_food"](r_now)
                                        bd_food_lbl.style(f"color: {p['accent']};")
                                        bd_proj_lbl.text = d["bd_proj"](r_now)
                                        bd_proj_lbl.style(f"color: {p['gold']};")

                                        tips_title_lbl.text = d["tips_title"]
                                        tips_title_lbl.style(f"color: {p['gold']};")
                                        tips_list_col.clear()
                                        with tips_list_col:
                                            for tip_line in build_tipid_advice(r_now, STATE["lang"]):
                                                ui.label(tip_line).classes("text-xs leading-relaxed").style(f"color: {p['text_main']};")

                                        limits_acc_lbl.text = d["limits_acc_title"]
                                        limits_acc_lbl.style(f"color: {p['accent']};")

                                        how_card.style(f"background-color: {p['card_bg']}; border: 1.5px solid {p['hero_border']}; color: {p['text_main']};")
                                        for hbox in (how_box_1, how_box_2, how_box_3):
                                            hbox.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
                                        how_title_lbl.text = d["how_title"]
                                        how_title_lbl.style(f"color: {p['text_main']};")
                                        how_s1_t.text = d["how_s1_t"]
                                        how_s1_t.style(f"color: {p['accent']};")
                                        how_s1_d.text = d["how_s1_d"]
                                        how_s1_d.style(f"color: {p['text_main']};")
                                        how_s2_t.text = d["how_s2_t"]
                                        how_s2_t.style(f"color: {p['gold']};")
                                        how_s2_d.text = d["how_s2_d"]
                                        how_s2_d.style(f"color: {p['text_main']};")
                                        how_s3_t.text = d["how_s3_t"]
                                        how_s3_t.style(f"color: {p['accent']};")
                                        how_s3_d.text = d["how_s3_d"]
                                        how_s3_d.style(f"color: {p['text_main']};")
                                        how_close_btn.text = d["how_close"]
                                        how_close_btn.style(f"background-color: {p['active_bg']} !important; color: #FFFFFF !important;")

                                        actual_card.style(f"background-color: {p['card_bg']}; border: 1.5px solid {p['hero_border']}; color: {p['text_main']};")
                                        actual_title_lbl.text = d["actual_modal_title"]
                                        actual_title_lbl.style(f"color: {p['text_main']};")
                                        actual_input.props(f'label="{d["actual_modal_label"]}"')
                                        actual_save_btn.text = d["actual_save_btn"]
                                        actual_save_btn.style(f"background-color: {p['active_bg']} !important; color: #FFFFFF !important;")
                                        actual_cancel_btn.text = d["actual_cancel_btn"]
                                        actual_cancel_btn.style(f"background-color: {p['nav_bg']} !important; color: {p['text_main']} !important;")

                                        c1_card.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
                                        c2_card.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
                                        c3_card.style(f"background-color: {p['hyb_bg']}; border: 1.5px solid {p['hyb_border']};")

                                        toggle_fg = "#FFFFFF" if STATE["dark"] else p["text_main"]
                                        mode_btn.text = d["mode_light_sign"] if STATE["dark"] else d["mode_dark_sign"]
                                        mode_btn.style(
                                            f"background-color: {p['nav_bg']} !important; color: {p['gold'] if STATE['dark'] else p['text_main']} !important; border: 1.5px solid {p['accent']};"
                                        )

                                        lang_btn.text = d["lang_btn"] if expanded else d["lang_sign"]
                                        lang_btn.classes(remove="justify-center justify-start px-1 px-3", add="justify-start px-3" if expanded else "justify-center px-1")
                                        lang_btn.style(f"background-color: {p['nav_bg']} !important; color: {toggle_fg} !important;")

                                        how_btn.text = d["how_btn"]
                                        how_btn.style(f"background-color: {p['nav_bg']} !important; color: {p['accent']} !important; border: 1px solid {p['accent']};")

                                        hero_l1_lbl.text = d["hero_l1"]
                                        hero_l1_lbl.style(f"color: {p['text_main']};")
                                        hero_l2_lbl.text = d["hero_l2"]
                                        hero_l2_lbl.style(f"color: {p['accent']};")
                                        hero_sub_lbl.text = d["hero_sub"]
                                        hero_sub_lbl.style(f"color: {p['text_sub']};")

                                        status_lbl.text = status_msg if status_msg is not None else d["status_ready"]
                                        status_lbl.style(f"color: {p['accent']};")

                                        sec1_title_lbl.text = d["sec1_title"]
                                        sec1_title_lbl.style(f"color: {p['text_main']};")
                                        sec1_step_lbl.text = d["sec1_step"]
                                        sec1_step_lbl.style(f"color: {p['text_sub']};")

                                        total_in.props(f'label="{d["total"]}" placeholder="{d["ph_total"]}"')
                                        days_in.props(f'label="{d["days"]}" placeholder="{d["ph_days"]}"')
                                        fare_in.props(f'label="{d["fare"]}" placeholder="{d["ph_fare"]}"')
                                        load_in.props(f'label="{d["load"]}" placeholder="{d["ph_load"]}"')
                                        no_fare_cb.text = d["cb_no_fare"]
                                        no_load_cb.text = d["cb_no_load"]

                                        predict_btn.text = d["predict_btn"]
                                        predict_btn.style(f"background-color: {p['cta_bg']} !important; color: {p['cta_fg']} !important;")

                                        retrain_btn.text = d["retrain_btn"]
                                        retrain_btn.style(f"background-color: {p['nav_bg']} !important; color: {p['accent']} !important; border: 1px solid {p['accent']};")

                                        guide_lbl.text = d["guide"](r_now)
                                        guide_lbl.style(f"color: {p['accent']};")

                                        c1_badge_lbl.text = d["c1_badge"]
                                        c2_badge_lbl.text = d["c2_badge"]
                                        c3_badge_lbl.text = d["c3_badge"]
                                        for b_lbl in (c1_badge_lbl, c2_badge_lbl, c3_badge_lbl):
                                            b_lbl.style(f"background-color: {p['badge_bg']}; color: {p['accent']};")

                                        c1_title_lbl.text = d["c1_title"]
                                        c2_title_lbl.text = d["c2_title"]
                                        c3_title_lbl.text = d["c3_title"]
                                        for t_lbl in (c1_title_lbl, c2_title_lbl, c3_title_lbl):
                                            t_lbl.style(f"color: {p['text_main']};")

                                        c1_sub_lbl.text = d["c1_sub"]
                                        c2_sub_lbl.text = d["c2_sub"]
                                        c3_sub_lbl.text = d["c3_sub"]
                                        for s_lbl in (c1_sub_lbl, c2_sub_lbl, c3_sub_lbl):
                                            s_lbl.style(f"color: {p['text_sub']};")

                                        custom_val_lbl.text = f"₱{r_now['custom_pred']:.2f}"
                                        custom_val_lbl.style(f"color: {p['text_main']};")
                                        ml_val_lbl.text = f"₱{r_now['ml_pred']:.2f}"
                                        ml_val_lbl.style(f"color: {p['gold']};")
                                        hybrid_val_lbl.text = f"₱{r_now['hybrid_pred']:.2f}"
                                        hybrid_val_lbl.style(f"color: {p['accent']};")

                                        sec4_title_lbl.text = d["sec4_title"]
                                        sec4_title_lbl.style(f"color: {p['text_main']};")
                                        sec4_note_lbl.text = d["sec4_note"]
                                        sec4_note_lbl.style(f"color: {p['text_sub']};")
                                        refresh_hist_btn.text = d["refresh_hist_btn"]
                                        refresh_hist_btn.style(f"background-color: {p['active_bg']} !important; color: #FFFFFF !important;")
                                        delete_all_btn.text = d["delete_all_btn"]
                                        delete_all_btn.style(f"background-color: {p['bad_bg']} !important; color: {p['bad_fg']} !important; border: 1px solid {p['bad_fg']};")

                                    def toggle_nav():
                                        STATE["nav_expanded"] = not STATE["nav_expanded"]
                                        apply_ui()

                                    def toggle_accordion(state_key: str):
                                        STATE[state_key] = not STATE[state_key]
                                        apply_ui()

                                    def set_tab(name: str):
                                        STATE["tab"] = name
                                        if name == "history":
                                            refresh_history_ui()
                                        apply_ui(animate_tab=True)

                                    def toggle_lang():
                                        STATE["lang"] = "en" if STATE["lang"] == "tl" else "tl"
                                        refresh_history_ui()
                                        apply_ui()

                                    def toggle_mode():
                                        STATE["dark"] = not STATE["dark"]
                                        apply_ui()

                                    def on_retrain_model():
                                        if not _recalculate_current_view(retrain=True):
                                            return
                                        apply_ui(status_msg=tr()["status_retrained"])

                                    def on_predict():
                                        d = tr()
                                        if not _recalculate_current_view(retrain=False):
                                            return

                                        res = PRED_HOLDER["data"]
                                        try:
                                            tot_val = float((total_in.value or "").strip() or 1000.0)
                                            days_val = int(float((days_in.value or "").strip() or 5))
                                            fare_val = float((fare_in.value or "").strip() or 0.0)
                                            load_val = float((load_in.value or "").strip() or 0.0)
                                            save_prediction({
                                                "total_budget": tot_val,
                                                "days": days_val,
                                                "fare": fare_val,
                                                "school_load": load_val,
                                                "savings_pct": 0.0,
                                                "prev_spent": 0.0,
                                                "custom_pred": res["custom_pred"],
                                                "ml_pred": res["ml_pred"],
                                                "hybrid_pred": res["hybrid_pred"],
                                            })
                                            STATE["session_computed_count"] += 1
                                            refresh_history_ui()
                                        except Exception as e:
                                            ui.notify(f"History save warning: {e}", type="warning")

                                        apply_ui(status_msg=d["status_done"])

                                    apply_ui()
                                    refresh_history_ui()


def run_nicegui_app():
    port = int(os.environ.get("PORT", 8555))
    ui.run(host="0.0.0.0", port=port, reload=False, show=False)


def main():
    print(f"Dataset rows: {len(DATASET)} | Train: {len(TRAIN_DATA)} | Test: {len(TEST_DATA)}")
    run_nicegui_app()


if __name__ == "__main__":
    main()
