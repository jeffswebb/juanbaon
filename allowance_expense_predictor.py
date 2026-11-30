import csv
import math
import os
import random
from nicegui import ui
from db_history import get_history, save_prediction

try:
    from db_history import delete_prediction as _db_delete_prediction
except ImportError:
    _db_delete_prediction = None


def delete_prediction(record_id: int):
    if callable(_db_delete_prediction):
        _db_delete_prediction(int(record_id))
        return
    import mysql.connector

    conn = mysql.connector.connect(
        host="localhost",
        port=3306,
        user="root",
        password="",
        database="juanbaon_db",
    )
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM prediction_history WHERE id = %s", (int(record_id),))
        conn.commit()
    finally:
        cursor.close()
        conn.close()


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "allowance_expense_dataset_4000.csv")


def custom_rule_prediction(total_budget: float, days: int, fare: float, school_load: float, savings_pct: float, prev_spent: float) -> dict:
    days_safe = max(1, int(days))
    fixed_daily = max(0.0, float(fare)) + max(0.0, float(school_load))
    net_total = max(0.0, float(total_budget) * (1.0 - max(0.0, min(80.0, float(savings_pct))) / 100.0))
    daily_budget = net_total / days_safe
    discretionary = max(0.0, daily_budget - fixed_daily)
    anchor_prev = max(0.0, float(prev_spent))
    pred = fixed_daily + (0.72 * discretionary + 0.28 * min(anchor_prev, daily_budget * 1.35))
    return {
        "daily_budget": daily_budget,
        "fare": float(fare),
        "school_load": float(school_load),
        "custom_pred": round(max(0.0, pred), 2),
    }


def generate_or_load_dataset(path: str, n_rows: int = 4000) -> list[dict]:
    if os.path.exists(path):
        rows = []
        with open(path, mode="r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    rows.append({
                        "total_budget": float(r["total_budget"]),
                        "days": int(float(r["days"])),
                        "fare": float(r["fare"]),
                        "school_load": float(r["school_load"]),
                        "savings_pct": float(r["savings_pct"]),
                        "prev_spent": float(r["prev_spent"]),
                        "actual_spent": float(r["actual_spent"]),
                    })
                except (KeyError, ValueError):
                    continue
        if len(rows) >= 100:
            return rows

    rng = random.Random(42)
    rows = []
    for _ in range(n_rows):
        total_budget = round(rng.uniform(400.0, 2500.0), 2)
        days = rng.randint(2, 7)
        fare = round(rng.uniform(10.0, 120.0), 2)
        school_load = round(rng.uniform(0.0, 80.0), 2)
        savings_pct = round(rng.uniform(0.0, 35.0), 1)
        prev_spent = round(rng.uniform(40.0, 450.0), 2)

        rule_info = custom_rule_prediction(total_budget, days, fare, school_load, savings_pct, prev_spent)
        noise = rng.gauss(0.0, 12.0)
        actual_spent = round(max(15.0, rule_info["custom_pred"] * 0.92 + prev_spent * 0.08 + noise), 2)

        rows.append({
            "total_budget": total_budget,
            "days": days,
            "fare": fare,
            "school_load": school_load,
            "savings_pct": savings_pct,
            "prev_spent": prev_spent,
            "actual_spent": actual_spent,
        })

    fieldnames = ["total_budget", "days", "fare", "school_load", "savings_pct", "prev_spent", "actual_spent"]
    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


DATASET = generate_or_load_dataset(DATASET_PATH, 4000)
SPLIT_IDX = int(len(DATASET) * 0.8)
TRAIN_DATA = DATASET[:SPLIT_IDX]
TEST_DATA = DATASET[SPLIT_IDX:]


def extract_features(row: dict) -> list[float]:
    days_safe = max(1.0, float(row["days"]))
    daily_budget = float(row["total_budget"]) / days_safe
    sav_ratio = float(row["savings_pct"]) / 100.0
    return [
        1.0,
        daily_budget / 100.0,
        float(row["fare"]) / 50.0,
        float(row["school_load"]) / 50.0,
        sav_ratio,
        float(row["prev_spent"]) / 100.0,
    ]


def train_gradient_descent(train_rows: list[dict], lr: float = 0.015, epochs: int = 250) -> list[float]:
    if not train_rows:
        return [120.0, 40.0, 20.0, 15.0, -30.0, 10.0]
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


ML_WEIGHTS = train_gradient_descent(TRAIN_DATA)


def ml_predict_row(row: dict, weights: list[float]) -> float:
    x = extract_features(row)
    val = sum(wj * xj for wj, xj in zip(weights, x))
    return max(0.0, val)


def compute_single_prediction(total_budget: float, days: int, fare: float, school_load: float, savings_pct: float, prev_spent: float) -> dict:
    sample = {
        "total_budget": float(total_budget),
        "days": max(1, int(days)),
        "fare": float(fare),
        "school_load": float(school_load),
        "savings_pct": float(savings_pct),
        "prev_spent": float(prev_spent),
    }
    base = custom_rule_prediction(
        sample["total_budget"],
        sample["days"],
        sample["fare"],
        sample["school_load"],
        sample["savings_pct"],
        sample["prev_spent"],
    )
    ml_val = round(ml_predict_row(sample, ML_WEIGHTS), 2)
    hybrid_val = round(0.35 * base["custom_pred"] + 0.65 * ml_val, 2)
    return {
        "daily_budget": base["daily_budget"],
        "fare": base["fare"],
        "school_load": base["school_load"],
        "custom_pred": base["custom_pred"],
        "ml_pred": ml_val,
        "hybrid_pred": hybrid_val,
    }


def run_nicegui_app():
    state = {"lang": "tl", "dark": True, "tab": "predictor"}
    pred_holder = {"data": compute_single_prediction(1000.0, 5, 40.0, 25.0, 15.0, 110.0)}

    i18n = {
        "tl": {
            "brand": "JuanBaon",
            "nav_label": "NAVIGATION",
            "hero_l1": "Predict Your Daily",
            "hero_l2": "Allowance",
            "hero_sub": f"Tinatayang pang-araw na gastos base sa baon, pamasahe, load, target na ipon, at gastos kahapon ({len(DATASET)} rows: {len(TRAIN_DATA)} train, {len(TEST_DATA)} test).",
            "how_btn": "? How It Works",
            "how_title": "Paano Gumagana ang JuanBaon",
            "how_s1_t": "1. Kinakalkula Muna ang Ipon at Fixed Costs",
            "how_s1_d": "Ibinabawas muna ang Target na Ipon (%) sa kabuuang baon, hinahati sa bilang ng araw, at inuuna ang pamasahe at school/data load.",
            "how_s2_t": "2. Pinagsasama ang Rule Engine at Machine Learning",
            "how_s2_d": "Ang Custom Algorithm ay sumusunod sa budget logic, habang ang ML Model (Gradient Descent) ay natututo sa 3,200 training records.",
            "how_s3_t": "3. Hybrid Prediction at MySQL History",
            "how_s3_d": "Ang Hybrid Core (35% Custom + 65% ML) ang pangunahing rekomendasyon, at bawat prediction ay awtomatikong sine-save sa History tab.",
            "how_close": "Isara",
            "lang_btn": "⇄ English",
            "mode_light": "☀ Light Mode",
            "mode_dark": "☾ Dark Mode",
            "tab_pred": "① Predictor",
            "tab_sim": "② Presets",
            "tab_hist": "③ History",
            "sec1_title": "Input Parameters & Daily Forecast",
            "sec1_step": "Palitan ang mga numero sa ibaba at i-click ang 'Predict Daily Expense'.",
            "total": "Kabuuang Baon / Budget (₱)",
            "days": "Ilang Araw Pagkakasyahin",
            "fare": "Pamasahe Balikan / Araw (₱)",
            "load": "School / Data Load / Araw (₱)",
            "sav": "Target na Ipon (%)",
            "prev": "Gastos Kahapon (₱)",
            "predict_btn": "▶ Predict Daily Expense",
            "guide": lambda r: f"Daily Budget: ₱{r['daily_budget']:.2f}   •   Fixed: ₱{r['fare'] + r['school_load']:.2f}",
            "status_ready": "Handa na para i-test ang daily allowance prediction.",
            "status_done": "Na-update na ang prediction at na-save sa history.",
            "status_err": "Pakilagay ay valid numbers sa lahat ng fields.",
            "c1_badge": "◆ RULE ENGINE",
            "c1_title": "Custom Algorithm",
            "c1_sub": "Budget, ipon, at kahapon logic",
            "c2_badge": "▲ ML MODEL",
            "c2_title": "ML Model",
            "c2_sub": "Gradient descent (3,200 train)",
            "c3_badge": "★ HYBRID CORE",
            "c3_title": "Hybrid Prediction",
            "c3_sub": "35% Custom + 65% ML blend",
            "sec3_title": "Quick Demo Presets",
            "sec3_note": "Pindutin ang preset para awtomatikong malagyan ng sample values ang Predictor at makita agad ang resulta.",
            "p1_btn": "▸ Preset A",
            "p2_btn": "▸ Preset B",
            "p3_btn": "▸ Preset C",
            "p1_desc": "Tipid School Day: ₱800 baon / 5 araw • ₱20 pamasahe • ₱15 load • 20% ipon • ₱85 kahapon",
            "p2_desc": "Sakto Baon: ₱1,000 baon / 5 araw • ₱40 pamasahe • ₱25 load • 15% ipon • ₱110 kahapon",
            "p3_desc": "Mabigat na Pamasahe/Load: ₱1,200 baon / 4 araw • ₱70 pamasahe • ₱50 load • 10% ipon • ₱160 kahapon",
            "sec4_title": "Prediction History (MySQL)",
            "sec4_note": "Mga naka-save na prediction mula sa juanbaon_db (prediction_history).",
            "refresh_hist_btn": "↻ Refresh History",
        },
        "en": {
            "brand": "JuanBaon",
            "nav_label": "NAVIGATION",
            "hero_l1": "Predict Your Daily",
            "hero_l2": "Allowance",
            "hero_sub": f"Estimates daily spending from budget, fare, load, savings goal, and previous spend ({len(DATASET)} rows: {len(TRAIN_DATA)} train, {len(TEST_DATA)} test).",
            "how_btn": "? How It Works",
            "how_title": "How JuanBaon Works",
            "how_s1_t": "1. Deducts Target Savings & Fixed Costs First",
            "how_s1_d": "Subtracts Target Savings (%) from total budget, divides across days, and prioritizes daily fare and school/data load.",
            "how_s2_t": "2. Combines Rule Engine & Machine Learning",
            "how_s2_d": "The Custom Algorithm enforces budget rules while the ML Model (Gradient Descent) learns patterns from 3,200 training records.",
            "how_s3_t": "3. Hybrid Forecast & MySQL History",
            "how_s3_d": "The Hybrid Core (35% Custom + 65% ML) gives the main daily spending estimate and automatically saves every run to History.",
            "how_close": "Close",
            "lang_btn": "⇄ Tagalog",
            "mode_light": "☀ Light Mode",
            "mode_dark": "☾ Dark Mode",
            "tab_pred": "① Predictor",
            "tab_sim": "② Presets",
            "tab_hist": "③ History",
            "sec1_title": "Input Parameters & Daily Forecast",
            "sec1_step": "Adjust the values below and click 'Predict Daily Expense'.",
            "total": "Total Budget / Allowance (₱)",
            "days": "Number of Days",
            "fare": "Round-Trip Fare / Day (₱)",
            "load": "School / Data Load / Day (₱)",
            "sav": "Target Savings (%)",
            "prev": "Previous Day Spent (₱)",
            "predict_btn": "▶ Predict Daily Expense",
            "guide": lambda r: f"Daily Budget: ₱{r['daily_budget']:.2f}   •   Fixed: ₱{r['fare'] + r['school_load']:.2f}",
            "status_ready": "Ready to test daily allowance prediction.",
            "status_done": "Prediction updated and saved to history.",
            "status_err": "Please enter valid numbers in all fields.",
            "c1_badge": "◆ RULE ENGINE",
            "c1_title": "Custom Algorithm",
            "c1_sub": "Budget, savings, and prior spend logic",
            "c2_badge": "▲ ML MODEL",
            "c2_title": "ML Model",
            "c2_sub": "Gradient descent (3,200 train)",
            "c3_badge": "★ HYBRID CORE",
            "c3_title": "Hybrid Prediction",
            "c3_sub": "35% Custom + 65% ML blend",
            "sec3_title": "Quick Demo Presets",
            "sec3_note": "Click a preset to load realistic sample values into the Predictor and compute right away.",
            "p1_btn": "▸ Preset A",
            "p2_btn": "▸ Preset B",
            "p3_btn": "▸ Preset C",
            "p1_desc": "Frugal School Day: ₱800 budget / 5 days • ₱20 fare • ₱15 load • 20% savings • ₱85 prev day",
            "p2_desc": "Balanced Allowance: ₱1,000 budget / 5 days • ₱40 fare • ₱25 load • 15% savings • ₱110 prev day",
            "p3_desc": "Heavy Fare/Load Day: ₱1,200 budget / 4 days • ₱70 fare • ₱50 load • 10% savings • ₱160 prev day",
            "sec4_title": "Prediction History (MySQL)",
            "sec4_note": "Saved predictions from juanbaon_db (prediction_history).",
            "refresh_hist_btn": "↻ Refresh History",
        },
    }

    @ui.page("/", title="JuanBaon")
    def index_page():
        ui.add_head_html("""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Playfair+Display:ital,wght@0,700;1,600;1,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
        <style>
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

        dark_view = ui.dark_mode(True)

        def tr():
            return i18n[state["lang"]]

        def pal():
            if state["dark"]:
                return {
                    "page_bg": "#120B2E", "hero_bg": "#1B1147", "hero_border": "#7C3AED",
                    "card_bg": "#170F3B", "card_border": "#5B21B6", "strip_bg": "#120B2E",
                    "sub_bg": "#1E144D", "sub_border": "#6D28D9", "hyb_bg": "#24175E",
                    "hyb_border": "#22D3EE", "badge_bg": "#2E1C75", "nav_bg": "#26185C",
                    "active_bg": "#7C3AED", "cta_bg": "#F59E0B", "cta_fg": "#0F172A",
                    "text_main": "#F8FAFC", "text_sub": "#C4B5FD", "accent": "#22D3EE", "gold": "#FBBF24",
                }
            return {
                "page_bg": "#F3E8FF", "hero_bg": "#E9D5FF", "hero_border": "#7C3AED",
                "card_bg": "#FAF5FF", "card_border": "#C084FC", "strip_bg": "#F3E8FF",
                "sub_bg": "#FFFFFF", "sub_border": "#A855F7", "hyb_bg": "#EDE9FE",
                "hyb_border": "#0891B2", "badge_bg": "#E9D5FF", "nav_bg": "#DDD6FE",
                "active_bg": "#6D28D9", "cta_bg": "#D97706", "cta_fg": "#FFFFFF",
                "text_main": "#1E1B4B", "text_sub": "#4C1D95", "accent": "#0E7490", "gold": "#B45309",
            }

        # HOW IT WORKS MODAL DIALOG (TOP-RIGHT BUTTON TRIGGER)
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

        shell = ui.row().classes("w-full max-w-[1060px] mx-auto items-start gap-4 flex-wrap md:flex-nowrap")

        with shell:
            # LEFT SIDEBAR TABS & CONTROLS
            side_box = ui.column().classes("w-full md:w-[235px] shrink-0 p-5 rounded-2xl gap-3")
            with side_box:
                brand_lbl = ui.label("").classes("font-mono-num text-base font-bold tracking-wider")
                nav_tag_lbl = ui.label("").classes("font-mono-num text-[11px] font-bold tracking-widest")

                tab_pred_btn = ui.button("", on_click=lambda: set_tab("predictor")).classes("ui-btn font-head text-sm font-bold w-full justify-start px-4 py-2")
                tab_sim_btn = ui.button("", on_click=lambda: set_tab("presets")).classes("ui-btn font-head text-sm font-bold w-full justify-start px-4 py-2")
                tab_hist_btn = ui.button("", on_click=lambda: set_tab("history")).classes("ui-btn font-head text-sm font-bold w-full justify-start px-4 py-2")

                ui.separator().classes("my-1 opacity-30")

                mode_btn = ui.button("", on_click=lambda: toggle_mode()).classes("ui-btn font-head text-xs font-bold w-full justify-start px-4 py-2")
                lang_btn = ui.button("", on_click=lambda: toggle_lang()).classes("ui-btn font-head text-xs font-bold w-full justify-start px-4 py-2")

            # RIGHT CONTENT COLUMN
            right_col = ui.column().classes("flex-1 min-w-0 w-full gap-4")
            with right_col:
                hero_box = ui.column().classes("w-full p-6 rounded-2xl gap-2")
                with hero_box:
                    with ui.row().classes("w-full items-start justify-between gap-3 flex-wrap"):
                        with ui.column().classes("gap-1"):
                            hero_l1_lbl = ui.label("").classes("font-head text-3xl font-bold leading-tight")
                            hero_l2_lbl = ui.label("").classes("font-serif-note text-4xl font-bold leading-tight")
                        how_btn = ui.button("", icon="help_outline", on_click=how_dialog.open).classes("ui-btn font-head text-xs font-bold px-4 py-2")

                    hero_sub_lbl = ui.label("").classes("text-sm")
                    status_lbl = ui.label("").classes("text-xs font-bold")

                # TAB 1: PREDICTOR
                pred_panel = ui.column().classes("w-full p-6 rounded-2xl gap-4 tab-panel")
                with pred_panel:
                    sec1_title_lbl = ui.label("").classes("font-head text-xl font-bold")
                    sec1_step_lbl = ui.label("").classes("text-sm")

                    with ui.grid(columns=2).classes("w-full gap-3"):
                        total_in = ui.input(value="1000.0").props("outlined dense").classes("w-full font-mono-num")
                        days_in = ui.input(value="5").props("outlined dense").classes("w-full font-mono-num")
                        fare_in = ui.input(value="40.0").props("outlined dense").classes("w-full font-mono-num")
                        load_in = ui.input(value="25.0").props("outlined dense").classes("w-full font-mono-num")
                        sav_in = ui.input(value="15.0").props("outlined dense").classes("w-full font-mono-num")
                        prev_in = ui.input(value="110.0").props("outlined dense").classes("w-full font-mono-num")

                    strip_box = ui.row().classes("w-full p-3 rounded-xl items-center justify-between gap-3 flex-wrap")
                    with strip_box:
                        predict_btn = ui.button("", on_click=lambda: on_predict()).classes("ui-btn font-head font-bold px-4 py-2")
                        guide_lbl = ui.label("").classes("font-mono-num text-sm font-bold")

                    with ui.grid(columns=3).classes("w-full gap-4"):
                        c1_card = ui.column().classes("p-4 rounded-2xl gap-2 showcase-card")
                        with c1_card:
                            c1_badge_lbl = ui.label("").classes("font-mono-num text-[11px] font-bold px-2 py-1 rounded")
                            c1_title_lbl = ui.label("").classes("font-head text-base font-bold")
                            c1_sub_lbl = ui.label("").classes("text-xs")
                            custom_val_lbl = ui.label(f"₱{pred_holder['data']['custom_pred']:.2f}").classes("font-mono-num text-2xl font-bold")

                        c2_card = ui.column().classes("p-4 rounded-2xl gap-2 showcase-card")
                        with c2_card:
                            c2_badge_lbl = ui.label("").classes("font-mono-num text-[11px] font-bold px-2 py-1 rounded")
                            c2_title_lbl = ui.label("").classes("font-head text-base font-bold")
                            c2_sub_lbl = ui.label("").classes("text-xs")
                            ml_val_lbl = ui.label(f"₱{pred_holder['data']['ml_pred']:.2f}").classes("font-mono-num text-2xl font-bold")

                        c3_card = ui.column().classes("p-4 rounded-2xl gap-2 showcase-card")
                        with c3_card:
                            c3_badge_lbl = ui.label("").classes("font-mono-num text-[11px] font-bold px-2 py-1 rounded")
                            c3_title_lbl = ui.label("").classes("font-head text-base font-bold")
                            c3_sub_lbl = ui.label("").classes("text-xs")
                            hybrid_val_lbl = ui.label(f"₱{pred_holder['data']['hybrid_pred']:.2f}").classes("font-mono-num text-3xl font-bold")

                # TAB 2: PRESETS
                sim_panel = ui.column().classes("w-full p-6 rounded-2xl gap-3 tab-panel")
                with sim_panel:
                    sec3_title_lbl = ui.label("").classes("font-head text-xl font-bold")
                    sec3_note_lbl = ui.label("").classes("text-sm")

                    p_row_1 = ui.row().classes("w-full p-3 rounded-xl items-center gap-3 flex-wrap")
                    with p_row_1:
                        p1_btn = ui.button("", on_click=lambda: apply_preset(800.0, 5, 20.0, 15.0, 20.0, 85.0)).classes("ui-btn font-head font-bold")
                        p1_desc_lbl = ui.label("").classes("text-xs")

                    p_row_2 = ui.row().classes("w-full p-3 rounded-xl items-center gap-3 flex-wrap")
                    with p_row_2:
                        p2_btn = ui.button("", on_click=lambda: apply_preset(1000.0, 5, 40.0, 25.0, 15.0, 110.0)).classes("ui-btn font-head font-bold")
                        p2_desc_lbl = ui.label("").classes("text-xs")

                    p_row_3 = ui.row().classes("w-full p-3 rounded-xl items-center gap-3 flex-wrap")
                    with p_row_3:
                        p3_btn = ui.button("", on_click=lambda: apply_preset(1200.0, 4, 70.0, 50.0, 10.0, 160.0)).classes("ui-btn font-head font-bold")
                        p3_desc_lbl = ui.label("").classes("text-xs")

                # TAB 3: HISTORY (MYSQL)
                hist_panel = ui.column().classes("w-full p-6 rounded-2xl gap-3 tab-panel")
                with hist_panel:
                    sec4_title_lbl = ui.label("").classes("font-head text-xl font-bold")
                    sec4_note_lbl = ui.label("").classes("text-sm")
                    refresh_hist_btn = ui.button("", on_click=lambda: refresh_history_ui()).classes("ui-btn font-head font-bold")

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

                    history_columns = [
                        {"name": "id", "label": "ID", "field": "id", "align": "left"},
                        {"name": "total_budget", "label": "Budget (₱)", "field": "total_budget", "align": "right"},
                        {"name": "days", "label": "Days", "field": "days", "align": "right"},
                        {"name": "custom_pred", "label": "Custom (₱)", "field": "custom_pred", "align": "right"},
                        {"name": "ml_pred", "label": "ML (₱)", "field": "ml_pred", "align": "right"},
                        {"name": "hybrid_pred", "label": "Hybrid (₱)", "field": "hybrid_pred", "align": "right"},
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
                                color="negative"
                                icon="delete"
                                label="Delete"
                                @click="$parent.$emit('delete_row', props.row)"
                            />
                        </q-td>
                        """,
                    )
                    history_table.on("delete_row", lambda e: handle_delete_row(e.args))

        def refresh_history_ui():
            try:
                rows = get_history(limit=50)
                formatted_rows = []
                for r in rows:
                    item = dict(r)
                    if "created_at" in item and item["created_at"] is not None:
                        item["created_at"] = str(item["created_at"])
                    formatted_rows.append(item)
                history_table.rows = formatted_rows
                history_table.update()
            except Exception as e:
                ui.notify(f"History load error: {e}", type="negative")

        def trigger_tab_anim(active_panel):
            for panel in (pred_panel, sim_panel, hist_panel):
                panel.visible = panel is active_panel
            active_panel.classes(remove="tab-panel")
            ui.timer(0.01, lambda: active_panel.classes(add="tab-panel"), once=True)

        def apply_ui(status_msg: str | None = None, animate_tab: bool = False):
            d = tr()
            p = pal()
            r_now = pred_holder["data"]
            dark_view.value = state["dark"]
            ui.query("body").style(f"background-color: {p['page_bg']}; color: {p['text_main']};")

            panel_map = {
                "predictor": pred_panel,
                "presets": sim_panel,
                "history": hist_panel,
            }
            target_panel = panel_map.get(state["tab"], pred_panel)
            if animate_tab:
                trigger_tab_anim(target_panel)
            else:
                for key_p, pnl in panel_map.items():
                    pnl.visible = state["tab"] == key_p

            side_box.style(f"background-color: {p['hero_bg']}; border: 1.5px solid {p['hero_border']};")
            hero_box.style(f"background-color: {p['hero_bg']}; border: 1.5px solid {p['hero_border']};")
            for pnl in (pred_panel, sim_panel, hist_panel):
                pnl.style(f"background-color: {p['card_bg']}; border: 1px solid {p['card_border']};")
            strip_box.style(f"background-color: {p['strip_bg']}; border: 1px solid {p['sub_border']};")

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

            c1_card.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
            c2_card.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")
            c3_card.style(f"background-color: {p['hyb_bg']}; border: 1.5px solid {p['hyb_border']};")

            for prow in (p_row_1, p_row_2, p_row_3):
                prow.style(f"background-color: {p['sub_bg']}; border: 1px solid {p['sub_border']};")

            brand_lbl.text = d["brand"]
            brand_lbl.style(f"color: {p['gold']};")
            nav_tag_lbl.text = d["nav_label"]
            nav_tag_lbl.style(f"color: {p['text_sub']};")

            tab_pred_btn.text = d["tab_pred"]
            tab_sim_btn.text = d["tab_sim"]
            tab_hist_btn.text = d["tab_hist"]

            for btn_c, key_c in (
                (tab_pred_btn, "predictor"),
                (tab_sim_btn, "presets"),
                (tab_hist_btn, "history"),
            ):
                is_act = state["tab"] == key_c
                bg_c = p["active_bg"] if is_act else p["nav_bg"]
                fg_c = "#FFFFFF" if (state["dark"] or is_act) else p["text_main"]
                border_c = p["accent"] if is_act else p["sub_border"]
                btn_c.style(f"background-color: {bg_c} !important; color: {fg_c} !important; border: 1px solid {border_c};")

            toggle_fg = "#FFFFFF" if state["dark"] else p["text_main"]
            mode_btn.text = d["mode_light"] if state["dark"] else d["mode_dark"]
            mode_btn.style(f"background-color: {p['nav_bg']} !important; color: {toggle_fg} !important;")

            lang_btn.text = d["lang_btn"]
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

            total_in.props(f'label="{d["total"]}"')
            days_in.props(f'label="{d["days"]}"')
            fare_in.props(f'label="{d["fare"]}"')
            load_in.props(f'label="{d["load"]}"')
            sav_in.props(f'label="{d["sav"]}"')
            prev_in.props(f'label="{d["prev"]}"')

            predict_btn.text = d["predict_btn"]
            predict_btn.style(f"background-color: {p['cta_bg']} !important; color: {p['cta_fg']} !important;")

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

            sec3_title_lbl.text = d["sec3_title"]
            sec3_title_lbl.style(f"color: {p['text_main']};")
            sec3_note_lbl.text = d["sec3_note"]
            sec3_note_lbl.style(f"color: {p['text_sub']};")

            p1_btn.text = d["p1_btn"]
            p2_btn.text = d["p2_btn"]
            p3_btn.text = d["p3_btn"]
            for p_btn in (p1_btn, p2_btn, p3_btn):
                p_btn.style(f"background-color: {p['active_bg']} !important; color: #FFFFFF !important;")

            p1_desc_lbl.text = d["p1_desc"]
            p2_desc_lbl.text = d["p2_desc"]
            p3_desc_lbl.text = d["p3_desc"]
            for desc_lbl in (p1_desc_lbl, p2_desc_lbl, p3_desc_lbl):
                desc_lbl.style(f"color: {p['text_main']};")

            sec4_title_lbl.text = d["sec4_title"]
            sec4_title_lbl.style(f"color: {p['text_main']};")
            sec4_note_lbl.text = d["sec4_note"]
            sec4_note_lbl.style(f"color: {p['text_sub']};")
            refresh_hist_btn.text = d["refresh_hist_btn"]
            refresh_hist_btn.style(f"background-color: {p['active_bg']} !important; color: #FFFFFF !important;")

        def set_tab(name: str):
            state["tab"] = name
            if name == "history":
                refresh_history_ui()
            apply_ui(animate_tab=True)

        def toggle_lang():
            state["lang"] = "en" if state["lang"] == "tl" else "tl"
            apply_ui()

        def toggle_mode():
            state["dark"] = not state["dark"]
            apply_ui()

        def on_predict():
            d = tr()
            try:
                tot_val = float(total_in.value or 1000.0)
                days_val = int(float(days_in.value or 5))
                fare_val = float(fare_in.value or 0.0)
                load_val = float(load_in.value or 0.0)
                sav_val = float(sav_in.value or 15.0)
                prev_val = float(prev_in.value or 0.0)
                res = compute_single_prediction(tot_val, days_val, fare_val, load_val, sav_val, prev_val)
            except ValueError:
                apply_ui(status_msg=d["status_err"])
                return

            pred_holder["data"] = res
            try:
                save_prediction({
                    "total_budget": tot_val,
                    "days": days_val,
                    "fare": fare_val,
                    "school_load": load_val,
                    "savings_pct": sav_val,
                    "prev_spent": prev_val,
                    "custom_pred": res["custom_pred"],
                    "ml_pred": res["ml_pred"],
                    "hybrid_pred": res["hybrid_pred"],
                })
                refresh_history_ui()
            except Exception as e:
                ui.notify(f"MySQL save warning: {e}", type="warning")

            apply_ui(status_msg=d["status_done"])

        def apply_preset(tot, days, fare, load, sav, prev):
            total_in.value = str(tot)
            days_in.value = str(days)
            fare_in.value = str(fare)
            load_in.value = str(load)
            sav_in.value = str(sav)
            prev_in.value = str(prev)
            state["tab"] = "predictor"
            on_predict()
            trigger_tab_anim(pred_panel)

        apply_ui()
        refresh_history_ui()

    port = int(os.environ.get("PORT", 8555))
ui.run(host="0.0.0.0", port=port, reload=False, show=False)

def main():
    print(f"Dataset rows: {len(DATASET)} | Train: {len(TRAIN_DATA)} | Test: {len(TEST_DATA)}")
    run_nicegui_app()


if __name__ == "__main__":
    main()