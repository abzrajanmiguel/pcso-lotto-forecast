"""One-command daily automation: fetch latest PCSO draws, score past picks, forecast all 9 games, build mobile dashboard & push alert."""

from __future__ import annotations

import html as html_lib
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from data_loader import GAMES, load_all_games
from backtest import run_game_experiment
from digit_pipeline import DIGIT_GAMES, load_all_digit_games, run_digit_experiment

PHT = timezone(timedelta(hours=8))
RAW_BASE = "https://raw.githubusercontent.com/kimken147/pcso-results-data/main/data/results"
DEFAULT_GSHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "161XMZGttYEQHct0xMgyt4hW5f7Te7s2DFw4rA0y7YUk/edit?usp=drivesdk"
)
JSON_FILES = [
    "6-58.json", "6-55.json", "6-49.json", "6-45.json", "6-42.json",
    "6d.json", "4d.json", "swertres.json", "ez2.json",
]

# Day-of-week schedule (0=Mon .. 6=Sun)
SCHEDULE_DOW = {
    "6-58": {1, 4, 6},  # Tue, Fri, Sun
    "6-55": {0, 2, 5},  # Mon, Wed, Sat
    "6-49": {1, 3, 6},  # Tue, Thu, Sun
    "6-45": {0, 2, 4},  # Mon, Wed, Fri
    "6-42": {1, 3, 5},  # Tue, Thu, Sat
    "6d":   {1, 3, 5},  # Tue, Thu, Sat
    "4d":   {0, 2, 4},  # Mon, Wed, Fri
    "3d":   {0, 1, 2, 3, 4, 5, 6},
    "2d":   {0, 1, 2, 3, 4, 5, 6},
}


def refresh_remote_feeds(data_dir: Path) -> List[str]:
    updated = []
    for fname in JSON_FILES:
        url = f"{RAW_BASE}/{fname}"
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                raw = resp.read()
            json.loads(raw.decode("utf-8"))
            (data_dir / fname).write_bytes(raw)
            updated.append(fname)
        except Exception as exc:
            print(f"[warn] Could not refresh {fname}: {exc}")
    return updated


def next_draw_date(code: str, from_date: pd.Timestamp) -> pd.Timestamp:
    d = from_date
    for _ in range(8):
        if d.dayofweek in SCHEDULE_DOW[code]:
            return d
        d += pd.Timedelta(days=1)
    return from_date


def score_ledger(
    ledger: List[Dict[str, Any]],
    jackpot_dfs: Dict[str, pd.DataFrame],
    digit_dfs: Dict[str, pd.DataFrame],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Score any unscored ledger entries whose official draw date is now available."""
    newly_scored: List[Dict[str, Any]] = []
    for entry in ledger:
        if entry.get("scored"):
            continue
        code = entry["code"]
        target_date = entry["draw_date"]
        if code in jackpot_dfs:
            df = jackpot_dfs[code]
            match = df[df["draw_date"] == pd.Timestamp(target_date)]
            if not match.empty:
                row = match.iloc[-1]
                actual = [int(row[f"b{i}"]) for i in range(1, 7)]
                pick = entry["ensemble_pick"]
                hits = sorted(set(actual).intersection(pick))
                actual_str = "-".join(f"{x:02d}" for x in actual)
                entry["actual"] = f"{actual_str} ({len(hits)}/6)"
                entry["hits"] = len(hits)
                entry["matched"] = hits
                entry["won_prize"] = len(hits) >= 3
                entry["scored"] = True
                newly_scored.append(entry)
        elif code in digit_dfs:
            df = digit_dfs[code]
            slot_map = {"2:00 PM": "14:00", "5:00 PM": "17:00", "9:00 PM": "21:00"}
            t_str = slot_map.get(entry.get("slot", "9:00 PM"), "21:00")
            match = df[(df["draw_date"] == pd.Timestamp(target_date)) & (df["draw_time"] == t_str)]
            if not match.empty:
                row = match.iloc[-1]
                spec = DIGIT_GAMES[code]
                fmt = "%02d" if spec.max_val > 9 else "%d"
                actual_nums = [int(row[f"d{i}"]) for i in range(1, spec.n_pos + 1)]
                actual_str = "-".join(fmt % x for x in actual_nums)
                pick_nums = entry["ensemble_pick"]
                exact = actual_nums == pick_nums
                rambol = sorted(actual_nums) == sorted(pick_nums)
                tag = "EXACT" if exact else ("RAMBOL" if rambol else "0")
                entry["actual"] = f"{actual_str} ({tag})"
                entry["exact_win"] = exact
                entry["rambolito_win"] = rambol
                entry["won_prize"] = exact or (code in {"2d", "3d"} and rambol)
                entry["scored"] = True
                newly_scored.append(entry)
    return ledger, newly_scored


def render_mobile_html(digest_data: Dict[str, Any], out_html: Path) -> None:
    """Write a clean, installable mobile-first HTML dashboard for GitHub Pages."""
    esc = html_lib.escape
    gsheet_url = os.environ.get("GSHEET_URL", "").strip() or DEFAULT_GSHEET_URL

    cards_html = []
    for item in digest_data["upcoming"]:
        cat = "jackpot" if item["code"].startswith("6-") else "digit"
        cards_html.append(
            f"<div class='card' data-cat='{cat}'>"
            f"<div class='row-top'><span class='tag'>{esc(str(item['draw_date']))} · {esc(str(item['slot']))}</span>"
            f"<span class='pill {cat}'>{'JACKPOT' if cat == 'jackpot' else 'DIGIT'}</span></div>"
            f"<h3>{esc(str(item['name']))}</h3>"
            f"<div class='pick'>{esc(str(item['pick_display']))}</div>"
            f"<div class='sub'>{esc(str(item['extra']))}</div></div>"
        )

    scored = digest_data["recent_scored"]
    slot_rank = {"2:00 PM": 0, "5:00 PM": 1, "9:00 PM": 2}
    hit_entries = sorted(
        [e for e in scored if e.get("won_prize")],
        key=lambda e: (e.get("draw_date", ""), slot_rank.get(e.get("slot", "9:00 PM"), 2)),
        reverse=True,
    )
    wins = len(hit_entries)

    recent_rows = []
    for item in scored[-15:][::-1]:
        badge = "WIN" if item.get("won_prize") else "MISS"
        cls = "win" if item.get("won_prize") else "miss"
        recent_rows.append(
            f"<tr><td>{esc(str(item['draw_date']))}<br><span class='muted'>{esc(str(item.get('slot', '9:00 PM')))}</span></td>"
            f"<td>{esc(str(item['name']))}</td>"
            f"<td><code>{esc(str(item['pick_display']))}</code></td>"
            f"<td><code>{esc(str(item.get('actual', '')))}</code></td>"
            f"<td><span class='badge {cls}'>{badge}</span></td></tr>"
        )

    hit_rows = []
    for item in hit_entries:
        matched = item.get("matched")
        if matched:
            match_label = "-".join(f"{int(x):02d}" for x in matched)
        elif item.get("exact_win"):
            match_label = "EXACT"
        elif item.get("rambolito_win"):
            match_label = "RAMBOL"
        else:
            match_label = "WIN"
        hit_rows.append(
            f"<tr><td>{esc(str(item['draw_date']))}<br><span class='muted'>{esc(str(item.get('slot', '9:00 PM')))}</span></td>"
            f"<td>{esc(str(item['name']))}</td>"
            f"<td><code>{esc(str(item['pick_display']))}</code></td>"
            f"<td><code>{esc(str(item.get('actual', '')))}</code></td>"
            f"<td><span class='badge win'>{esc(match_label)}</span></td></tr>"
        )

    hits_summary = f"{wins} prize hit{'s' if wins != 1 else ''} out of {len(scored)} live draws scored"
    hits_table_body = (
        "".join(hit_rows)
        or '<tr><td colspan="5" class="empty-state">No prize hits recorded yet.</td></tr>'
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="theme-color" content="#0f172a" />
<title>PCSO Lotto ML &amp; Time-Series Tracker</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --gold:#fde047; --green:#22c55e; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:16px 14px 40px; }}
  .wrap {{ max-width:720px; margin:0 auto; }}
  h1 {{ font-size:1.35rem; margin:0 0 4px; letter-spacing:-0.01em; }}
  .meta {{ color:var(--muted); font-size:0.82rem; margin-bottom:14px; }}
  .stats {{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-bottom:14px; }}
  .stat {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; text-align:center; }}
  .stat .num {{ font-size:1.15rem; font-weight:700; color:var(--accent); }}
  .stat .lbl {{ font-size:0.72rem; color:var(--muted); margin-top:2px; }}
  .stat-btn {{ font:inherit; color:inherit; cursor:pointer; width:100%; transition:border-color 0.15s ease, transform 0.12s ease, background-color 0.15s ease; border-color:#16a34a66; }}
  .stat-btn .num {{ color:var(--green); }}
  .stat-btn .lbl {{ color:#cbd5e1; }}
  .stat-btn .hint {{ color:var(--green); font-size:0.7rem; }}
  .stat-btn:hover {{ border-color:var(--green); background:#233247; }}
  .stat-btn:active {{ transform:scale(0.98); }}
  .stat-btn:focus-visible {{ outline:2px solid var(--green); outline-offset:2px; }}
  .tabs {{ display:flex; gap:8px; margin-bottom:14px; }}
  .tab {{ flex:1; background:var(--card); color:var(--muted); border:1px solid var(--border); border-radius:999px; padding:8px 10px; font-size:0.82rem; font-weight:600; cursor:pointer; }}
  .tab.active {{ background:var(--accent); color:#0f172a; border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:1fr; gap:10px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card.hidden {{ display:none; }}
  .row-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
  .tag {{ font-size:0.74rem; color:var(--accent); font-weight:600; text-transform:uppercase; letter-spacing:0.04em; }}
  .pill {{ font-size:0.65rem; font-weight:700; padding:2px 7px; border-radius:999px; }}
  .pill.jackpot {{ background:#7c3aed33; color:#c4b5fd; border:1px solid #7c3aed66; }}
  .pill.digit {{ background:#0ea5e933; color:#7dd3fc; border:1px solid #0ea5e966; }}
  .card h3 {{ margin:5px 0 8px; font-size:1.05rem; }}
  .pick {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:1.3rem; font-weight:800; color:var(--gold); letter-spacing:0.06em; }}
  .sub {{ font-size:0.79rem; color:#cbd5e1; margin-top:6px; line-height:1.4; }}
  h2 {{ font-size:1.02rem; margin:22px 0 8px; }}
  .table-wrap {{ overflow-x:auto; border-radius:10px; border:1px solid var(--border); }}
  table {{ width:100%; border-collapse:collapse; font-size:0.8rem; background:var(--card); }}
  th, td {{ padding:8px; text-align:left; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:0.78rem; }}
  .muted {{ color:var(--muted); font-size:0.72rem; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-weight:700; font-size:0.7rem; white-space:nowrap; }}
  .win {{ background:#16a34a; color:#fff; }}
  .miss {{ background:#475569; color:#e2e8f0; }}
  details {{ margin-top:18px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; }}
  summary {{ font-weight:600; font-size:0.9rem; cursor:pointer; color:var(--accent); }}
  details img {{ width:100%; border-radius:8px; margin-top:10px; background:#fff; }}
  .note {{ margin-top:16px; font-size:0.76rem; color:var(--muted); line-height:1.45; }}
  .footer-actions {{ margin-top:18px; display:flex; justify-content:center; }}
  .sheet-btn {{ display:inline-flex; align-items:center; justify-content:center; gap:8px; width:100%; background:#16a34a1f; color:#86efac; border:1px solid #22c55e80; border-radius:12px; padding:12px 16px; font-size:0.88rem; font-weight:600; text-decoration:none; transition:background-color 0.15s ease, border-color 0.15s ease, transform 0.12s ease; }}
  .sheet-btn:hover {{ background:#16a34a33; border-color:var(--green); color:#dcfce7; }}
  .sheet-btn:active {{ transform:scale(0.99); }}
  .sheet-btn:focus-visible {{ outline:2px solid var(--green); outline-offset:2px; }}
  .sheet-btn svg {{ width:18px; height:18px; flex-shrink:0; }}
  dialog {{ width:min(680px, calc(100vw - 24px)); max-height:min(82vh, 640px); padding:0; border:1px solid var(--border); border-radius:14px; background:var(--bg); color:var(--text); box-shadow:0 20px 50px rgba(0, 0, 0, 0.55); }}
  dialog[open] {{ display:flex; flex-direction:column; }}
  dialog:modal {{ overscroll-behavior:contain; }}
  dialog::backdrop {{ background:rgba(2, 6, 23, 0.72); backdrop-filter:blur(4px); overflow:hidden; overscroll-behavior:contain; }}
  .dialog-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; padding:14px 16px 10px; border-bottom:1px solid var(--border); background:var(--card); }}
  .dialog-head h1 {{ font-size:1.05rem; margin:0; }}
  .dialog-sub {{ font-size:0.76rem; color:var(--muted); margin-top:3px; }}
  .dialog-close {{ background:transparent; color:var(--muted); border:1px solid var(--border); border-radius:8px; width:32px; height:32px; font-size:1.15rem; line-height:1; cursor:pointer; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0; }}
  .dialog-close:hover {{ color:var(--text); border-color:var(--accent); }}
  .dialog-close:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
  .dialog-body {{ padding:12px 16px 16px; overflow-y:auto; }}
  .empty-state {{ text-align:center; color:var(--muted); padding:20px 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>PCSO Lotto ML &amp; Time-Series Tracker</h1>
  <div class="meta">Updated {esc(str(digest_data['generated_at']))} PHT · All 9 Official PCSO Games</div>
  <div class="stats">
    <div class="stat"><div class="num">9</div><div class="lbl">Games Modeled</div></div>
    <div class="stat"><div class="num">{len(scored)}</div><div class="lbl">Live Draws Scored</div></div>
    <button type="button" class="stat stat-btn" id="prize-hits-btn" aria-haspopup="dialog" aria-controls="hits-dialog">
      <div class="num">{wins}</div>
      <div class="lbl">Prize Hits <span class="hint" aria-hidden="true">&#9656;</span></div>
    </button>
  </div>
  <div class="tabs">
    <button class="tab active" onclick="filterCat('all', this)">All ({len(digest_data['upcoming'])})</button>
    <button class="tab" onclick="filterCat('jackpot', this)">Jackpot 6/N</button>
    <button class="tab" onclick="filterCat('digit', this)">2D / 3D / 4D / 6D</button>
  </div>
  <div class="grid">{''.join(cards_html)}</div>
  <h2>Live Win / Loss Ledger</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Date</th><th>Game</th><th>Pick</th><th>Actual</th><th>Result</th></tr></thead>
      <tbody>{''.join(recent_rows) or '<tr><td colspan="5">No scored live draws yet.</td></tr>'}</tbody>
    </table>
  </div>
  <details>
    <summary>View Walk-Forward Backtest &amp; Randomness Audit Charts</summary>
    <img src="backtest_comparison.png" alt="Walk-forward backtest comparison" loading="lazy" />
    <img src="randomness_and_frequencies.png" alt="Randomness audit and ball frequencies" loading="lazy" />
    <img src="arima_sum_658.png" alt="ARIMA 6/58 draw sum forecast" loading="lazy" />
  </details>
  <div class="note">Statistical &amp; ML benchmark only. Walk-forward validation confirms PCSO draws behave like a memoryless random process—every combination has identical true mathematical odds.</div>
  <div class="footer-actions">
    <a class="sheet-btn" href="{esc(gsheet_url, quote=True)}" target="_blank" rel="noopener noreferrer">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <rect x="3" y="3" width="18" height="18" rx="2"></rect>
        <path d="M3 9h18M3 15h18M9 3v18"></path>
      </svg>
      <span>Open Time-Series Google Sheet</span>
      <span aria-hidden="true">&#8599;</span>
    </a>
  </div>
</div>

<dialog id="hits-dialog" closedby="any" aria-labelledby="hits-dialog-title">
  <div class="dialog-head">
    <div>
      <h1 id="hits-dialog-title">Prize Hits History ({wins})</h1>
      <div class="dialog-sub">{esc(hits_summary)}</div>
    </div>
    <form method="dialog">
      <button type="submit" class="dialog-close" aria-label="Close prize hits history" autofocus>&times;</button>
    </form>
  </div>
  <div class="dialog-body">
    <div class="table-wrap">
      <table>
        <thead><tr><th>Date</th><th>Game</th><th>Pick</th><th>Actual</th><th>Hit</th></tr></thead>
        <tbody>{hits_table_body}</tbody>
      </table>
    </div>
  </div>
</dialog>

<script>
function filterCat(cat, btn) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    c.classList.toggle('hidden', cat !== 'all' && c.dataset.cat !== cat);
  }});
}}

const hitsBtn = document.getElementById('prize-hits-btn');
const hitsDialog = document.getElementById('hits-dialog');
if (hitsBtn && hitsDialog) {{
  hitsBtn.addEventListener('click', () => hitsDialog.showModal());
  hitsDialog.addEventListener('close', () => {{ hitsDialog.returnValue = ''; }});
  if (!('closedBy' in HTMLDialogElement.prototype)) {{
    const outside = (e, dialog) => {{
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    }};
    let pressedOutside = false;
    hitsDialog.addEventListener('pointerdown', (e) => {{ pressedOutside = outside(e, hitsDialog); }});
    hitsDialog.addEventListener('pointerup', (e) => {{ if (pressedOutside && outside(e, hitsDialog)) hitsDialog.close(); }});
  }}
}}
</script>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")


def send_phone_push(title: str, body: str) -> None:
    """Optional zero-cost mobile push via ntfy.sh or Telegram Bot."""
    ntfy_topic = os.environ.get("NTFY_TOPIC", "").strip()
    if ntfy_topic:
        req = urllib.request.Request(
            f"https://ntfy.sh/{ntfy_topic}",
            data=body.encode("utf-8"),
            headers={"Title": title, "Priority": "default"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
        print(f"Sent ntfy.sh notification to topic '{ntfy_topic}'")

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        payload = json.dumps({"chat_id": tg_chat, "text": f"{title}\n\n{body}"}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
        print("Sent Telegram notification")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if os.environ.get("SKIP_FETCH", "0") != "1":
        refresh_remote_feeds(data_dir)

    jackpot_dfs = load_all_games(data_dir)
    digit_dfs = load_all_digit_games(data_dir)

    now_pht = datetime.now(PHT)
    target_day = pd.Timestamp((now_pht + timedelta(days=1 if now_pht.hour >= 21 else 0)).date())

    ledger_path = out_dir / "forecast_ledger.json"
    ledger: List[Dict[str, Any]] = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    ledger, newly_scored = score_ledger(ledger, jackpot_dfs, digit_dfs)

    upcoming = []
    exp_path = out_dir / "experiment_results.json"
    all_jp = json.loads(exp_path.read_text()) if exp_path.exists() else {}
    for code in ["6-58", "6-55", "6-49", "6-45", "6-42"]:
        nd = next_draw_date(code, target_day)
        res = run_game_experiment(code, jackpot_dfs[code], test_draws=100, retrain_every=25)
        all_jp[code] = res
        pick = res["next_picks"]["Ensemble_ML_TS"]
        pick_disp = "-".join(f"{x:02d}" for x in pick)
        anti_disp = "-".join(f"{x:02d}" for x in res["contrarian_pick"])
        upcoming.append({
            "code": code,
            "name": GAMES[code].name,
            "draw_date": str(nd.date()),
            "slot": "9:00 PM",
            "pick_display": pick_disp,
            "extra": f"Anti-Popular (>31): {anti_disp}",
        })
        key = (code, str(nd.date()), "9:00 PM")
        if not any((e["code"], e["draw_date"], e.get("slot", "9:00 PM")) == key for e in ledger):
            ledger.append({
                "code": code, "name": GAMES[code].name, "draw_date": str(nd.date()),
                "slot": "9:00 PM", "ensemble_pick": pick, "pick_display": pick_disp, "scored": False,
            })
    exp_path.write_text(json.dumps(all_jp, indent=2), encoding="utf-8")

    dig_path = out_dir / "digit_results.json"
    all_dig = {}
    for code in ["3d", "2d", "4d", "6d"]:
        nd = next_draw_date(code, target_day)
        slots = [(nd, 0), (nd, 1), (nd, 2)] if code in {"3d", "2d"} else [(nd, 2)]
        res = run_digit_experiment(code, digit_dfs[code], slots, test_draws=120, retrain_every=40)
        all_dig[code] = res
        for fc in res["forecasts"]:
            top1 = fc["ensemble_top3"][0]
            top3_str = " | ".join(c["combo"] for c in fc["ensemble_top3"])
            upcoming.append({
                "code": code,
                "name": DIGIT_GAMES[code].name,
                "draw_date": fc["date"],
                "slot": fc["slot"],
                "pick_display": top1["combo"],
                "extra": f"Top-3 Ensemble: {top3_str}",
            })
            key = (code, fc["date"], fc["slot"])
            if not any((e["code"], e["draw_date"], e.get("slot")) == key for e in ledger):
                ledger.append({
                    "code": code, "name": DIGIT_GAMES[code].name, "draw_date": fc["date"],
                    "slot": fc["slot"], "ensemble_pick": top1["numbers"], "pick_display": top1["combo"], "scored": False,
                })
    dig_path.write_text(json.dumps(all_dig, indent=2), encoding="utf-8")
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    # Sort upcoming chronologically so today's/tomorrow's draws appear at the top
    upcoming.sort(key=lambda u: (u["draw_date"], u["slot"], u["code"]))

    digest = {
        "generated_at": now_pht.strftime("%Y-%m-%d %H:%M"),
        "upcoming": upcoming,
        "recent_scored": [e for e in ledger if e.get("scored")],
    }
    render_mobile_html(digest, out_dir / "index.html")

    # Plaintext mobile push summary
    push_lines = []
    if newly_scored:
        push_lines.append("SCORED RESULTS:")
        for s in newly_scored:
            status = "WIN!" if s.get("won_prize") else "Miss"
            push_lines.append(f"- {s['name']} ({s['draw_date']}): {status} | {s.get('actual', '')}")
        push_lines.append("")
    push_lines.append(f"NEXT DRAWS ({target_day.date()}):")
    for u in upcoming:
        if u["draw_date"] <= str((target_day + pd.Timedelta(days=1)).date()):
            push_lines.append(f"- {u['draw_date']} {u['slot']} {u['name']}: {u['pick_display']}")

    digest_md = f"# PCSO Daily Forecast ({digest['generated_at']} PHT)\n\n" + "\n".join(push_lines) + "\n"
    (out_dir / "daily_digest.md").write_text(digest_md, encoding="utf-8")

    # Export flat CSVs for live Google Sheets IMPORTDATA() sync
    pd.DataFrame(upcoming).to_csv(out_dir / "upcoming_forecasts.csv", index=False)
    ledger_rows = [
        {
            "draw_date": e.get("draw_date", ""),
            "slot": e.get("slot", "9:00 PM"),
            "code": e.get("code", ""),
            "game": e.get("name", ""),
            "ensemble_pick": e.get("pick_display", ""),
            "actual_result": e.get("actual", "Pending"),
            "status": ("WIN" if e.get("won_prize") else "MISS") if e.get("scored") else "PENDING",
        }
        for e in ledger[::-1]
    ]
    pd.DataFrame(ledger_rows).to_csv(out_dir / "forecast_ledger.csv", index=False)

    send_phone_push(f"PCSO Lotto Update ({target_day.date()})", "\n".join(push_lines))
    print("Daily runner complete. Dashboard written to", out_dir / "index.html")


if __name__ == "__main__":
    main()
