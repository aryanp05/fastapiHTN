import os, json, logging
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Dict, List, Any

from dotenv import load_dotenv
load_dotenv()  # load .env before reading env vars

import yfinance as yf
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, JSONResponse

from supabase import create_client, Client

# OpenAI (v1)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # will error at runtime if not installed



# -------- ENV --------
SUPABASE_URL  = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY  = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")  # service role key (server only)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_WORK_AGENTS = int(os.getenv("MAX_WORK_AGENTS", "25"))

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")



sb: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
app = FastAPI(title="Agent Runner (Supabase SDK)", version="0.1.0")

class RunResponse(BaseModel):
    processed: int
    results: List[Dict[str, Any]]

def _now_iso():
    return datetime.now(timezone.utc).isoformat()

def _json_only_chat(client: "OpenAI", prompt: str, context: Dict[str, Any]) -> Dict[str, Any]:
    msgs = [
        {"role": "system", "content":
         ("You are a strict trading planner. "
          "Reply with ONE JSON object only. No markdown/text. "
          "Schema: {\"trades\":[{\"symbol\":\"AAPL\",\"side\":\"BUY\"|\"SELL\",\"qty\":10}]} "
          "Symbols uppercase. qty positive integer. If no trades, return {\"trades\":[]}."
         )},
        {"role": "user", "content": f"AGENT_STRATEGY:\n{prompt}\n\nCONSTRAINTS:\n{json.dumps(context)}"}
    ]
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=msgs,
    )
    return json.loads(resp.choices[0].message.content)

def _fetch_prices(symbols: List[str]) -> Dict[str, Decimal]:
    out: Dict[str, Decimal] = {}
    for s in symbols:
        try:
            t = yf.Ticker(s)
            px = None
            try:
                fi = t.fast_info
                px = fi.get("last_price") or fi.get("last_close") or fi.get("regular_market_price")
            except Exception:
                px = None
            if not px:
                hist = t.history(period="1d")
                if not hist.empty:
                    px = float(hist["Close"].iloc[-1])
            if px and px > 0:
                out[s] = Decimal(str(px))
        except Exception:
            pass
    return out

def _apply_trades(positions: List[Dict[str, Any]],
                  trades: List[Dict[str, Any]],
                  prices: Dict[str, Decimal],
                  cash: Decimal,
                  agent_public_id: str) -> Dict[str, Any]:
    pos_map: Dict[str, Dict[str, Any]] = {
        p["symbol"].upper(): {"qty": int(p["qty"]), "avg_price": Decimal(str(p["avg_price"]))}
        for p in positions
    }
    appended: List[Dict[str, Any]] = []

    for tr in trades:
        sym = str(tr.get("symbol", "")).upper()
        side = str(tr.get("side", "")).upper()
        qty  = int(tr.get("qty", 0) or 0)
        if not sym or side not in ("BUY","SELL") or qty <= 0:
            continue
        price = prices.get(sym)
        if not price or price <= 0:
            continue

        if sym not in pos_map:
            pos_map[sym] = {"qty": 0, "avg_price": Decimal("0")}

        ts = _now_iso()
        if side == "BUY":
            cost = (price * Decimal(qty)).quantize(Decimal("0.0001"))
            if cost > cash:
                max_qty = (cash / price).to_integral_value(rounding=ROUND_DOWN)
                if max_qty <= 0:
                    continue
                qty = int(max_qty)
                cost = (price * Decimal(qty)).quantize(Decimal("0.0001"))
            old_qty = pos_map[sym]["qty"]
            old_avg = pos_map[sym]["avg_price"]
            new_qty = old_qty + qty
            new_avg = ((old_avg * Decimal(old_qty)) + (price * Decimal(qty))) / Decimal(new_qty) if new_qty > 0 else Decimal("0")
            pos_map[sym]["qty"] = new_qty
            pos_map[sym]["avg_price"] = new_avg.quantize(Decimal("0.0001"))
            cash -= cost

        else:  # SELL
            hold = pos_map[sym]["qty"]
            if hold <= 0:
                continue
            sell_qty = min(hold, qty)
            proceeds = (price * Decimal(sell_qty)).quantize(Decimal("0.0001"))
            pos_map[sym]["qty"] = hold - sell_qty
            cash += proceeds

        appended.append({
            "symbol": sym, "side": side, "qty": qty, "price": str(price),
            "date": ts, "agent_id": agent_public_id
        })

    new_positions = [
        {"symbol": k, "qty": v["qty"], "avg_price": str(v["avg_price"])}
        for k, v in pos_map.items() if v["qty"] > 0
    ]
    mv = Decimal("0")
    for p in new_positions:
        px = prices.get(p["symbol"].upper())
        if px:
            mv += (Decimal(p["qty"]) * px)
    new_cash = cash.quantize(Decimal("0.01"))
    new_balance = (new_cash + mv).quantize(Decimal("0.01"))

    return {
        "positions": new_positions,
        "trades_append": appended,
        "cash": new_cash,
        "balance": new_balance
    }

def run_due_agents() -> Dict[str, Any]:
    # 1) Claim & bump due agents (atomic, via RPC)
    claim = sb.rpc("claim_due_agents", {"p_limit": MAX_WORK_AGENTS}).execute()
    agents = claim.data or []
    if not agents:
        return {"processed": 0, "results": []}

    # 2) Fetch owner user states
    owner_ids = sorted({a["owner_user_id"] for a in agents})
    users_resp = sb.table("users").select(
        "id,email,username,positions,trades,cash,balance"
    ).in_("id", owner_ids).execute()
    users = {u["id"]: u for u in (users_resp.data or [])}

    client = OpenAI(api_key=OPENAI_API_KEY) if OpenAI else None
    if client is None:
        raise RuntimeError("openai package not installed")

    results = []
    for a in agents:
        user = users.get(a["owner_user_id"])
        if not user:
            results.append({"agent_id": a["id"], "error": "owner user not found"})
            continue

        positions = user.get("positions") or []
        trades_hist = user.get("trades") or []
        cash = Decimal(str(user.get("cash", "0")))
        balance = Decimal(str(user.get("balance", "0")))

        # 3) LLM: plan trades as JSON
        ctx = {
            "type_of_equity_to_trade": a["type_of_equity_to_trade"],
            "positions": positions,
            "cash": str(cash),
            "max_trades": 5
        }
        try:
            llm = _json_only_chat(client, a["general_prompt"], ctx)
            planned = llm.get("trades", [])
            norm = []
            for t in planned:
                sym = str(t.get("symbol","")).upper().strip()
                side = str(t.get("side","")).upper().strip()
                qty  = int(t.get("qty", 0) or 0)
                if sym and side in ("BUY","SELL") and qty > 0:
                    norm.append({"symbol": sym, "side": side, "qty": qty})
        except Exception as e:
            results.append({"agent_id": a["id"], "error": f"LLM error: {e}"})
            continue

        if not norm:
            results.append({"agent_id": a["id"], "trades": []})
            continue

        # 4) Prices
        symbols = sorted({t["symbol"] for t in norm} | {p["symbol"].upper() for p in positions})
        prices = _fetch_prices(symbols)

        # 5) Apply and persist user portfolio
        applied = _apply_trades(positions, norm, prices, cash, a["agent_id"])
        new_trades_hist = (trades_hist or []) + applied["trades_append"]
        if len(new_trades_hist) > 2000:
            new_trades_hist = new_trades_hist[-2000:]

        sb.table("users").update({
            "positions": applied["positions"],
            "trades": new_trades_hist,
            "cash": str(applied["cash"]),
            "balance": str(applied["balance"]),
            "updated_at": _now_iso()
        }).eq("id", user["id"]).execute()

        results.append({
            "agent_id": a["id"],
            "agent_public_id": a["agent_id"],
            "planned_trades": norm,
            "applied_trades": applied["trades_append"],
            "cash": str(applied["cash"]),
            "balance": str(applied["balance"]),
            "next_run_time": a["next_run_time"]
        })

    return {"processed": len(results), "results": results}

# ---------- PAGES & DEBUG ----------

@app.get("/", response_class=HTMLResponse)
def index():
    """Webpage that lists all agent_ids. Falls back to RPC if RLS/keys hide rows."""
    try:
        # Try direct select (works if using service role or permissive RLS)
        res = sb.table("agents").select("agent_id").order("agent_id").execute()
        ids = [row["agent_id"] for row in (res.data or [])]

        # Fallback: use SECURITY DEFINER RPC if present
        if not ids:
            try:
                rpc = sb.rpc("list_agent_ids").execute()  # create this RPC in SQL if you want
                ids = rpc.data or []
            except Exception:
                pass

        items = "\n".join(f"<li><code>{aid}</code></li>" for aid in ids) or "<li><em>No agents yet</em></li>"
        html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Agents</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body{{font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem;}}
    h1{{font-size:1.4rem; margin-bottom: .5rem;}}
    ul{{line-height:1.8; padding-left:1.25rem;}}
    code{{background:#f6f8fa; padding:.1rem .3rem; border-radius:4px}}
    .meta{{color:#666; margin-top:1rem}}
  </style>
</head>
<body>
  <h1>Agents</h1>
  <div>Total: {len(ids)}</div>
  <ul>{items}</ul>
  <div class="meta">Updated: {datetime.utcnow().isoformat()}Z</div>
</body>
</html>"""
        return HTMLResponse(content=html, status_code=200)
    except Exception as e:
        return HTMLResponse(f"<pre>Error: {e}</pre>", status_code=500)

@app.get("/agents.json")
def agents_json():
    """JSON list of agent_ids (useful for programmatic checks)."""
    try:
        res = sb.table("agents").select("agent_id").order("agent_id").execute()
        ids = [row["agent_id"] for row in (res.data or [])]
        if not ids:
            try:
                rpc = sb.rpc("list_agent_ids").execute()
                ids = rpc.data or []
            except Exception:
                pass
        return JSONResponse({"count": len(ids), "agent_ids": ids})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/debug/whoami")
def debug_whoami():
    """Shows the JWT claims Supabase sees (should contain role=service_role)."""
    try:
        r = sb.rpc("whoami").execute()
        return JSONResponse(r.data or {})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/debug/env")
def debug_env():
    """Mask and show which project/key you're using."""
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    masked = (key[:6] + "…" + key[-4:]) if key else ""
    return {
        "SUPABASE_URL": os.getenv("SUPABASE_URL", ""),
        "SERVICE_ROLE_KEY_HINT": masked
    }

# ---------- HEALTH & RUN ----------

@app.get("/health")
def health():
    return {"ok": True, "time": _now_iso()}

@app.post("/run", response_model=RunResponse)
def run():
    out = run_due_agents()
    return RunResponse(processed=out.get("processed", 0), results=out.get("results", []))

# Optional: naive hourly loop (use an external scheduler in serverless)
if os.getenv("ENABLE_SCHEDULER", "false").lower() == "true":
    from threading import Timer
    def loop():
        try:
            logging.info("scheduled /run")
            run_due_agents()
        except Exception:
            logging.exception("scheduled run failed")
        Timer(3600, loop).start()
    Timer(5, loop).start()


# --- paste below your other imports in app/main.py ---
import re
from fastapi.responses import JSONResponse

def _project_ref(url: str) -> str | None:
    m = re.search(r"https?://([^.]+)\.supabase\.co", url or "")
    return m.group(1) if m else None

@app.get("/debug/check")
def debug_check():
    """
    Connectivity + basic data sanity:
    - shows SUPABASE_URL project ref (masking the key)
    - tries a SELECT on agents and users
    - returns counts + small samples or errors
    """
    info = {
        "supabase_url": os.getenv("SUPABASE_URL", ""),
        "project_ref": _project_ref(os.getenv("SUPABASE_URL", "")),
        "service_role_key_hint": (os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")[:6] + "…" +
                                  os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")[-4:]) if os.getenv("SUPABASE_SERVICE_ROLE_KEY") else "",
    }

    # Try reading agents (limit 5) and include exact count if available
    try:
        res_agents = sb.table("agents").select("agent_id", count="exact").order("agent_id").limit(5).execute()
        info["agents_count"] = getattr(res_agents, "count", None) or len(res_agents.data or [])
        info["agents_sample"] = res_agents.data or []
    except Exception as e:
        info["agents_error"] = str(e)

    # Try reading users (limit 5)
    try:
        res_users = sb.table("users").select("id,email,username", count="exact").order("created_at", desc=True).limit(5).execute()
        info["users_count"] = getattr(res_users, "count", None) or len(res_users.data or [])
        info["users_sample"] = res_users.data or []
    except Exception as e:
        info["users_error"] = str(e)

    return JSONResponse(info)


@app.get("/debug/whoami")
def debug_whoami():
    """
    If you've created the SQL helper:
      create or replace function public.whoami()
      returns json language sql stable as $$
        select coalesce(current_setting('request.jwt.claims', true), '{}')::json;
      $$;
    This will show the auth role (expect 'service_role').
    """
    try:
        r = sb.rpc("whoami").execute()
        return JSONResponse(r.data or {})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/debug/agents-raw")
def debug_agents_raw(limit: int = 25):
    """
    Dumps raw rows from agents to prove visibility (service role should bypass RLS).
    """
    try:
        res = sb.table("agents").select("*", count="exact").order("created_at").limit(limit).execute()
        return JSONResponse({
            "count": getattr(res, "count", None) or len(res.data or []),
            "data": res.data or []
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
