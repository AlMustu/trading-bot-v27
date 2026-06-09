import os, time, requests, pandas as pd, numpy as np, math
from datetime import datetime
from dotenv import load_dotenv
from binance.client import Client
from binance.exceptions import BinanceAPIException

# ==========================================
# 1. SETUP & TOGGLES
# ==========================================
load_dotenv()

client = Client(os.getenv('BINANCE_KEY'), os.getenv('BINANCE_SECRET'), requests_params={'timeout': 10})
client.FUTURES_URL = 'https://testnet.binancefuture.com/fapi'

RISK_PER_TRADE_PCT = 0.02      
ATR_TRAILING_MULTIPLIER = 2.5  
WALL_STRENGTH_RATIO = 3.0      

SYMBOLS = [
    'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 
    'ADAUSDT', 'AVAXUSDT', 'DOTUSDT', 'TRXUSDT', 'BCHUSDT', 
    'LTCUSDT', 'NEARUSDT', 'ATOMUSDT', 'FTMUSDT', 'SUIUSDT',
    'LINKUSDT', 'UNIUSDT', 'ICPUSDT', 'INJUSDT', 'FILUSDT', 
    'AAVEUSDT', 'APTUSDT', 'ARBUSDT', 'OPUSDT', 'SEIUSDT',
    'FETUSDT', 'RENDERUSDT', 'TAOUSDT', 'GRTUSDT',
    'DOGEUSDT', 'SHIBUSDT', 'PEPEUSDT', 'WIFUSDT', 'BONKUSDT'
]

LEVERAGE = 10 
MAX_CONCURRENT_TRADES = 10 
HEARTBEAT_INTERVAL_HOURS = 1  

bot_start_time = time.time()
last_heartbeat_time = time.time()

filters = {}
active_trades = {} 

# ==========================================
# 2. UTILS & TIME SYNC ENGINE
# ==========================================
def sync_binance_time():
    try:
        server_time = client.get_server_time()['serverTime']
        local_time = int(time.time() * 1000)
        client.timestamp_offset = server_time - local_time
        print(f"⏰ Chronos Sync complete. Network drift calculated at: {client.timestamp_offset}ms")
    except Exception as e:
        print(f"⚠️ Chronos Sync failed to fetch server time: {e}")

def get_exchange_rules():
    try:
        info = client.futures_exchange_info()
        for s in info['symbols']:
            sym = s['symbol']
            if sym in SYMBOLS:
                try:
                    filters[sym] = {
                        'tickSize': float([f['tickSize'] for f in s['filters'] if f['filterType'] == 'PRICE_FILTER'][0]),
                        'stepSize': float([f['stepSize'] for f in s['filters'] if f['filterType'] == 'LOT_SIZE'][0]),
                        'pricePrec': int(s['pricePrecision']),
                        'qtyPrec': int(s['quantityPrecision'])
                    }
                except Exception as sym_err: pass
        print(f"✅ Rules engine loaded successfully for {len(filters)}/{len(SYMBOLS)} symbols.")
    except Exception as e:
        print(f"🚨 Critical failure fetching master exchange info: {e}")

def clean_val(symbol, val, mode='price'):
    rule = filters.get(symbol)
    if not rule: return f"{val:.2f}"
    step = rule['tickSize'] if mode == 'price' else rule['stepSize']
    prec = rule['pricePrec'] if mode == 'price' else rule['qtyPrec']
    epsilon = 1e-10
    cleaned = math.floor((float(val) + epsilon) / step) * step
    return f"{cleaned:.{prec}f}"

def tg_send(message):
    try:
        requests.post(f"https://api.telegram.org/bot{os.getenv('TELEGRAM_TOKEN')}/sendMessage", 
                      data={'chat_id': os.getenv('TELEGRAM_CHAT_ID'), 'text': message, 'parse_mode': 'HTML'})
    except: pass

def check_walls(symbol, side):
    try:
        depth = client.futures_order_book(symbol=symbol, limit=20)
        bids = sum([float(i[1]) for i in depth['bids']])
        asks = sum([float(i[1]) for i in depth['asks']])
        if side == "BUY" and asks > (bids * WALL_STRENGTH_RATIO): return False, "Blocked by Sell Wall"
        if side == "SELL" and bids > (asks * WALL_STRENGTH_RATIO): return False, "Blocked by Buy Wall"
        return True, "Path Clear"
    except: return True, "Path Clear"

# ==========================================
# 3. THE STRATEGIES (Engine core)
# ==========================================
def detect_regime(df):
    ma20, ma50 = df['c'].rolling(20).mean(), df['c'].rolling(50).mean()
    slope = abs((ma50.iloc[-1] - ma50.iloc[-5]) / ma50.iloc[-5]) * 100
    if slope < 0.15 and abs(ma20.iloc[-1] - ma50.iloc[-1]) / ma50.iloc[-1] < 0.005: return "RANGING"
    return "TRENDING"

def get_mean_reversion(df):
    df['ma20'] = df['c'].rolling(20).mean()
    df['std'] = df['c'].rolling(20).std()
    df['lower_bb'] = df['ma20'] - (df['std'] * 2.5)
    df['upper_bb'] = df['ma20'] + (df['std'] * 2.5)
    
    delta = df['c'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs)).iloc[-1]
    
    prev, live = df.iloc[-2], df.iloc[-1]
    curr_p = live['c']
    
    if prev['l'] < df['lower_bb'].iloc[-2] and live['c'] > live['o'] and rsi < 35 and curr_p < df['ma20'].iloc[-1]:
        return "BUY", curr_p, (curr_p * 0.985), df['ma20'].iloc[-1], "CONFIRMED_MEAN_REV", f"Lower BB Sweep"
    if prev['h'] > df['upper_bb'].iloc[-2] and live['c'] < live['o'] and rsi > 65 and curr_p > df['ma20'].iloc[-1]:
        return "SELL", curr_p, (curr_p * 1.015), df['ma20'].iloc[-1], "CONFIRMED_MEAN_REV", f"Upper BB Sweep"
    return None, 0, 0, 0, "", ""

def get_180_signal(df):
    prev, live = df.iloc[-2], df.iloc[-1]
    full_range = prev['h'] - prev['l']
    body = abs(prev['c'] - prev['o'])
    avg_range = (df['h'] - df['l']).rolling(20).mean().iloc[-2]
    vol_buffer = (df['h'] - df['l']).rolling(14).mean().iloc[-2] * 0.5 
    
    if (body / (full_range if full_range > 0 else 1) > 0.8) and (full_range > avg_range * 1.5):
        if prev['c'] < prev['o'] and live['c'] > prev['h']:
            return "BUY", live['c'], prev['l'] - vol_buffer, live['c'] + (full_range * 2), "180_TRAP", "Bull Trap"
        elif prev['c'] > prev['o'] and live['c'] < prev['l']:
            return "SELL", live['c'], prev['h'] + vol_buffer, live['c'] - (full_range * 2), "180_TRAP", "Bear Trap"
    return None, 0, 0, 0, "", ""

def get_breakout_signal(df):
    live = df.iloc[-1]
    c_range = live['h'] - live['l']
    body = abs(live['c'] - live['o'])
    if c_range > 0 and (body / c_range) < 0.60: return None, 0, 0, 0, "", ""

    ema50, ema200 = df['c'].ewm(span=50).mean().iloc[-1], df['c'].ewm(span=200).mean().iloc[-1] 
    vol_avg, curr_v, curr_p = df['v'].rolling(20).mean().iloc[-1], df['v'].iloc[-1], df['c'].iloc[-1]
    atr = (df['h'] - df['l']).rolling(14).mean().iloc[-1]
    
    if (curr_v / (vol_avg if vol_avg > 0 else 1)) > 2.0:
        if curr_p > ema50 and curr_p > ema200: 
            return "BUY", curr_p, curr_p - (atr * 1.5), curr_p + (atr * 3), "STRICT_BREAKOUT", "2x Vol + MACRO Bull"
        if curr_p < ema50 and curr_p < ema200: 
            return "SELL", curr_p, curr_p + (atr * 1.5), curr_p - (atr * 3), "STRICT_BREAKOUT", "2x Vol + MACRO Bear"
    return None, 0, 0, 0, "", ""

def get_rsi_divergence(df):
    delta = df['c'].diff()
    gain, loss = (delta.where(delta > 0, 0)).rolling(14).mean(), (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + (gain / loss)))
    live, curr_p, current_rsi = df.iloc[-1], df.iloc[-1]['c'], df['rsi'].iloc[-1]
    window = df.iloc[-21:-1]
    
    if live['c'] > live['o']: 
        min_idx = window['l'].idxmin()
        if live['l'] < window.loc[min_idx, 'l'] and current_rsi > window.loc[min_idx, 'rsi'] and current_rsi < 45:
            return "BUY", curr_p, (curr_p * 0.985), (curr_p * 1.025), "RSI_DIV", "Bullish Divergence"
    if live['c'] < live['o']: 
        max_idx = window['h'].idxmax()
        if live['h'] > window.loc[max_idx, 'h'] and current_rsi < window.loc[max_idx, 'rsi'] and current_rsi > 55:
            return "SELL", curr_p, (curr_p * 1.015), (curr_p * 0.975), "RSI_DIV", "Bearish Divergence"
    return None, 0, 0, 0, "", ""

def get_btc_anchor(client):
    try:
        k = client.futures_klines(symbol='BTCUSDT', interval='1h', limit=60)
        df_btc = pd.DataFrame(k).iloc[:, 1:5].astype(float)
        ema50 = df_btc[4].ewm(span=50).mean().iloc[-1]
        if df_btc[4].iloc[-1] > ema50: return "BULLISH"
        elif df_btc[4].iloc[-1] < ema50: return "BEARISH"
    except: pass
    return "NEUTRAL"

# ==========================================
# 4. MASTER ROUTER & EXECUTION
# ==========================================
sync_binance_time()
get_exchange_rules()
print("🤖 v27.7 GODMODE Online [reduceOnly Paradigm Active]")
tg_send("🤖 <b>v27.7 GODMODE Online</b>\nAbsolute quantitive tracking enabled. Mutex deadlocks bypassed.")

last_btc_check = 0
btc_macro_trend = "NEUTRAL"
cooldowns = {}      
COOLDOWN_HOURS = 4  
total_capital = 1000 

while True:
    print("\n🔄 [LOOP START] Initiating network sync...", flush=True)
    try:
        current_time = time.time()
        
        if (current_time - last_heartbeat_time) > (HEARTBEAT_INTERVAL_HOURS * 3600):
            uptime_hours = (current_time - bot_start_time) / 3600
            tg_send(f"🫀 <b>SYSTEM HEARTBEAT</b>\nUptime: {uptime_hours:.1f}h\nActive Trades: {len(active_trades)}/{MAX_CONCURRENT_TRADES}")
            last_heartbeat_time = current_time

        try:
            pos_info = client.futures_position_information()
            acc_info = client.futures_account()
            total_capital = float(acc_info['totalMarginBalance']) 
        except BinanceAPIException as b_err:
            if b_err.code == -1021:
                print("🚨 Detectable local clock drift (-1021). Re-aligning chronos time shift...")
                sync_binance_time()
            else:
                print(f"⏳ Binance API Error ({b_err}). Retrying in 10s...")
            time.sleep(10)
            continue
        except Exception as e:
            print(f"⏳ Network lag detected ({e}). Retrying in 10s...")
            time.sleep(10)
            continue
            
        current_active = {}
        
        # --- POSITION MONITOR & ADOPTION SYSTEM ---
        for p in pos_info:
            amt = float(p['positionAmt'])
            if abs(amt) > 0:
                sym, entry, curr_p = p['symbol'], float(p['entryPrice']), float(p['markPrice']) 
                current_active[sym] = entry
                
                # 🧠 STATE ADOPTION SYSTEM
                if sym not in active_trades and sym in filters:
                    print(f"⚠️ State Recovery: Adopting unmanaged position for {sym}...")
                    trade_side = "BUY" if amt > 0 else "SELL"
                    exit_side = "SELL" if trade_side == "BUY" else "BUY"
                    
                    try: client._request_futures_api('delete', 'algoOpenOrders', True, data={'symbol': sym})
                    except: pass
                    try: client.futures_cancel_all_open_orders(symbol=sym)
                    except: pass

                    try:
                        k_adopt = client.futures_klines(symbol=sym, interval='15m', limit=50)
                        df_adopt = pd.DataFrame(k_adopt).iloc[:, 1:6].astype(float)
                        df_adopt.columns = ['o', 'h', 'l', 'c', 'v']
                        coin_atr = (df_adopt['h'] - df_adopt['l']).rolling(14).mean().iloc[-1]
                        dynamic_trail_pct = (coin_atr * ATR_TRAILING_MULTIPLIER) / curr_p
                        dynamic_trail_pct = max(0.015, min(dynamic_trail_pct, 0.08)) 
                    except:
                        dynamic_trail_pct = 0.03 
                    
                    fallback_sl = curr_p * (1 - dynamic_trail_pct) if trade_side == "BUY" else curr_p * (1 + dynamic_trail_pct)
                    fallback_tp = curr_p * 1.05 if trade_side == "BUY" else curr_p * 0.95
                    
                    clean_sl = clean_val(sym, fallback_sl)
                    clean_tp = clean_val(sym, fallback_tp)
                    
                    # 💡 The fix: Explicit absolute quantity
                    qty_str = clean_val(sym, abs(amt), 'qty') 
                    
                    stop_id = None
                    try:
                        new_order = client.futures_create_order(
                            symbol=sym, side=exit_side, type='STOP_MARKET',
                            stopPrice=clean_sl, quantity=qty_str, reduceOnly=True
                        )
                        stop_id = new_order.get('orderId')
                        print(f"🛡️ Core Secure Complete: {sym} protective barrier applied at ${clean_sl}")
                    except Exception as stop_err:
                        print(f"❌ Failed core Stop Market execution for {sym}: {stop_err}")

                    try:
                        client.futures_create_order(symbol=sym, side=exit_side, type='LIMIT', price=clean_tp, quantity=qty_str, timeInForce='GTC', reduceOnly=True)
                    except Exception as tp_err:
                        print(f"❌ Failed core Limit TP execution for {sym}: {tp_err}")

                    active_trades[sym] = {
                        'side': trade_side, 'strat': 'RECOVERED_STATE', 'entry': entry,
                        'sl': float(clean_sl), 'tp': float(clean_tp),
                        'peak_p': curr_p, 'trail_pct': dynamic_trail_pct,
                        'stop_id': stop_id
                    }
                    
                    tg_send(f"🧠 <b>CORE RECOVERY COMPLETE: {sym}</b>\nMatching layer track connected. SL: ${clean_sl} | TP: ${clean_tp}")

                # --- 🛡️ GHOST-HUNTING ATR TRAILING LOGIC ---
                trade = active_trades.get(sym)
                if trade:
                    trail_dist = trade['trail_pct'] 
                    target_sl = None
                    exit_side = None
                    
                    if trade['side'] == "BUY" and curr_p > trade['peak_p']:
                        target_sl = curr_p * (1 - trail_dist)
                        exit_side = "SELL"
                        if target_sl <= trade['sl']: target_sl = None 
                            
                    elif trade['side'] == "SELL" and curr_p < trade['peak_p']:
                        target_sl = curr_p * (1 + trail_dist)
                        exit_side = "BUY"
                        if target_sl >= trade['sl']: target_sl = None 

                    if target_sl:
                        clean_sl = clean_val(sym, target_sl)
                        qty_str = clean_val(sym, abs(float(p['positionAmt'])), 'qty') # Absolute scale 
                        
                        try:
                            # 1. Attempt Standard Cancel w/ Micro-Buffer
                            if trade.get('stop_id'):
                                try: 
                                    client.futures_cancel_order(symbol=sym, orderId=trade['stop_id'])
                                    time.sleep(0.3) 
                                except: pass
                                
                            # 2. Re-deploy the Stop (reduceOnly)
                            new_order = client.futures_create_order(
                                symbol=sym, side=exit_side, type='STOP_MARKET',
                                stopPrice=clean_sl, quantity=qty_str, reduceOnly=True
                            )
                            
                            # 3. Only commit to memory on absolute success
                            active_trades[sym]['peak_p'] = curr_p
                            active_trades[sym]['sl'] = float(clean_sl)
                            active_trades[sym]['stop_id'] = new_order.get('orderId')
                            print(f"📈 TRAIL SECURED: {sym} adjusted to ${clean_sl}")
                            
                        except BinanceAPIException as b_err:
                            if b_err.code == -4130:
                                print(f"👻 Ghost barrier detected on {sym} (-4130). Executing Nuclear Sweep...")
                                try:
                                    # 1. Nuke ALGO orders first, THEN standard open orders
                                    try: 
                                        client._request_futures_api('delete', 'algoOpenOrders', True, data={'symbol': sym})
                                    except: 
                                        pass
                                    client.futures_cancel_all_open_orders(symbol=sym)
                                    
                                    # 2. Dynamic Verification Loop
                                    clear = False
                                    for _ in range(5):  
                                        time.sleep(1)
                                        open_orders = client.futures_get_open_orders(symbol=sym)
                                        if len(open_orders) == 0:
                                            clear = True
                                            break
                                            
                                    if not clear:
                                        print(f"⚠️ Exchange database lagging. Aborting sweep for {sym} until next loop.")
                                        continue
                                        
                                    # 3. Force deploy using absolute reduceOnly syntax
                                    new_order = client.futures_create_order(
                                        symbol=sym, side=exit_side, type='STOP_MARKET',
                                        stopPrice=clean_sl, quantity=qty_str, reduceOnly=True
                                    )
                                    
                                    # 4. Re-deploy the Limit Take Profit
                                    client.futures_create_order(
                                        symbol=sym, side=exit_side, type='LIMIT', 
                                        price=clean_val(sym, trade['tp']), quantity=qty_str, 
                                        timeInForce='GTC', reduceOnly=True
                                    )
                                    
                                    # 5. Commit state to local memory
                                    active_trades[sym]['peak_p'] = curr_p
                                    active_trades[sym]['sl'] = float(clean_sl)
                                    active_trades[sym]['stop_id'] = new_order.get('orderId')
                                    print(f"🧹 Nuclear sweep successful. {sym} deadlocked slot bypassed.")
                                    
                                except Exception as sweep_err:
                                    print(f"❌ Nuclear sweep failed for {sym}: {sweep_err}")
                            else:
                                print(f"⚠️ Trailing engine error for {sym}: {b_err}")

        # --- POSITION CLEANUP ENGINE ---
        for sym in list(active_trades.keys()):
            if sym not in current_active:
                trade = active_trades[sym]
                try: client.futures_cancel_all_open_orders(symbol=sym)
                except: pass
                try:
                    income = client.futures_income_history(symbol=sym, incomeType="REALIZED_PNL", limit=1)
                    if income:
                        pnl_usd = float(income[0]['income'])
                        roi_pct = (pnl_usd / (total_capital * RISK_PER_TRADE_PCT)) * 100
                        emoji = "🟢" if pnl_usd > 0 else ("⚪" if pnl_usd > -0.5 else "🔴")
                        tg_send(f"{emoji} <b>CLOSED: {sym}</b>\nStrat: {trade['strat']}\nPnL: <b>${pnl_usd:.2f} ({roi_pct:.2f}%)</b>")
                        if pnl_usd <= 0: cooldowns[sym] = time.time()
                except: pass
                del active_trades[sym] 

        active_symbols = list(current_active.keys())

        if current_time - last_btc_check > 300: 
            btc_macro_trend = get_btc_anchor(client)
            last_btc_check = current_time

        # --- SCANNING LOOP ---
        for symbol in SYMBOLS:
            if len(active_symbols) >= MAX_CONCURRENT_TRADES or symbol in active_symbols or symbol not in filters: continue

            if symbol in cooldowns:
                if (time.time() - cooldowns[symbol]) < (COOLDOWN_HOURS * 3600): continue 
                else: del cooldowns[symbol] 

            try:
                k = client.futures_klines(symbol=symbol, interval='15m', limit=100)
                df = pd.DataFrame(k).iloc[:, 1:6].astype(float)
                df.columns = ['o', 'h', 'l', 'c', 'v']
            except: continue
            
            if symbol == 'BTCUSDT':
                try: print(f"🔎 X-RAY [BTC] Price: {df['c'].iloc[-1]:.2f} | ⚓ Anchor: {btc_macro_trend} | 💰 Live Capital: ${total_capital:.2f} | Active Managed: {len(active_trades)}", flush=True)
                except: pass

            regime = detect_regime(df)
            side = None
            
            if regime == "RANGING":
                side, entry_p, sl, tp, strat, reason = get_rsi_divergence(df)
                if not side: side, entry_p, sl, tp, strat, reason = get_mean_reversion(df)
            else:
                side, entry_p, sl, tp, strat, reason = get_180_signal(df)
                if not side: side, entry_p, sl, tp, strat, reason = get_breakout_signal(df)
            
            if side == "BUY" and btc_macro_trend == "BEARISH":
                side = None
            elif side == "SELL" and btc_macro_trend == "BULLISH":
                side = None
            
            if side:
                if len(active_symbols) >= MAX_CONCURRENT_TRADES: continue
                if not check_walls(symbol, side)[0]: continue
                
                try:
                    trade_usd_risk = total_capital * RISK_PER_TRADE_PCT
                    qty = clean_val(symbol, (trade_usd_risk * LEVERAGE) / entry_p, 'qty')
                    
                    coin_atr = (df['h'] - df['l']).rolling(14).mean().iloc[-1]
                    dynamic_trail_pct = (coin_atr * ATR_TRAILING_MULTIPLIER) / entry_p
                    dynamic_trail_pct = max(0.015, min(dynamic_trail_pct, 0.08)) 

                    client.futures_change_leverage(symbol=symbol, leverage=LEVERAGE)
                    time.sleep(0.5) 
                    client.futures_create_order(symbol=symbol, side=side, type='MARKET', quantity=qty)
                    time.sleep(1.5) 
                    
                    real_entry = float(client.futures_position_information(symbol=symbol)[0]['entryPrice'])
                    exit_side = "SELL" if side == "BUY" else "BUY"
                    clean_sl, clean_tp = clean_val(symbol, sl, 'price'), clean_val(symbol, tp, 'price')

                    new_stop = client.futures_create_order(
                        symbol=symbol, side=exit_side, type='STOP_MARKET',
                        stopPrice=clean_sl, quantity=qty, reduceOnly=True
                    )
                    stop_id = new_stop.get('orderId')

                    client.futures_create_order(symbol=symbol, side=exit_side, type='LIMIT', price=clean_tp, quantity=qty, timeInForce='GTC', reduceOnly=True)

                    active_trades[symbol] = {
                        'side': side, 'strat': strat, 'entry': real_entry,
                        'sl': float(clean_sl), 'tp': float(clean_tp),
                        'peak_p': real_entry, 'trail_pct': dynamic_trail_pct, 'stop_id': stop_id
                    }
                    active_symbols.append(symbol) 
                    
                    tg_send(f"🎯 <b>OPEN: {symbol} {side}</b>\nStrat: {strat}\nEntry: {real_entry}\nATR Trail: {dynamic_trail_pct*100:.2f}%\nCapital Risked: ${trade_usd_risk:.2f}")
                except Exception as e: print(f"❌ Execution Error {symbol}: {e}")

            time.sleep(0.2) 
        time.sleep(60)
            
    except Exception as e:
        print(f"🚨 MASTER LOOP ERROR: {e}")
        time.sleep(5)