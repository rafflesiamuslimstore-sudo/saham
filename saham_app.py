import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import xgboost as xgb
import plotly.graph_objects as go
from datetime import datetime

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Risa Pro Sector Screener", layout="wide", page_icon="🏢")

# --- 2. DATABASE SAHAM ---
SECTOR_DB = {
    "Energi (Energy)": ["ADRO.JK", "PTBA.JK", "ITMG.JK", "PGAS.JK", "MEDC.JK", "HRUM.JK", "INDY.JK", "AKRA.JK", "PGEO.JK", "BUMI.JK", "ELSA.JK"],
    "Barang Baku (Basic Materials)": ["ANTM.JK", "INCO.JK", "TINS.JK", "MDKA.JK", "BRMS.JK", "INKP.JK", "TKIM.JK", "SMGR.JK", "INTP.JK", "AMMN.JK", "MBMA.JK"],
    "Perindustrian (Industrials)": ["ASII.JK", "UNTR.JK", "GIAA.JK", "BMTR.JK", "MLPL.JK", "HEXA.JK", "IMAS.JK", "AUTO.JK", "GJTL.JK"],
    "Kesehatan (Healthcare)": ["KLBF.JK", "MIKA.JK", "SILO.JK", "HEAL.JK", "SAME.JK", "KAEF.JK", "IRRA.JK", "TSPC.JK", "SIDO.JK"],
    "Infrastruktur (Infrastructure)": ["TLKM.JK", "ISAT.JK", "EXCL.JK", "JSMR.JK", "TBIG.JK", "TOWR.JK", "PGAS.JK", "WIKA.JK", "PTPP.JK", "ADHI.JK", "META.JK"],
    "Non-Primer (Consumer Cyclicals)": ["ACES.JK", "MAPI.JK", "MAPA.JK", "LPPF.JK", "RALS.JK", "SCMA.JK", "MNCN.JK", "GOTO.JK", "BUKA.JK", "BELI.JK"],
    "Keuangan (Finance)": ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "BRIS.JK", "BBTN.JK", "ARTO.JK", "TUGU.JK", "PNBN.JK"],
    "Konsumer Primer": ["ICBP.JK", "INDF.JK", "MYOR.JK", "UNVR.JK", "GGRM.JK", "HMSP.JK", "CPIN.JK", "JPFA.JK", "AMRT.JK", "MIDI.JK"]
}

# --- 3. CSS MODERN LIGHT THEME ---
st.markdown("""
<style>
    div[data-testid="stMetric"] { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 500; }
    div[data-testid="stMetricValue"] { color: #0f172a; font-weight: 700; }
    .stButton>button { border-radius: 8px; font-weight: 600; width: 100%; }
</style>
""", unsafe_allow_html=True)

# --- 4. FUNGSI ANALISIS ---

@st.cache_data(ttl=600) 
def get_stock_data_batch(ticker):
    try:
        df = yf.download(ticker, period="1y", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        
        # Penanganan error jika data kosong
        if df.empty:
            return None, None

        try:
            info = yf.Ticker(ticker).info
            fund = {
                'PER': info.get('trailingPE', 0),
                'PBV': info.get('priceToBook', 0),
                'ROE': info.get('returnOnEquity', 0),
                'Name': info.get('shortName', ticker)
            }
        except:
            fund = {'PER': 0, 'PBV': 0, 'ROE': 0, 'Name': ticker}
        return df, fund
    except:
        return None, None

def add_indicators(df):
    df = df.copy()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    return df

def analyze_xgboost(df):
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
    features = ['RSI', 'MACD', 'MACD_Signal', 'MA50', 'MA200', 'Volume', 'Open', 'High', 'Low']
    data_clean = df.dropna()
    if len(data_clean) < 50: return 50.0
    
    X = data_clean[features].iloc[:-1]
    y = data_clean['Target'].iloc[:-1]
    
    model = xgb.XGBClassifier(n_estimators=60, learning_rate=0.1, max_depth=4, eval_metric='logloss')
    model.fit(X, y)
    
    latest = data_clean.iloc[[-1]][features]
    prob = model.predict_proba(latest)[0][1] * 100
    return prob

def scanner_engine(stock_list):
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    total = len(stock_list)
    
    for i, ticker in enumerate(stock_list):
        status_text.caption(f"Menganalisa {i+1}/{total}: {ticker}...")
        progress_bar.progress((i + 1) / total)
        try:
            df, fund = get_stock_data_batch(ticker)
            if df is None or df.empty or len(df) < 60: continue
            df = add_indicators(df)
            prob_ai = analyze_xgboost(df)
            
            last_close = float(df['Close'].iloc[-1])
            last_rsi = float(df['RSI'].iloc[-1])
            ma200 = float(df['MA200'].iloc[-1])
            score, reasons = 0, []
            
            # Fundamental Check
            if fund['PER'] > 0 and fund['PER'] < 12: score += 20; reasons.append("Valuasi Murah")
            if fund['ROE'] > 0.15: score += 15; reasons.append("Profit Tinggi")
            elif fund['ROE'] < 0: score -= 20; reasons.append("Rugi")
            
            # Technical Check
            if last_rsi < 35: score += 25; reasons.append("Oversold")
            elif last_rsi > 70: score -= 15; reasons.append("Overbought")
            if last_close > ma200: score += 10; reasons.append("Uptrend")
            else: reasons.append("Downtrend")
            
            # AI Check
            if prob_ai > 65: score += 30; reasons.append(f"AI Yakin ({prob_ai:.0f}%)")
            elif prob_ai < 35: score -= 30; reasons.append("AI Pesimis")
            
            if score >= 65: action, color = "STRONG BUY", "#22c55e"
            elif score >= 35: action, color = "BUY", "#84cc16"
            elif score <= 0: action, color = "STRONG SELL", "#ef4444"
            elif score <= 20: action, color = "SELL", "#f97316"
            else: action, color = "NEUTRAL", "#94a3b8"

            # Entry/Exit Strategy
            entry_low = last_close * 0.98
            entry_high = last_close
            if action == "STRONG BUY": target_ratio, stop_ratio = 1.10, 0.95
            elif action == "BUY": target_ratio, stop_ratio = 1.06, 0.96
            else: target_ratio, stop_ratio = 1.03, 0.98
            
            target_price = last_close * target_ratio
            stop_loss = last_close * stop_ratio

            results.append({
                "Ticker": ticker, "Nama": fund['Name'], "Harga": last_close,
                "Rekomendasi": action, "Score": score, "AI Prob": f"{prob_ai:.1f}%",
                "RSI": f"{last_rsi:.1f}", "PER": f"{fund['PER']:.1f}x",
                "Alasan": ", ".join(reasons), "Color": color,
                "Entry": f"Rp {entry_low:,.0f} - {entry_high:,.0f}",
                "Target": f"Rp {target_price:,.0f}",
                "StopLoss": f"Rp {stop_loss:,.0f}"
            })
        except Exception as e:
            # Skip error diam-diam agar tidak crash
            continue
            
    status_text.empty()
    progress_bar.empty()
    return pd.DataFrame(results).sort_values(by='Score', ascending=False)

# --- 5. LOGIKA SESSION STATE ---
if 'hasil_analisa' not in st.session_state: st.session_state['hasil_analisa'] = None
if 'sektor_terpilih' not in st.session_state: st.session_state['sektor_terpilih'] = None

# --- UI UTAMA ---
st.sidebar.title("🔍 Filter Sektor")
selected_sector = st.sidebar.selectbox("Pilih Sektor:", list(SECTOR_DB.keys()))
stocks_in_sector = SECTOR_DB[selected_sector]
st.sidebar.markdown("---")
selected_stocks = st.sidebar.multiselect("Daftar Saham:", stocks_in_sector, default=stocks_in_sector)
scan_btn = st.sidebar.button("🚀 MULAI ANALISA", type="primary")

st.title(f"🏢 Risa Pro Screener: {selected_sector}")

if scan_btn:
    if not selected_stocks: st.error("Pilih minimal satu saham.")
    else:
        with st.spinner("Risa sedang membedah pasar..."):
            df_result = scanner_engine(selected_stocks)
            st.session_state['hasil_analisa'] = df_result
            st.session_state['sektor_terpilih'] = selected_sector

if st.session_state['hasil_analisa'] is not None:
    df_result = st.session_state['hasil_analisa']
    if not df_result.empty:
        st.subheader("⭐ Rekomendasi Terbaik")
        top_buys = df_result[df_result['Score'] >= 35]
        
        if top_buys.empty: st.info("Belum ada sinyal BUY yang kuat.")
        else:
            cols = st.columns(3)
            for i, (idx, row) in enumerate(top_buys.iterrows()):
                col_idx = i % 3
                with cols[col_idx]:
                    # HTML CARD (FIXED - RATA KIRI)
                    html_card = f"""
<div style="background:white; padding:20px; border-radius:12px; border:1px solid #e2e8f0; border-left:6px solid {row['Color']}; margin-bottom:15px; box-shadow:0 4px 6px rgba(0,0,0,0.05);">
<div style="display:flex; justify-content:space-between; align-items:center;">
<h3 style="margin:0; color:#0f172a; font-size:1.2rem;">{row['Ticker']}</h3>
<span style="background:{row['Color']}; padding:4px 10px; border-radius:20px; color:white; font-size:0.75em; font-weight:bold;">{row['Rekomendasi']}</span>
</div>
<div style="color:#64748b; font-size:0.9em; margin-bottom:10px;">{row['Nama'][:30]}...</div>
<h2 style="margin:0 0 10px 0; color:#0f172a;">Rp {row['Harga']:,.0f}</h2>
<div style="display:flex; gap:10px; margin-bottom:10px; font-size:0.8em; color:#475569;">
<span>🤖 AI: <b>{row['AI Prob']}</b></span>
<span>📊 RSI: <b>{row['RSI']}</b></span>
</div>
<div style="background:#f8fafc; border:1px dashed #cbd5e1; border-radius:8px; padding:10px; margin-bottom:10px;">
<div style="display:flex; justify-content:space-between; text-align:center; font-size:0.8em;">
<div style="flex:1; border-right:1px solid #e2e8f0;">
<div style="color:#64748b; font-size:0.8em;">ENTRY AREA</div>
<div style="color:#0f172a; font-weight:bold;">{row['Entry']}</div>
</div>
<div style="flex:1;">
<div style="color:#64748b; font-size:0.8em;">TARGET</div>
<div style="color:#16a34a; font-weight:bold;">{row['Target']}</div>
</div>
</div>
<div style="border-top:1px solid #e2e8f0; margin-top:5px; padding-top:5px; text-align:center; font-size:0.8em;">
<span style="color:#64748b;">STOP LOSS:</span> <span style="color:#dc2626; font-weight:bold;">{row['StopLoss']}</span>
</div>
</div>
<p style="margin:0; font-size:0.85em; color:#334155; line-height:1.4;"><b>💡 Analisa:</b> {row['Alasan']}</p>
</div>
"""
                    st.markdown(html_card, unsafe_allow_html=True)
        
        st.divider()
        st.subheader("📋 Tabel Lengkap")
        st.dataframe(df_result[['Ticker', 'Rekomendasi', 'Harga', 'Entry', 'Target', 'StopLoss', 'Alasan']], use_container_width=True, hide_index=True)
        
        st.divider()
        st.subheader("📈 Cek Grafik")
        chart_ticker = st.selectbox("Pilih Saham:", df_result['Ticker'].unique(), key='chart_select')
        if chart_ticker:
            df_c, _ = get_stock_data_batch(chart_ticker)
            if df_c is not None:
                df_c = add_indicators(df_c)
                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=df_c.index, open=df_c['Open'], high=df_c['High'], low=df_c['Low'], close=df_c['Close'], name='Harga'))
                fig.add_trace(go.Scatter(x=df_c.index, y=df_c['MA200'], line=dict(color='blue'), name='MA 200'))
                fig.update_layout(template="plotly_white", height=500, xaxis_rangeslider_visible=False, title=f"Chart {chart_ticker}")
                st.plotly_chart(fig, use_container_width=True)
    else: st.error("Data tidak ditemukan.")
elif not scan_btn: st.info("👈 Pilih sektor & klik MULAI ANALISA")