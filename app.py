import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests, io, re, time
from datetime import datetime

st.set_page_config(page_title="Swing Research Lab V10", page_icon="📊", layout="wide")
st.title("📊 Swing Research Lab — V10")
st.caption("Educational market research and paper-analysis only. No broker connection, trading recommendations, or order execution.")

NSE_MASTER_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_SME_URL = "https://nsearchives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv"

@st.cache_data(ttl=86400, show_spinner=False)
def download_nse_master(include_sme=True):
    headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122 Safari/537.36","Accept":"text/csv,*/*"}
    frames=[]
    for url in ([NSE_MASTER_URL,NSE_SME_URL] if include_sme else [NSE_MASTER_URL]):
        try:
            r=requests.get(url,headers=headers,timeout=20)
            r.raise_for_status()
            df=pd.read_csv(io.BytesIO(r.content))
            frames.append(df)
        except Exception:
            pass
    if not frames: return pd.DataFrame()
    all_df=pd.concat(frames,ignore_index=True)
    all_df.columns=[str(c).strip().upper() for c in all_df.columns]
    symcol=next((c for c in ["SYMBOL","TCKRSYMB","TRADING SYMBOL"] if c in all_df.columns),None)
    if not symcol: return pd.DataFrame()
    out=pd.DataFrame()
    out["Symbol"]=all_df[symcol].astype(str).str.strip().str.upper()
    out["Company"]=all_df.get("NAME OF COMPANY",all_df.get("COMPANY NAME",pd.Series([""]*len(all_df)))).astype(str)
    out["Series"]=all_df.get(" SERIES",all_df.get("SERIES",pd.Series([""]*len(all_df)))).astype(str).str.strip()
    out["Yahoo ticker"]=out["Symbol"]+".NS"
    out=out[out["Symbol"].str.match(r"^[A-Z0-9&-]+$",na=False)]
    return out.drop_duplicates("Symbol").sort_values("Symbol").reset_index(drop=True)

def parse_bse_master(file):
    df=pd.read_csv(file)
    df.columns=[str(c).strip().upper() for c in df.columns]
    symcol=next((c for c in ["INSTRUMENT CODE","TRADING SYMBOL","SCRIP CODE","SC_CODE","SECURITY CODE"] if c in df.columns),None)
    namecol=next((c for c in ["SCRIP NAME","SECURITY NAME","SC_NAME","NAME"] if c in df.columns),None)
    codecol=next((c for c in ["SCRIP CODE","SC_CODE","SECURITY CODE"] if c in df.columns),None)
    if not symcol: return pd.DataFrame()
    sym=df[symcol].astype(str).str.strip().str.upper()
    # BSE Yahoo Finance history most commonly maps to numeric scrip code.BO.
    if codecol:
        ysym=df[codecol].astype(str).str.replace(r"\.0$","",regex=True).str.strip()+".BO"
    else:
        ysym=sym+".BO"
    out=pd.DataFrame({"Symbol":sym,"Company":df[namecol].astype(str) if namecol else sym,"Yahoo ticker":ysym})
    out=out[out["Symbol"].str.match(r"^[A-Z0-9&-]+$",na=False)]
    return out.drop_duplicates("Yahoo ticker").sort_values("Symbol").reset_index(drop=True)

@st.cache_data(ttl=900,show_spinner=False)
def get_history(yahoo_ticker,period):
    try:
        d=yf.download(yahoo_ticker,period=period,auto_adjust=True,progress=False,threads=False)
        if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
        needed=["Open","High","Low","Close","Volume"]
        if not all(x in d.columns for x in needed): return pd.DataFrame()
        return d[needed].dropna(subset=["Close"])
    except Exception: return pd.DataFrame()

@st.cache_data(ttl=3600,show_spinner=False)
def get_info(yahoo_ticker):
    try: return yf.Ticker(yahoo_ticker).info or {}
    except Exception: return {}

def add_indicators(df):
    if df.empty:return df
    d=df.copy(); c,h,l,v=d.Close,d.High,d.Low,d.Volume
    for n in [20,50,200]: d[f"SMA{n}"]=c.rolling(n).mean()
    delta=c.diff(); gain=delta.clip(lower=0); loss=-delta.clip(upper=0)
    ag=gain.ewm(alpha=1/14,adjust=False).mean(); al=loss.ewm(alpha=1/14,adjust=False).mean()
    d["RSI"]=100-100/(1+ag/al.replace(0,np.nan))
    prev=c.shift(1); tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    d["ATR"]=tr.rolling(14).mean(); d["ATR %"]=d.ATR/c*100
    d["MACD"]=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    d["MACD signal"]=d.MACD.ewm(span=9,adjust=False).mean()
    d["Annual volatility %"]=c.pct_change().rolling(60).std()*np.sqrt(252)*100
    d["Drawdown %"]=(c/c.cummax()-1)*100
    d["Average traded value"]= (c*v).rolling(20).mean()
    return d

def fnum(x):
    try:
        x=float(x); return x if np.isfinite(x) else np.nan
    except:return np.nan

def analyse(ticker,symbol,period):
    raw=get_history(ticker,period); d=add_indicators(raw)
    if d.empty or len(d)<60:return None
    last=d.iloc[-1]; close=fnum(last.Close); score=0; reasons=[]
    tests=[
        (fnum(last.SMA20), "Close above SMA20", lambda x:close>x),
        (fnum(last.SMA50), "Close above SMA50", lambda x:close>x),
        (fnum(last.SMA200), "Close above SMA200", lambda x:close>x),
        (fnum(last.RSI), "RSI between 50 and 70", lambda x:50<=x<=70),
        (fnum(last.MACD), "MACD above signal", lambda x:x>fnum(last["MACD signal"])),
    ]
    for val,label,fn in tests:
        if pd.notna(val) and fn(val): score+=1; reasons.append(label)
    if len(d)>21 and d.Close.iloc[-1]>d.Close.iloc[-21]:score+=1;reasons.append("Positive 1-month price change")
    metrics={"Symbol":symbol,"Yahoo ticker":ticker,"Close":close,"Score":score,"RSI":fnum(last.RSI),"ATR %":fnum(last["ATR %"]),
      "Annual volatility %":fnum(last["Annual volatility %"]),"Max drawdown %":fnum(d["Drawdown %"].min()),
      "Average traded value":fnum(last["Average traded value"]),"Data date":str(d.index[-1].date()),
      "60-session low":fnum(d.Low.tail(60).min()),"60-session high":fnum(d.High.tail(60).max()),
      "Checklist observations":"; ".join(reasons) if reasons else "No positive checklist observations"}
    return d,metrics

def backtest(d,fast,slow,cost):
    x=d[["Close"]].dropna().copy()
    x["fast"]=x.Close.rolling(fast).mean();x["slow"]=x.Close.rolling(slow).mean()
    x["signal"]=(x.fast>x.slow).astype(int);x["position"]=x.signal.shift(1).fillna(0)
    x["returns"]=x.Close.pct_change().fillna(0);x["turnover"]=x.position.diff().abs().fillna(x.position.abs())
    x["strategy"] = x.position*x.returns-x.turnover*cost
    x["strategy curve"]=(1+x.strategy).cumprod();x["buy hold"]=(1+x.returns).cumprod()
    return x

def ai_explain(prompt,context):
    # Optional OpenAI API; key must be configured in Streamlit secrets, never in source code.
    try:
        from openai import OpenAI
        key=st.secrets.get("OPENAI_API_KEY","")
        model=st.secrets.get("OPENAI_MODEL","gpt-4.1-mini")
        if not key:return None,"AI is not configured. Add OPENAI_API_KEY in Streamlit app Secrets to enable it."
        client=OpenAI(api_key=key)
        response=client.responses.create(model=model,input=[
          {"role":"system","content":"You are an educational financial-data explainer for a teen audience. Explain the supplied historical data neutrally and simply. Do not recommend buying, selling, holding, or trading; do not predict prices or promise returns. State data limitations and distinguish observations from conclusions. Never request credentials."},
          {"role":"user","content":prompt+"\n\nDATA:\n"+context}
        ])
        return response.output_text,None
    except Exception as e:return None,"AI request failed: "+str(e)

st.sidebar.header("Market universe")
market=st.sidebar.selectbox("Exchange",["NSE","BSE"])
period=st.sidebar.selectbox("History window",["1y","2y","5y"],index=1)
st.sidebar.caption("All-stock coverage depends on the exchange security master and data-provider ticker coverage.")
nse_master=pd.DataFrame()
bse_master=pd.DataFrame()
if market=="NSE":
    with st.sidebar:
        include_sme=st.checkbox("Include NSE SME listings",value=True)
        if st.button("Refresh official NSE stock list"):
            download_nse_master.clear()
    nse_master=download_nse_master(include_sme)
    if not nse_master.empty:
        universe=nse_master
    else:
        st.sidebar.warning("Automatic NSE list download failed. Upload the official NSE equity CSV.")
        up=st.sidebar.file_uploader("NSE equity list CSV",type=["csv"])
        if up:
            tmp=pd.read_csv(up); tmp.columns=[str(c).strip().upper() for c in tmp.columns]
            sc=next((c for c in ["SYMBOL","TCKRSYMB"] if c in tmp.columns),None)
            if sc:
                universe=pd.DataFrame({"Symbol":tmp[sc].astype(str).str.strip().str.upper()})
                universe["Company"]=tmp.get("NAME OF COMPANY",universe["Symbol"])
                universe["Yahoo ticker"]=universe.Symbol+".NS"
            else: universe=pd.DataFrame()
        else: universe=pd.DataFrame()
else:
    st.sidebar.info("Upload the official BSE equity scrip-master CSV to load the complete current BSE list.")
    bse_up=st.sidebar.file_uploader("BSE equity scrip-master CSV",type=["csv"])
    universe=parse_bse_master(bse_up) if bse_up else pd.DataFrame()

tabs=st.tabs(["All-stock scanner","Company & AI analysis","Charts","Strategy lab","Paper portfolio","Watchlist","News & reports","Setup & limitations","Compare & sector"])

with tabs[0]:
    st.subheader("Exchange-wide stock scanner")
    if universe.empty:
        st.info("Load the exchange's current equity security-master CSV to populate the complete stock universe.")
    else:
        st.write(f"Loaded **{len(universe):,} symbols** from the selected exchange list.")
        search=st.text_input("Find a symbol or company",placeholder="Search symbol/name")
        view=universe
        if search:
            mask=universe.Symbol.astype(str).str.contains(search,case=False,na=False)
            if "Company" in universe: mask=mask | universe.Company.astype(str).str.contains(search,case=False,na=False)
            view=universe[mask]
        st.dataframe(view.head(200),use_container_width=True,hide_index=True)
        st.caption("The table preview shows up to 200 rows. The scanner can process a chosen batch; scanning every listed symbol may take a long time and some symbols will not have price data.")
        scan_mode=st.radio("Scan scope",["First N symbols in loaded list","Search results only"],horizontal=True)
        batch=st.slider("Maximum symbols to scan in this run",5, min(300,len(view)) if len(view)>=5 else max(5,len(view)), min(40,max(5,len(view))))
        start_row=st.number_input("Start from row number (0-based)",min_value=0,max_value=max(0,len(view)-1),value=0,step=25)
        minscore=st.slider("Minimum technical checklist score",0,6,3)
        maxvol=st.slider("Maximum annual volatility % (missing volatility is retained)",10,200,100)
        if st.button("Run all-stock research scan",type="primary"):
            target=view if scan_mode=="Search results only" else universe
            target=target.iloc[int(start_row):int(start_row)+batch]; rows=[]; failed=[]; bar=st.progress(0)
            for i,(_,r) in enumerate(target.iterrows()):
                result=analyse(str(r["Yahoo ticker"]),str(r["Symbol"]),period)
                if result:
                    m=result[1]
                    if m["Score"]>=minscore and (pd.isna(m["Annual volatility %"]) or m["Annual volatility %"]<=maxvol):
                        rows.append(m)
                else:failed.append(str(r["Symbol"]))
                bar.progress((i+1)/max(1,len(target)))
                if i%20==0:time.sleep(.01)
            st.session_state["scan_v10"]=rows;st.session_state["fail_v10"]=failed
        if "scan_v10" in st.session_state:
            res=pd.DataFrame(st.session_state["scan_v10"])
            if not res.empty:
                res=res.sort_values(["Score","RSI"],ascending=[False,True])
                st.dataframe(res,use_container_width=True,hide_index=True)
                st.download_button("Download scanner CSV",res.to_csv(index=False),"all_stock_scan_v10.csv","text/csv")
                st.download_button("Download scanner report",res.to_markdown(index=False),"all_stock_scan_v10.md","text/markdown")
            else:st.warning("No symbols passed the filters or data was unavailable.")
            st.caption(f"Unavailable/insufficient price histories: {len(st.session_state.get('fail_v10',[]))}")

with tabs[1]:
    st.subheader("Company research with optional AI explanation")
    sym=st.text_input("Enter exchange symbol or Yahoo ticker",value="RELIANCE.NS",key="company_symbol").strip().upper()
    if st.button("Analyse company data"):
        ticker=sym if "." in sym else sym+(".NS" if market=="NSE" else ".BO")
        result=analyse(ticker,sym,period)
        if not result:st.warning("Price history unavailable or insufficient for this symbol.")
        else:
            d,m=result;info=get_info(ticker)
            st.session_state["company_v10"]=(ticker,d,m,info)
    if "company_v10" in st.session_state:
        ticker,d,m,info=st.session_state["company_v10"]
        st.write(f"**{info.get('longName',ticker)}** · {info.get('sector','Sector unavailable')} · data date {m['Data date']}")
        c=st.columns(4);c[0].metric("Latest close",f"{m['Close']:,.2f}");c[1].metric("Checklist",f"{m['Score']}/6");c[2].metric("RSI",f"{m['RSI']:.2f}" if pd.notna(m["RSI"]) else "N/A");c[3].metric("ATR %",f"{m['ATR %']:.2f}" if pd.notna(m["ATR %"]) else "N/A")
        st.write("**Technical observations:** "+m["Checklist observations"])
        fundamentals={"Market cap":info.get("marketCap"),"Trailing P/E":info.get("trailingPE"),"Forward P/E":info.get("forwardPE"),"Price/book":info.get("priceToBook"),"Return on equity":info.get("returnOnEquity"),"Debt/equity":info.get("debtToEquity"),"Profit margin":info.get("profitMargins"),"Dividend yield":info.get("dividendYield")}
        st.dataframe(pd.DataFrame([{"Metric":k,"Provider value":v if v is not None else "Unavailable"} for k,v in fundamentals.items()]),use_container_width=True,hide_index=True)
        st.caption("Fundamental fields depend on third-party provider coverage and may use differing reporting periods.")
        if market=="NSE":
            index_data=get_history("^NSEI",period)
            if not index_data.empty:
                common=pd.concat([d.Close.rename("Stock"),index_data.Close.rename("NIFTY 50")],axis=1).dropna()
                if len(common)>1:
                    rel=(common/common.iloc[0]-1)*100
                    st.write("**Relative historical performance vs NIFTY 50**")
                    st.line_chart(rel)
                    st.caption("Rebased to the first overlapping date; historical comparison only.")

        st.markdown("**AI research explanation**")
        if st.button("Generate AI explanation"):
            context=f"Symbol: {ticker}\nTechnical metrics: {m}\nFundamental fields: {fundamentals}\nRecent price data: {d.tail(10).to_string()}"
            answer,error=ai_explain("Explain the available technical and fundamental information in plain language. Discuss strengths, uncertainties, risk indicators, and what additional information a student should research. Do not give buy/sell/hold advice.",context)
            if answer:st.session_state["ai_answer"]=answer
            else:st.warning(error)
        if st.session_state.get("ai_answer"):st.markdown(st.session_state["ai_answer"])
        st.download_button("Download company research report",pd.DataFrame([m]).to_markdown(index=False),"company_research_v10.md","text/markdown")

with tabs[2]:
    st.subheader("Candlestick and indicator charts")
    cs=st.text_input("Chart ticker",value="TCS.NS",key="chart_symbol")
    if st.button("Load technical charts"):
        ticker=cs.strip().upper()
        if "." not in ticker:ticker+=(".NS" if market=="NSE" else ".BO")
        d=add_indicators(get_history(ticker,period))
        if d.empty:st.warning("No chart data available.")
        else:st.session_state["chart_v10"]=(ticker,d)
    if "chart_v10" in st.session_state:
        ticker,d=st.session_state["chart_v10"]
        fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.04,row_heights=[.58,.2,.22],subplot_titles=("Price + SMA","RSI","MACD"))
        fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name="Price"),row=1,col=1)
        for n in [20,50,200]:fig.add_trace(go.Scatter(x=d.index,y=d[f"SMA{n}"],name=f"SMA{n}"),row=1,col=1)
        fig.add_trace(go.Scatter(x=d.index,y=d.RSI,name="RSI"),row=2,col=1)
        fig.add_hline(y=70,line_dash="dash",row=2,col=1);fig.add_hline(y=30,line_dash="dash",row=2,col=1)
        fig.add_trace(go.Bar(x=d.index,y=d.MACD-d["MACD signal"],name="MACD histogram"),row=3,col=1)
        fig.add_trace(go.Scatter(x=d.index,y=d.MACD,name="MACD"),row=3,col=1)
        fig.add_trace(go.Scatter(x=d.index,y=d["MACD signal"],name="Signal"),row=3,col=1)
        fig.update_layout(height=850,xaxis_rangeslider_visible=False);st.plotly_chart(fig,use_container_width=True)
        st.write(f"Approximate 60-session range: {d.Low.tail(60).min():.2f} to {d.High.tail(60).max():.2f}")
        st.caption("Rolling price extremes are historical reference points, not predictive support/resistance.")

with tabs[3]:
    st.subheader("Historical strategy laboratory")
    bs=st.text_input("Backtest ticker",value="INFY.NS",key="bt_symbol")
    fast=st.slider("Fast average",5,50,20);slow=st.slider("Slow average",20,150,50)
    cost=st.number_input("Assumed cost per position change (%)",0.0,2.0,0.1,0.05)/100
    if st.button("Run backtest") and fast<slow:
        ticker=bs.strip().upper()
        if "." not in ticker:ticker+=(".NS" if market=="NSE" else ".BO")
        d=add_indicators(get_history(ticker,period))
        if d.empty:st.warning("Insufficient history.")
        else:st.session_state["backtest_v10"]=(ticker,backtest(d,fast,slow,cost))
    if "backtest_v10" in st.session_state:
        ticker,b=st.session_state["backtest_v10"]
        st.metric("Simulated strategy return",f"{(b['strategy curve'].iloc[-1]-1)*100:.2f}%")
        st.metric("Buy-and-hold reference",f"{(b['buy hold'].iloc[-1]-1)*100:.2f}%")
        st.line_chart(b[["strategy curve","buy hold"]])
        st.caption("Educational simulation only. Signals are shifted one session. Costs are simplified; taxes, slippage, liquidity, corporate actions and survivorship bias are not fully modelled. Past results do not predict future outcomes.")

with tabs[4]:
    st.subheader("Hypothetical paper portfolio")
    template=pd.DataFrame([{"Symbol":"INFY.NS","Quantity":10,"AverageCost":1400},{"Symbol":"TCS.NS","Quantity":5,"AverageCost":3500}])
    st.download_button("Download sample CSV",template.to_csv(index=False),"paper_portfolio_template.csv","text/csv")
    up=st.file_uploader("Upload CSV with Symbol, Quantity, AverageCost",type=["csv"])
    if up:
        try:
            pf=pd.read_csv(up);required={"Symbol","Quantity","AverageCost"}
            if not required.issubset(pf.columns):st.error("CSV must include Symbol, Quantity and AverageCost.")
            else:
                rows=[]
                for _,r in pf.iterrows():
                    ticker=str(r.Symbol).strip().upper()
                    if "." not in ticker:ticker+=(".NS" if market=="NSE" else ".BO")
                    result=analyse(ticker,ticker, "1y")
                    if result:
                        m=result[1];q=float(r.Quantity);ac=float(r.AverageCost)
                        rows.append({"Ticker":ticker,"Quantity":q,"Average cost":ac,"Reference price":m["Close"],"Hypothetical value":q*m["Close"],"Hypothetical P/L":q*(m["Close"]-ac)})
                if rows:
                    p=pd.DataFrame(rows);st.dataframe(p,use_container_width=True,hide_index=True)
                    st.metric("Total hypothetical value",f"{p['Hypothetical value'].sum():,.2f}")
                    st.metric("Total hypothetical P/L",f"{p['Hypothetical P/L'].sum():,.2f}")
                    st.download_button("Download portfolio CSV",p.to_csv(index=False),"paper_portfolio_v10.csv","text/csv")
        except Exception as e:st.error(f"CSV processing error: {e}")

with tabs[5]:
    st.subheader("On-demand watchlist")
    watch=st.text_area("Symbols separated by comma/newline",value="RELIANCE.NS\nTCS.NS\nINFY.NS")
    threshold=st.slider("Minimum checklist score",0,6,4,key="watch_threshold")
    if st.button("Check watchlist"):
        rows=[]
        for s in [x.strip().upper() for x in watch.replace(",","\n").splitlines() if x.strip()][:50]:
            t=s if "." in s else s+(".NS" if market=="NSE" else ".BO")
            r=analyse(t,s,period)
            if r:
                m=r[1];m["Research flag"]="Meets chosen checklist threshold" if m["Score"]>=threshold else "Below chosen threshold";rows.append(m)
        if rows:
            w=pd.DataFrame(rows);st.dataframe(w,use_container_width=True,hide_index=True)
            st.download_button("Download watchlist CSV",w.to_csv(index=False),"watchlist_v10.csv","text/csv")
        else:st.info("No data returned.")
    st.caption("Manual checks only; no background monitoring or alerts.")

with tabs[6]:
    st.subheader("Company news and research exports")
    ns=st.text_input("News ticker",value="RELIANCE.NS",key="news_symbol")
    if st.button("Fetch available headlines"):
        try:
            news=yf.Ticker(ns.strip().upper()).news;items=[]
            for n in news[:10]:
                c=n.get("content",{}) if isinstance(n.get("content"),dict) else {}
                title=c.get("title") or n.get("title") or "Headline unavailable"
                url=(c.get("canonicalUrl") or {}).get("url") or n.get("link","")
                items.append({"Headline":title,"URL":url})
            st.dataframe(pd.DataFrame(items),use_container_width=True,hide_index=True)
            for x in items:
                if x["URL"]:st.markdown(f"- [{x['Headline']}]({x['URL']})")
        except Exception as e:st.warning(f"News unavailable: {e}")

with tabs[7]:
    st.subheader("Setup, AI configuration and coverage limits")
    st.markdown("""
**AI configuration (optional):** Add these values in Streamlit Community Cloud → app settings → Secrets. Never paste keys into `app.py`, GitHub, chat, or a public file.

```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4.1-mini"
```

Install dependencies from `requirements.txt`. AI explanations are optional and require an API account/key; without it, the rest of the app still works.

**All-stock coverage**
- NSE: attempts to load the official main-board equity list and, optionally, the official SME equity list when the app starts. You can refresh or upload the official CSV if the exchange blocks automated download.
- BSE: upload the current official BSE equity scrip-master CSV. The app uses the scrip code for `.BO` price-history lookup where available.
- A security master contains listed instruments, but not every symbol will have matching Yahoo Finance history. Some securities may be suspended, illiquid, new, delisted, SME, or unsupported by the data provider.
- Scanner runs in batches to avoid timeouts and provider rate limits. To cover the whole list, run multiple batches or search by symbol. "All listed" means the exchange master list, not a guarantee that every instrument can be analysed.

**Data and safety**
- Price, fundamental and news data are supplied by Yahoo Finance/yfinance and can be delayed, missing, incomplete, or mapped incorrectly.
- Fundamentals are shown only when available; no missing values are invented.
- Technical scores are checklist counts, not probabilities, predictions, or recommendations.
- Backtests are simplified and historical. They do not model all costs, taxes, liquidity effects, corporate actions, or survivorship bias.
- Educational and hypothetical paper-analysis only. No Zerodha or other broker integration, credentials, order placement, or automated trading.
""")


with tabs[8]:
    st.subheader("Company comparison and sector overview")
    compare_text=st.text_input("Compare 2–5 symbols (comma separated)",value="RELIANCE,TCS,INFY")
    if st.button("Compare companies"):
        symbols=[x.strip().upper() for x in compare_text.split(",") if x.strip()][:5]
        rows=[]
        for sym in symbols:
            ticker=sym if "." in sym else sym+(".NS" if market=="NSE" else ".BO")
            result=analyse(ticker,sym,period)
            if result:
                d,m=result;info=get_info(ticker)
                m["Company"]=info.get("longName",sym);m["Sector"]=info.get("sector","Unavailable")
                m["1-month change %"]=(d.Close.iloc[-1]/d.Close.iloc[-21]-1)*100 if len(d)>21 else np.nan
                rows.append(m)
        if rows:
            cmp=pd.DataFrame(rows)
            st.dataframe(cmp,use_container_width=True,hide_index=True)
            st.download_button("Download comparison CSV",cmp.to_csv(index=False),"company_comparison_v10.csv","text/csv")
        else: st.info("No comparison data was returned.")
    st.divider()
    st.subheader("Sector overview from loaded exchange universe")
    st.caption("Sector labels depend on available company metadata; unclassified securities are retained.")
    if not universe.empty:
        sector_batch=st.slider("Maximum symbols for sector overview",5,min(1000,max(5,len(universe))),min(50,max(5,len(universe))))
        if st.button("Build sector overview"):
            rows=[]
            for _,r in universe.head(sector_batch).iterrows():
                ticker=str(r["Yahoo ticker"])
                result=analyse(ticker,str(r["Symbol"]),period)
                if result:
                    d,m=result;info=get_info(ticker)
                    rows.append({"Symbol":r["Symbol"],"Sector":info.get("sector","Unclassified"),
                                 "Checklist score":m["Score"],
                                 "1-month change %":(d.Close.iloc[-1]/d.Close.iloc[-21]-1)*100 if len(d)>21 else np.nan})
            if rows:
                sd=pd.DataFrame(rows)
                sector=sd.groupby("Sector").agg(Companies=("Symbol","count"),Average_score=("Checklist score","mean"),Average_1m_change_pct=("1-month change %","mean")).reset_index()
                st.dataframe(sector,use_container_width=True,hide_index=True)
                st.bar_chart(sector.set_index("Sector")[["Average_1m_change_pct"]])
    st.caption("Sector summaries are descriptive, based on the subset scanned, and are not recommendations.")

