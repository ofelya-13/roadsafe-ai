"""RoadSafe AI — presentation redesign. Uses the original fitted pipeline and codes."""
from pathlib import Path
import calendar
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="RoadSafe AI", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

INK = "#172B3B"
MUTED = "#627886"
TEAL = "#087F83"
NAVY = "#132B3A"
ORANGE = "#CA714B"
LIGHT = "#E1E9ED"

st.markdown("""
<style>
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#F3F6F7; color:#172B3B;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#132B3A;}
[data-testid="stSidebar"] * {color:#DBE9EC !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 10px; border-radius:9px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#254754;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#24525A;}
.block-container {max-width:1250px; padding:2rem 2.5rem 2rem;}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"],[data-testid="stMain"] [data-testid="stCaptionContainer"] {color:#172B3B;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {color:#627886;}
[data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-testid="stNumberInput"] input {background:#FFF;color:#172B3B;border-color:#D6E1E6;}
[data-testid="stMain"] [data-baseweb="select"] svg {fill:#627886;}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {background:#FFF;color:#172B3B;}
[data-baseweb="popover"] [role="option"] {color:#172B3B;}
[data-testid="stMain"] [data-testid="stSlider"] * {color:#172B3B;}
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {background:#FFF;border:1px solid #DDE6EA;border-radius:16px;}
[data-testid="stForm"] {padding:22px;}
button[kind="primary"], [data-testid="stBaseButton-primary"] {background:#087F83!important;border:1px solid #087F83!important;color:white!important;border-radius:9px;font-weight:650;}
button[kind="primary"] p,[data-testid="stBaseButton-primary"] p {color:white!important;}
[data-testid="stButton"] button {border-radius:9px; font-weight:650;}
[data-testid="stButton"] button p {color:inherit;}
[data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
[data-testid="stTabs"] [data-baseweb="tab"] {font-weight:600;color:#526B7B;}
[data-testid="stTabs"] [aria-selected="true"] {color:#087F83;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#087F83;}
.hero {
 position:relative;overflow:hidden;padding:32px 34px;background:linear-gradient(115deg,#132B3A 10%,#18565E 100%);
 border-radius:20px;min-height:220px;display:flex;align-items:center;margin-bottom:18px;
}
.hero::before {content:"";position:absolute;right:-67px;top:-142px;width:425px;height:425px;
 border:35px solid rgba(177,235,223,.13);border-radius:50%;box-shadow:0 0 0 49px rgba(177,235,223,.075),0 0 0 95px rgba(177,235,223,.045);}
.hero-content {position:relative;z-index:1;max-width:690px}
.hero .kicker {color:#A8DFD9;font-weight:700;font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;}
.hero h1 {color:#fff!important;font-size:clamp(2.1rem,4.4vw,3.45rem);line-height:1.08;margin:13px 0 12px;letter-spacing:-.045em;}
.hero p {color:#DBF0EC!important;font-size:1.04rem;line-height:1.6;margin:0;max-width:590px;}
.brand {display:flex;align-items:center;gap:12px;margin:14px 0 13px;}
.brand-mark {width:42px;height:42px;background:#B9E6DE;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:24px;}
.brand-title {font-size:1.23rem;font-weight:800;letter-spacing:-.025em;}
.brand-sub {font-size:.76rem;opacity:.74;}
.kpi {padding:19px 20px 17px;background:white;border:1px solid #DDE6EA;border-radius:15px;min-height:135px;}
.kpi-label {font-size:.83rem;font-weight:650;color:#627886;letter-spacing:.01em;}
.kpi-value {font-size:clamp(1.4rem,2.8vw,2.35rem);font-weight:800;color:#172B3B;line-height:1.25;margin-top:7px;letter-spacing:-.04em;}
.kpi-note {font-size:.79rem;color:#627886;margin-top:5px;}
.kpi-accent {color:#087F83;}
.page-label {text-transform:uppercase;color:#087F83;font-size:.76rem;font-weight:800;letter-spacing:.13em;margin-top:4px;}
.page-title {font-weight:800;font-size:2.15rem;color:#172B3B;letter-spacing:-.045em;line-height:1.13;margin:5px 0 7px;}
.page-sub {font-size:.97rem;color:#627886;margin-bottom:19px;max-width:785px;line-height:1.5;}
.card-title {font-weight:760;color:#172B3B;font-size:1.12rem;letter-spacing:-.02em;margin:2px 0 4px;}
.card-sub {color:#627886;font-size:.83rem;margin:0 0 10px;}
.note {color:#556F79;background:#E7F1F0;border-left:3px solid #087F83;border-radius:6px;padding:12px 15px;font-size:.84rem;line-height:1.55;}
.flow {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:6px 0;}
.flow-step {border:1px solid #DCE7EA;background:#F5F8F9;border-radius:10px;padding:12px;min-height:100px;}
.flow-step b {display:block;color:#087F83;font-size:.74rem;margin-bottom:6px;}
.flow-step strong {color:#172B3B;font-size:.9rem;display:block;margin-bottom:5px;}
.flow-step span {color:#627886;font-size:.76rem;}
.result {border:1px solid #C9E4DF;background:#EEF8F5;border-radius:15px;padding:20px;}
.result.severe {background:#FFF2E5;border-color:#E8C5A8;}
.result span {font-size:.85rem;color:#526B7B;font-weight:650;}
.result strong {display:block;font-size:2.2rem;color:#172B3B;letter-spacing:-.04em;margin-top:5px;}
.score-track {height:12px;border-radius:10px;background:#DCE6E9;overflow:hidden;margin:13px 0;}
.score-fill {height:100%;border-radius:10px;background:#087F83;}
.result.severe .score-fill {background:#CA714B;}
.footer-line {border-top:1px solid #DDE6EA;padding:1rem 0;color:#627886;font-size:.8rem;margin-top:20px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;}
@media(max-width:760px){.block-container{padding:1.25rem 1rem}.hero{padding:23px;min-height:190px}.flow{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi{min-height:110px;padding:14px}.page-title{font-size:1.75rem}}
</style>
""", unsafe_allow_html=True)

def markup(content):
    st.markdown(content, unsafe_allow_html=True)

def intro(section, title, subtitle):
    markup(f'<div class="page-label">{section}</div><div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>')

def card_title(title, subtitle=""):
    markup(f'<div class="card-title">{title}</div><div class="card-sub">{subtitle}</div>')

def metric(label, value, note="", accent=False):
    markup(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value {"kpi-accent" if accent else ""}">{value}</div><div class="kpi-note">{note}</div></div>')

def note(text):
    markup(f'<div class="note">{text}</div>')

def chart(data, spec):
    config = {
        "view": {"stroke": None},
        "axis": {"labelColor": MUTED, "titleColor": INK, "gridColor": "#E5EBEF",
                 "labelFontSize": 11, "titleFontSize": 11, "domain": False, "tickColor": LIGHT},
        "legend": {"labelColor": INK, "titleColor": INK, "labelFontSize": 11},
        "background": "white",
    }
    spec = {"config": config, "autosize": {"type": "fit", "contains": "padding"}, **spec}
    st.vega_lite_chart(data, spec, use_container_width=True, theme=None)

def bar(data, x, y, color=TEAL, *, height=255, sort=None, max_value=None, horizontal=False):
    quantitative = {"field": y, "type": "quantitative", "axis": {"title": y}}
    if max_value is not None:
        quantitative["scale"] = {"domain": [0, max_value]}
    nominal = {"field": x, "type": "nominal", "sort": sort, "axis": {"title": None, "labelAngle": 0}}
    chart(data, {"height": height, "mark": {"type": "bar", "color": color, "cornerRadiusEnd": 5},
          "encoding": {"x": quantitative if horizontal else nominal, "y": nominal if horizontal else quantitative,
                       "tooltip": [{"field": x, "type": "nominal"}, {"field": y, "type": "quantitative", "format": ".2f"}]}})

def donut():
    data=pd.DataFrame({"Severity":["Slight","Severe"],"Records":[74881,26644]})
    chart(data,{"height":220,"mark":{"type":"arc","innerRadius":58,"outerRadius":92,"cornerRadius":3,"padAngle":.02},
                "encoding":{"theta":{"field":"Records","type":"quantitative"},
                            "color":{"field":"Severity","type":"nominal","scale":{"domain":["Slight","Severe"],"range":[TEAL,ORANGE]},"legend":{"orient":"bottom","title":None}},
                            "tooltip":[{"field":"Severity"},{"field":"Records","type":"quantitative","format":","}]}})

def model_table():
    return pd.DataFrame({"Model":["Dummy","Logistic Regression","Decision Tree","Random Forest"],
        "Accuracy":[.7376,.7377,.5694,.5817],"Recall":[0,.0006,.5288,.5436],
        "Precision":[0,.75,.3113,.3234],"F1":[0,.0011,.3919,.4055],
        "ROC AUC":[.5,.5988,.5834,.6051],"AP":[.2624,.3363,.3222,.3425],
        "CV AP":[.2624,.3356,.3267,.3449]})

def ap_chart():
    data=model_table().melt(id_vars="Model",value_vars=["CV AP","AP"],var_name="Evaluation",value_name="Average Precision")
    data["Evaluation"]=data["Evaluation"].replace({"AP":"Test AP"})
    chart(data,{"height":200,"mark":{"type":"bar","cornerRadiusEnd":4},
                "encoding":{"y":{"field":"Model","type":"nominal","sort":["Dummy","Logistic Regression","Decision Tree","Random Forest"],"axis":{"title":None}},
                            "x":{"field":"Average Precision","type":"quantitative","scale":{"domain":[0,.40]}},
                            "yOffset":{"field":"Evaluation"},
                            "color":{"field":"Evaluation","type":"nominal","scale":{"domain":["CV AP","Test AP"],"range":[TEAL,"#A5C6CE"]},"legend":{"title":None,"orient":"bottom"}},
                            "tooltip":[{"field":"Model"},{"field":"Evaluation"},{"field":"Average Precision","type":"quantitative","format":".4f"}]}})

def confusion():
    data=pd.DataFrame({"Actual":["Slight","Slight","Severe","Severe"],
                       "Predicted":["Slight","Severe","Slight","Severe"],"Count":[8914,6062,2432,2897]})
    enc={"x":{"field":"Predicted","type":"nominal","sort":["Slight","Severe"],"axis":{"title":"Predicted class","orient":"bottom"}},
         "y":{"field":"Actual","type":"nominal","sort":["Slight","Severe"],"axis":{"title":"Actual class"}}}
    chart(data,{"height":250,"encoding":enc,"layer":[
        {"mark":{"type":"rect","cornerRadius":6,"stroke":"white","strokeWidth":3},"encoding":{"color":{"field":"Count","type":"quantitative","scale":{"domain":[0,10000],"range":["#EAF4F2","#087F83"]},"legend":None},"tooltip":[{"field":"Actual"},{"field":"Predicted"},{"field":"Count","format":","}]}},
        {"mark":{"type":"text","fontSize":21,"fontWeight":700},"encoding":{"text":{"field":"Count","format":","},"color":{"condition":{"test":"datum.Count > 5000","value":"white"},"value":INK}}}]})

PAGES=["Overview","Predict","Data dashboard","Model comparison","About"]
def go(page):
    st.session_state["page"]=page

with st.sidebar:
    markup('<div class="brand"><div class="brand-mark">🚦</div><div><div class="brand-title">RoadSafe AI</div><div class="brand-sub">Collision severity research</div></div></div>')
    st.divider()
    page=st.radio("Navigation",PAGES,key="page",label_visibility="collapsed")
    st.divider()
    st.caption("French University in Armenia")
    st.caption("Machine Learning · 2026–2027")
    st.markdown("**Ofelya Gizhlaryan**")
    st.caption("2025 STATS19 · Great Britain")
    st.markdown("[Research notebook](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing)")

if page=="Overview":
    markup('<div class="hero"><div class="hero-content"><div class="kicker">Road safety / machine learning</div><h1>Understanding collision severity.</h1><p>Explore 101,525 recorded collisions in Great Britain and investigate how road, environmental and temporal conditions relate to severe outcomes.</p></div></div>')
    cols=st.columns([1,1,2.25])
    cols[0].button("Try severity prediction",type="primary",use_container_width=True,on_click=go,args=("Predict",))
    cols[1].button("Explore the data",use_container_width=True,on_click=go,args=("Data dashboard",))
    st.write("")
    a,b,c,d=st.columns(4)
    with a: metric("Recorded collisions","101,525","2025 STATS19 data")
    with b: metric("Severe share","26.24%","Serious or fatal outcomes")
    with c: metric("Input features","15","Road, time and environment")
    with d: metric("Selected model","Random Forest","Highest validation AP",True)
    st.write("")
    left,right=st.columns([1,1.25])
    with left:
        with st.container(border=True):
            card_title("Collision severity distribution","Full dataset · 101,525 observations")
            donut()
            st.caption("74,881 slight · 26,644 severe")
    with right:
        with st.container(border=True):
            card_title("Model performance","Average Precision · training CV and held-out test")
            ap_chart()
            st.caption("Random Forest has the highest validation AP (0.3449).")
    with st.container(border=True):
        card_title("Research workflow","Independent data for final evaluation")
        markup('<div class="flow"><div class="flow-step"><b>01 · PREPARE</b><strong>STATS19 dataset</strong><span>Clean and engineer 15 features</span></div><div class="flow-step"><b>02 · TRAIN</b><strong>80% training set</strong><span>Five-fold stratified CV</span></div><div class="flow-step"><b>03 · SELECT</b><strong>Random Forest</strong><span>Highest validation AP</span></div><div class="flow-step"><b>04 · EVALUATE</b><strong>20% held-out test</strong><span>Independent performance</span></div></div>')
    note("Research prototype only. The model estimates severity conditional on a recorded injury collision, not the probability of a collision. It is not a road-safety or emergency decision system.")

elif page=="Predict":
    intro("Prediction","Explore a hypothetical collision","Configure road, environmental and time conditions to see the fitted Random Forest's severe-class score.")
    if not (ROOT/"codes.json").exists():
        st.error("Feature codes are missing. Keep codes.json beside app.py.")
    else:
        codes=json.loads((ROOT/"codes.json").read_text())
        defaults={"first_road_class":3,"road_type":6,"junction_detail":0,"junction_control":0,"pedestrian_crossing":0,"light_conditions":1,"weather_conditions":1,"road_surface_conditions":1,"carriageway_hazards":0,"urban_or_rural_area":1,"day_of_week":2}
        unknown={"road_type":9,"junction_detail":99,"junction_control":9,"pedestrian_crossing":99,"weather_conditions":9,"road_surface_conditions":9,"carriageway_hazards":99}
        fields={"first_road_class":"Road classification","road_type":"Road type","junction_detail":"Junction type","junction_control":"Junction control","pedestrian_crossing":"Pedestrian crossing","light_conditions":"Lighting","weather_conditions":"Weather","road_surface_conditions":"Road surface","carriageway_hazards":"Road hazards","urban_or_rural_area":"Area type","day_of_week":"Day of week"}
        values={}
        def coded(field):
            opts={int(k):v for k,v in codes[field].items() if int(k)!=-1 and int(k)!=unknown.get(field)}
            opts[-1]="Unknown / missing"
            if field=="carriageway_hazards": opts[0]="None recorded"
            keys=list(opts)
            val=st.selectbox(fields[field],keys,index=keys.index(defaults[field]),format_func=lambda k,o=opts:o[k],key="feature_"+field)
            values[field]=np.nan if val==-1 else val
        form_col,result_col=st.columns([1.72,1])
        with form_col:
            with st.form("prediction"):
                card_title("Road characteristics","Select the road and junction configuration")
                c1,c2=st.columns(2)
                with c1:
                    coded("first_road_class");coded("junction_detail");coded("pedestrian_crossing");coded("urban_or_rural_area")
                with c2:
                    coded("road_type");coded("junction_control")
                    values["speed_limit"]=st.selectbox("Speed limit (mph)",[20,30,40,50,60,70],index=1)
                st.divider()
                card_title("Environment & time","Set the circumstances recorded for the collision")
                c1,c2=st.columns(2)
                with c1: coded("light_conditions");coded("road_surface_conditions");coded("day_of_week")
                with c2: coded("weather_conditions");coded("carriageway_hazards");values["month"]=st.selectbox("Month",list(range(1,13)),format_func=lambda i:calendar.month_name[i])
                values["hour"]=st.slider("Hour (24-hour clock)",0,23,12)
                values["is_weekend"]=np.nan if pd.isna(values["day_of_week"]) else int(values["day_of_week"] in (1,7))
                submit=st.form_submit_button("Predict collision severity",type="primary",use_container_width=True)
        with result_col:
            with st.container(border=True):
                card_title("Model output","Random Forest · severe class")
                if submit:
                    st.session_state.pop("prediction_result",None)
                    try:
                        model=joblib.load(ROOT/"model.joblib")
                        frame=pd.DataFrame([values])[list(model.feature_names_in_)].astype(float)
                        score=float(model.predict_proba(frame)[0,list(model.classes_).index(1)])
                        pred=int(model.predict(frame)[0])
                        st.session_state["prediction_result"]=(score,pred)
                    except FileNotFoundError: st.error("model.joblib is missing. Keep the exported model beside app.py.")
                    except Exception as error: st.error("The model could not run. Check the installed package versions and model file.");st.caption(str(error))
                result=st.session_state.get("prediction_result")
                if result:
                    score,pred=result
                    percent=100*score
                    markup(f'<div class="result {"severe" if pred else ""}"><span>Predicted class</span><strong>{"Severe" if pred else "Slight"}</strong><div class="score-track"><div class="score-fill" style="width:{percent:.3f}%"></div></div><span>Severe-class score</span><strong>{percent:.1f}%</strong></div>')
                    st.caption("Output from the most recent submitted form. This is an uncalibrated model score, not a validated real-world probability.")
                else:
                    markup('<div class="result"><span>Waiting for inputs</span><strong>—</strong><div class="score-track"></div><span>Submit the form to see the model output.</span></div>')
                    st.caption("The result reflects the selected hypothetical collision conditions.")
                note("Not a collision-incidence prediction or an emergency decision tool.")
            with st.container(border=True):
                card_title("Held-out test performance")
                metric("Severe-class recall","54.36%","2,897 of 5,329 severe cases")
                metric("Average Precision","0.3425","Compared with 0.2624 baseline")

elif page=="Data dashboard":
    intro("Exploratory analysis","What the data reveals","Compare the severe share among recorded injury collisions. All condition-specific comparisons use the training set.")
    a,b,c=st.columns(3)
    with a: metric("Training observations","81,220","Stratified split · 80%")
    with b: metric("Rural severe share","30.7%","Urban: 23.9%",True)
    with c: metric("Severe share at 60 mph","36.3%","Posted speed limit")
    st.write("")
    l,r=st.columns([1.15,1])
    with l:
        with st.container(border=True):
            card_title("Severity by posted speed limit","Severe proportion (%) · mph")
            data=pd.DataFrame({"Speed limit":[20,30,40,50,60,70],"Severe proportion (%)":[22.4,24.8,27.4,29.8,36.3,25.2]})
            bar(data,"Speed limit","Severe proportion (%)",max_value=40)
    with r:
        with st.container(border=True):
            card_title("Area and lighting conditions","Severe proportion (%)")
            data=pd.DataFrame({"Condition":["Rural","Urban","Darkness, no lighting","Daylight"],"Severe proportion (%)":[30.7,23.9,35.5,25.4]})
            bar(data,"Condition","Severe proportion (%)",color="#35628A",max_value=40,horizontal=True,sort=["Rural","Urban","Darkness, no lighting","Daylight"])
    with st.container(border=True):
        card_title("Severity by hour of day","Severe proportion (%) · 24-hour clock")
        data=pd.DataFrame({"Hour":range(24),"Severe proportion (%)":[31.7,33.9,33.5,32.8,31.2,29.5,27.8,23.4,21.3,22.8,27,26.4,26.4,24.9,26.1,25.6,25.4,25.3,27.5,26.3,28.1,29.6,31.3,30.5]})
        chart(data,{"height":240,"mark":{"type":"line","color":TEAL,"strokeWidth":3,"point":{"size":35,"filled":True}},
                    "encoding":{"x":{"field":"Hour","type":"quantitative","scale":{"domain":[0,23]},"axis":{"tickMinStep":1}},
                                "y":{"field":"Severe proportion (%)","type":"quantitative","scale":{"domain":[0,40]}},"tooltip":[{"field":"Hour"},{"field":"Severe proportion (%)","format":".1f"}]}})
    note("These are observed associations conditional on recorded collisions. They do not measure traffic exposure, collision incidence, or causal effects.")

elif page=="Model comparison":
    intro("Model evaluation","Comparing predictive models","Performance on 20,305 held-out collisions; model selection was based on training cross-validation AP.")
    a,b,c,d=st.columns(4)
    with a: metric("Test AP","0.3425","Best ranking performance",True)
    with b: metric("ROC-AUC","0.6051","Modest discrimination")
    with c: metric("Severe recall","54.36%","Random Forest")
    with d: metric("Severe precision","32.34%","Random Forest")
    st.write("")
    l,r=st.columns([1,1])
    with l:
        with st.container(border=True):
            card_title("Average Precision","CV AP vs test AP")
            ap_chart()
    with r:
        with st.container(border=True):
            card_title("Random Forest confusion matrix","Actual vs predicted classification")
            confusion()
    with st.container(border=True):
        card_title("Complete model comparison","Default classification thresholds")
        df=model_table().set_index("Model")
        st.dataframe(df.round(4),use_container_width=True)
    with st.container(border=True):
        card_title("Permutation importance","Mean decrease in held-out AP after shuffling original features")
        data=pd.DataFrame({"Feature":["Road type","Urban / rural","Speed limit","Pedestrian crossing","Junction detail"],"Decrease in AP":[.016921,.014250,.008348,.006247,.005455]})
        bar(data,"Feature","Decrease in AP",height=235,horizontal=True,sort="-x")
    note("Accuracy alone is misleading: the majority-class baseline detects no severe collisions. Random Forest improves ranking and recall, but still misses many severe cases and has substantial false positives. Feature importance does not imply causation.")

else:
    intro("About the research","RoadSafe AI","An academic investigation of collision severity prediction using machine learning.")
    l,r=st.columns([1.45,1])
    with l:
        with st.container(border=True):
            card_title("Methodology")
            st.markdown("""- 2025 STATS19 collision-level dataset
- 15 final road, environment and temporal features
- Stratified 80/20 training and test split
- Five-fold cross-validation and GridSearchCV
- Random Forest selected by validation Average Precision
- Permutation importance for model interpretation""")
        with st.container(border=True):
            card_title("Limitations")
            st.markdown("""- One year of police-reported injury collisions.
- No traffic-exposure, driver-behavior or vehicle-level predictors.
- Limited discrimination and no external or temporal validation.
- Uncalibrated scores; no optimized operational threshold.""")
    with r:
        with st.container(border=True):
            card_title("Academic project","French University in Armenia · 2026–2027")
            st.markdown("**Ofelya Gizhlaryan**")
            st.caption("Computer Science and Applied Mathematics")
            st.markdown("**Academic supervisors**")
            st.write("Dr. Varazdat Avetisyan\n\nVaruzhan Baghdasaryan")
            st.markdown("[Official DfT dataset](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)\n\n[Google Colab notebook](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing)\n\n[GitHub repository](https://github.com/ofelya-13/roadsafe-ai)")
    note("For academic and educational use only. Not intended for emergency response or operational road-safety decisions.")

markup('<div class="footer-line"><span>RoadSafe AI · UFAR academic project</span><span>STATS19 2025 · Educational research prototype</span></div>')
