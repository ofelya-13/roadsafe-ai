import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
from pathlib import Path
ROOT=Path(__file__).parent
st.set_page_config(page_title='RoadSafe AI',page_icon='🚘',layout='wide')
st.title('RoadSafe AI')
st.caption('Great Britain · Road collision severity · 2025 research prototype')
st.warning('Educational prototype. Estimates severity conditional on a reported injury collision, not the chance of a collision. Not for safety decisions.')
page=st.sidebar.radio('Explore',['Overview','Predict','Data dashboard','Model comparison','About'])
if page=='Overview':
 st.header('Understanding road collision severity')
 a,b,c=st.columns(3); a.metric('Reported collisions','101,525'); b.metric('Severe collisions','26.24%'); c.metric('Best model','Random Forest')
 st.write('A comparative machine learning study of road, environmental and temporal characteristics. Explore the training data and test the fitted model.')
 st.info('Random Forest test ROC-AUC: 0.6051. Predictive discrimination is limited.')
elif page=='Predict':
 st.header('Collision conditions')
 codes=json.loads((ROOT/'codes.json').read_text()); values={}; defaults={'first_road_class':3,'road_type':6,'junction_detail':0,'junction_control':0,'pedestrian_crossing':0,'light_conditions':1,'weather_conditions':1,'road_surface_conditions':1,'carriageway_hazards':0,'urban_or_rural_area':1,'day_of_week':2}
 unknown={'road_type':9,'junction_detail':99,'junction_control':9,'pedestrian_crossing':99,'weather_conditions':9,'road_surface_conditions':9,'carriageway_hazards':99}
 with st.form('prediction'):
  cols=st.columns(3)
  for i,(f,m) in enumerate(codes.items()):
   opts={int(k):v for k,v in m.items() if int(k)!=-1 and int(k)!=unknown.get(f)}; opts[-1]='Unknown / missing'
   if f=='carriageway_hazards': opts[0]='None recorded'
   with cols[i%3]:
    keys=list(opts); val=st.selectbox(f.replace('_',' ').title(),keys,index=keys.index(defaults[f]),format_func=lambda k,o=opts:o[k]); values[f]=np.nan if val==-1 else val
  with cols[0]: values['speed_limit']=st.selectbox('Speed limit (mph)',[20,30,40,50,60,70],index=1)
  with cols[1]: values['month']=st.selectbox('Month',list(range(1,13)))
  with cols[2]: values['hour']=st.slider('Hour (24-hour clock)',0,23,12)
  values['is_weekend']=np.nan if pd.isna(values['day_of_week']) else int(values['day_of_week'] in (1,7))
  submit=st.form_submit_button('Predict severity',type='primary')
 if submit:
  if not (ROOT/'model.joblib').exists(): st.error('Model not installed. Add model.joblib exported from the project notebook.')
  else:
   try:
    model=joblib.load(ROOT/'model.joblib'); frame=pd.DataFrame([values])[list(model.feature_names_in_)].astype(float); score=float(model.predict_proba(frame)[0,list(model.classes_).index(1)]); pred=int(model.predict(frame)[0]); st.metric('Model classification','Severe' if pred else 'Slight'); st.metric('Severe class score',f'{score:.1%}'); st.progress(score); st.caption('Uncalibrated model score; not a validated real-world probability. Missing inputs are handled by the fitted pipeline.')
   except Exception as e: st.error(f'Model could not run: {e}')
elif page=='Data dashboard':
 st.header('Exploratory analysis · training set')
 st.bar_chart(pd.DataFrame({'mph':[20,30,40,50,60,70],'Severe proportion (%)':[22.4,24.8,27.4,29.8,36.3,25.2]}).set_index('mph'))
 st.bar_chart(pd.DataFrame({'Area':['Urban','Rural'],'Severe proportion (%)':[23.9,30.7]}).set_index('Area'))
 st.line_chart(pd.DataFrame({'Hour':range(24),'Severe proportion (%)':[31.7,33.9,33.5,32.8,31.2,29.5,27.8,23.4,21.3,22.8,27,26.4,26.4,24.9,26.1,25.6,25.4,25.3,27.5,26.3,28.1,29.6,31.3,30.5]}).set_index('Hour'))
 st.caption('Observed associations, not causal effects or collision incidence.')
elif page=='Model comparison':
 st.header('Held-out test performance')
 df=pd.DataFrame({'Model':['Dummy','Logistic Regression','Decision Tree','Random Forest'],'Accuracy':[.7376,.7377,.5694,.5817],'Recall':[0,.0006,.5288,.5436],'Precision':[0,.75,.3113,.3234],'F1':[0,.0011,.3919,.4055],'ROC AUC':[.5,.5988,.5834,.6051],'AP':[.2624,.3363,.3222,.3425]}).set_index('Model'); st.dataframe(df); st.bar_chart(df[['Accuracy','Recall','AP']]); st.subheader('Random Forest confusion matrix'); st.dataframe(pd.DataFrame([[8914,6062],[2432,2897]],index=['Actual slight','Actual severe'],columns=['Predicted slight','Predicted severe'])); st.subheader('Permutation importance'); st.bar_chart(pd.Series({'Road type':.016921,'Urban/rural':.014250,'Speed limit':.008348,'Pedestrian crossing':.006247,'Junction detail':.005455},name='Decrease in AP'))
else:
 st.header('Methodology and limitations'); st.write('Stratified 80/20 split; five-fold stratified cross-validation; GridSearchCV optimized average precision. Random Forest selected using training cross-validation. One year of reported injury collisions; limited discrimination; no causal interpretation or external validation.'); st.markdown('[Official Department for Transport data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)')
