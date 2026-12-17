import os,json,sqlite3
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
P='/mnt/data/'
d=pd.read_csv(P+'dataset_part_2.csv'); f=pd.read_csv(P+'dataset_part_3.csv'); dash=pd.read_csv(P+'spacex_launch_dash.csv');geo=pd.read_csv(P+'spacex_launch_geo.csv');web=pd.read_csv(P+'spacex_web_scraped.csv')
d['Year']=pd.to_datetime(d.Date).dt.year
print('CLASS',d.Class.value_counts().to_dict(),'SITE',d.groupby('LaunchSite').Class.agg(['count','sum','mean']).round(3).to_dict('index'))
print('DASH',dash['class'].value_counts().to_dict(),'web',len(web),'features',f.shape)
print('MISMATCH',d.loc[d.Outcome.str.startswith('True Ocean',na=False),['FlightNumber','Outcome','Class']].to_string(index=False))
# plot helpers
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def save(n):plt.tight_layout();plt.savefig(P+n+'.png',dpi=160,bbox_inches='tight');plt.close()
fig,ax=plt.subplots(figsize=(10,5));p=d.groupby('LaunchSite').Class.agg(['sum','count']);ax.bar(p.index,p['count'],color='#A4C4D8',label='All launches');ax.bar(p.index,p['sum'],color='#147E91',label='Class=1');ax.set_ylabel('Launches');ax.set_title('Launch records and positive landing class by site');ax.legend();save('space_sites')
fig,ax=plt.subplots(figsize=(10,5));q=d.groupby('Orbit').Class.agg(['mean','count']).sort_values('mean');ax.barh(q.index,q['mean']*100,color='#147E91');ax.set_xlim(0,105);ax.set_xlabel('Positive landing class (%)');ax.set_title('Class=1 proportion by orbit (sample sizes shown)');[ax.text(v*100+1,i,f'n={n}',va='center') for i,(v,n) in enumerate(zip(q['mean'],q['count']))];save('space_orbit')
fig,ax=plt.subplots(figsize=(10,5));ax.scatter(d.FlightNumber,d.LaunchSite,c=d.Class,cmap='coolwarm',alpha=.75);ax.set_xlabel('Flight number');ax.set_ylabel('Launch site');ax.set_title('Flight number vs launch site (color: landing class)');save('space_flight_site')
fig,ax=plt.subplots(figsize=(10,5));ax.scatter(d.PayloadMass,d.LaunchSite,c=d.Class,cmap='coolwarm',alpha=.8);ax.set_xlabel('Payload mass (kg)');ax.set_title('Payload vs launch site (color: landing class)');save('space_payload_site')
fig,ax=plt.subplots(figsize=(10,5));ax.scatter(d.FlightNumber,d.Orbit,c=d.Class,cmap='coolwarm',alpha=.8);ax.set_xlabel('Flight number');ax.set_title('Flight number vs orbit (color: landing class)');save('space_flight_orbit')
fig,ax=plt.subplots(figsize=(10,5));ax.scatter(d.PayloadMass,d.Orbit,c=d.Class,cmap='coolwarm',alpha=.8);ax.set_xlabel('Payload mass (kg)');ax.set_title('Payload mass vs orbit (color: landing class)');save('space_payload_orbit')
fig,ax=plt.subplots(figsize=(10,5));annual=d.groupby('Year').Class.agg(['mean','count']);ax.plot(annual.index,annual['mean']*100,marker='o',color='#147E91');ax.set_ylim(0,105);ax.set_ylabel('Class=1 proportion (%)');ax.set_title('Annual positive landing class rate');ax.grid(alpha=.2);save('space_year')
# SQL against scraped data, preserving launch outcome distinct from landing outcome
con=sqlite3.connect(':memory:');web.to_sql('launches',con,index=False)
queries={
'Launch sites':'''SELECT DISTINCT "Launch site" FROM launches ORDER BY 1''',
'CCA records':'''SELECT "Flight No.", "Launch site", Payload FROM launches WHERE "Launch site" LIKE 'CCA%' LIMIT 5''',
'NASA payload':'''SELECT "Customer", "Payload mass" FROM launches WHERE "Customer" LIKE '%NASA%' LIMIT 12''',
'F9 v1.1':'''SELECT "Version Booster", "Payload mass" FROM launches WHERE "Version Booster" LIKE 'F9 v1.1%' LIMIT 12''',
'First ground landing':'''SELECT Date, "Flight No." FROM launches WHERE "Booster landing" LIKE '%Success%' ORDER BY "Flight No." LIMIT 1''',
'Outcomes':'''SELECT TRIM("Launch outcome") AS outcome, COUNT(*) AS n FROM launches GROUP BY TRIM("Launch outcome")''',
'Landing ranks':'''SELECT "Booster landing",COUNT(*) n FROM launches WHERE "Flight No."<=32 GROUP BY "Booster landing" ORDER BY n DESC'''}
res={k:pd.read_sql_query(v,con).to_dict('records') for k,v in queries.items()}
# robust numeric payload from scraped data
web['payload_kg']=pd.to_numeric(web['Payload mass'].astype(str).str.replace(',','',regex=False).str.extract(r'(\d+(?:\.\d+)?)')[0],errors='coerce')
res['NASA payload total kg']=float(web.loc[web.Customer.str.contains('NASA',case=False,na=False),'payload_kg'].sum())
res['F9 v1.1 mean kg']=float(web.loc[web['Version Booster'].str.startswith('F9 v1.1',na=False),'payload_kg'].mean())
res['Max payload kg']=float(web.payload_kg.max())
res['Drone successful 4-6t']=web.loc[web['Booster landing'].str.contains('Success',na=False)&web.payload_kg.between(4000,6000,inclusive='neither'),['Version Booster','Payload mass']].head(12).to_dict('records')
res['2015 failed landings']=web.loc[web.Date.str.contains('2015',na=False)&web['Booster landing'].str.contains('Failure',na=False),['Date','Version Booster','Launch site']].to_dict('records')
with open(P+'SpaceX_SQL_results.json','w') as fp:json.dump(res,fp,indent=2)
# Model exact course dataset_part_3 features aligned row-by-row with 90-row dataset_part_2
X=f.drop(columns=['FlightNumber']).astype(float);y=d.Class.astype(int)
assert len(X)==len(y)==90
xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=42)
models={
'Logistic Regression':(Pipeline([('scale',StandardScaler()),('model',LogisticRegression(max_iter=3000))]),{'model__C':[.01,.1,1,10]}),
'SVM':(Pipeline([('scale',StandardScaler()),('model',SVC())]),{'model__C':[.1,1,10],'model__kernel':['rbf','linear']}),
'Decision Tree':(DecisionTreeClassifier(random_state=42),{'max_depth':[2,3,5,None],'min_samples_leaf':[1,3,5]}),
'KNN':(Pipeline([('scale',StandardScaler()),('model',KNeighborsClassifier())]),{'model__n_neighbors':[3,5,7,9]})}
results=[];predictions={}
for name,(model,grid) in models.items():
 search=GridSearchCV(model,grid,cv=cv,scoring='accuracy',n_jobs=1);search.fit(xtr,ytr);pred=search.predict(xte)
 results.append({'Model':name,'CV_accuracy':round(float(search.best_score_),4),'Test_accuracy':round(float(accuracy_score(yte,pred)),4),'Best_params':str(search.best_params_)})
 predictions[name]=pred
r=pd.DataFrame(results).sort_values(['Test_accuracy','CV_accuracy'],ascending=False);r.to_csv(P+'SpaceX_model_results.csv',index=False)
fig,ax=plt.subplots(figsize=(10,5));ax.barh(r.Model[::-1],r.Test_accuracy[::-1],color='#147E91');ax.set_xlim(0,1.05);ax.set_xlabel('Held-out test accuracy');ax.set_title('Four classifiers: 18-record stratified test set');[ax.text(v+.01,i,f'{v:.1%}',va='center') for i,v in enumerate(r.Test_accuracy[::-1])];save('space_models')
best=r.iloc[0].Model;cm=confusion_matrix(yte,predictions[best],labels=[0,1]);fig,ax=plt.subplots(figsize=(6,5));ax.imshow(cm,cmap='Blues');ax.set_xticks([0,1],['Predicted 0','Predicted 1']);ax.set_yticks([0,1],['Actual 0','Actual 1']);ax.set_title('Confusion matrix: '+best);[ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20) for i in range(2) for j in range(2)];save('space_confusion')
# Folium and Plotly Dash deliverables
try:
 import folium
 m=folium.Map(location=[31,-98],zoom_start=4)
 for site,g in geo.groupby('Launch Site'):
  lat,lon=g[['Lat','Long']].iloc[0];folium.CircleMarker([lat,lon],radius=9,popup=f'{site}: {len(g)} launches',color='#0f7992',fill=True).add_to(m)
 for _,row in geo.iterrows():
  folium.CircleMarker([row.Lat,row.Long],radius=3,color='green' if row['class']==1 else 'red',fill=True,fill_opacity=.5,popup=f"Flight {row['Flight Number']}: {row['Landing Outcome']}").add_to(m)
 m.save(P+'SpaceX_Folium_Map.html')
except Exception as e:print('FOLIUM',e)
try:
 import plotly.express as px
 fig=px.scatter(d,x='PayloadMass',y='Class',color='LaunchSite',hover_data=['FlightNumber','Orbit'],title='Payload vs landing class by site');fig.write_html(P+'SpaceX_Interactive_Dashboard.html')
except Exception as e:print('PLOTLY',e)
summary={'records':len(d),'positive':int(y.sum()),'sites':d.LaunchSite.value_counts().to_dict(),'annual':annual.round(4).reset_index().to_dict('records'),'best_model':best,'best_accuracy':float(r.iloc[0].Test_accuracy),'confusion_matrix':cm.tolist(),'source_note':'Course dataset_part_2.csv; binary Class follows IBM course labeling; not all Class=1 represent a physical ground/drone-ship landing.'}
json.dump(summary,open(P+'SpaceX_analysis_summary.json','w'),indent=2)
print('SUMMARY',summary);print('MODELS',r.to_string(index=False))
