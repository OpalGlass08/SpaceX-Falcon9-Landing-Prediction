"""Run after installing: pip install pandas folium dash plotly.
Uses only IBM course data. Outputs a Folium map and serves a Dash app locally.
"""
import pandas as pd
import folium
from dash import Dash, dcc, html, Input, Output
import plotly.express as px

geo = pd.read_csv('spacex_launch_geo.csv')
df = pd.read_csv('spacex_launch_dash.csv')

m = folium.Map(location=[31, -97], zoom_start=4)
for site, g in geo.groupby('Launch Site'):
    lat, lon = g[['Lat', 'Long']].iloc[0]
    folium.Marker([lat, lon], popup=f'{site}: {len(g)} records').add_to(m)
for _, row in geo.iterrows():
    folium.CircleMarker([row['Lat'], row['Long']], radius=4,
        color='green' if row['class'] == 1 else 'red', fill=True,
        popup=f"Flight {row['Flight Number']}: {row['Landing Outcome']}").add_to(m)
m.save('SpaceX_Folium_Map.html')

app = Dash(__name__)
app.layout = html.Div([
    html.H2('SpaceX Launch Outcome Dashboard | IBM course data'),
    dcc.Dropdown(['ALL SITES'] + sorted(df['Launch Site'].unique()), 'ALL SITES', id='site'),
    dcc.RangeSlider(min=0, max=10000, step=500, value=[0,10000], id='mass'),
    dcc.Graph(id='pie'), dcc.Graph(id='scatter')
])
@app.callback(Output('pie','figure'), Output('scatter','figure'), Input('site','value'), Input('mass','value'))
def update(site, mass):
    x = df if site == 'ALL SITES' else df[df['Launch Site'] == site]
    x = x[x['Payload Mass (kg)'].between(*mass)]
    if x.empty:
        return px.pie(names=['No records'], values=[1], title='No matching records'), px.scatter(title='No matching records')
    p = px.pie(x, names='class', title='Landing class distribution')
    q = px.scatter(x, x='Payload Mass (kg)', y='class', color='Booster Version Category',
                   hover_data=['Flight Number','Orbit'], title='Payload vs landing class')
    return p, q
if __name__ == '__main__':
    app.run(debug=False)
