# Yaounde land-cover dashboard: builds a shareable static website in the folder "yaounde_dashboard"
# Run in OSGeo4W Shell from F:\QGIS_My_Lessons:   python dashboard.py
from osgeo import gdal
import numpy as np, matplotlib.pyplot as plt, json, os
gdal.UseExceptions()

OUT = "yaounde_dashboard"
os.makedirs(OUT, exist_ok=True)
layers = {}

def to_wgs84(src, name, resample="near"):
    ds = gdal.Warp(f"/vsimem/{name}.tif", src, dstSRS="EPSG:4326", resampleAlg=resample)
    gt = ds.GetGeoTransform(); w, h = ds.RasterXSize, ds.RasterYSize
    bounds = [[gt[3] + gt[5]*h, gt[0]], [gt[3], gt[0] + gt[1]*w]]   # [[south,west],[north,east]]
    return ds.ReadAsArray(), bounds

def save_png(name, rgba, bounds, label):
    plt.imsave(os.path.join(OUT, f"{name}.png"), rgba)
    layers[name] = {"file": f"{name}.png", "bounds": bounds, "label": label}

def hex2rgb(c):
    return [int(c[i:i+2], 16)/255 for i in (1, 3, 5)]

def class_png(src, name, colors, label, alpha=1.0):
    a, b = to_wgs84(src, name)
    rgba = np.zeros(a.shape + (4,))
    for code, col in colors.items():
        rgba[a == code] = hex2rgb(col) + [alpha]
    save_png(name, rgba, b, label)

# 1) true colour
tc, b = to_wgs84("yde_truecolor.tif", "tc", "bilinear")
rgba = np.dstack([tc[0], tc[1], tc[2], np.where(tc.sum(0) > 0, 255, 0)]).astype(np.uint8)
save_png("truecolor", rgba, b, "True colour (Sentinel-2)")

# 2) NDVI
nd, b = to_wgs84("yde_ndvi.tif", "ndvi", "bilinear")
rgba = plt.cm.RdYlGn(plt.Normalize(-0.1, 0.8)(nd))
rgba[nd < -1] = [0, 0, 0, 0]
save_png("ndvi", rgba, b, "NDVI")

# 3) class maps
rf_cols = {1: "#1a6b1a", 2: "#a6d96a", 3: "#d7191c", 4: "#2b83ba"}
class_png("yde_rf.tif", "rf", rf_cols, "Random Forest land cover")
class_png("yde_aoa.tif", "aoa", {0: "#ff69b4"}, "Outside AOA (pink)", alpha=0.85)
wc_cols = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000",
           60: "#b4b4b4", 80: "#0064c8", 90: "#0096a0"}
class_png("yde_worldcover.tif", "worldcover", wc_cols, "ESA WorldCover 2021")

# 4) statistics (original 10 m grids)
rf = gdal.Open("yde_rf.tif").ReadAsArray()
aoa = gdal.Open("yde_aoa.tif").ReadAsArray()
names = ["Tree", "Low vegetation", "Built-up / bare", "Water"]
km2_all = [float((rf == c).sum() * 100 / 1e6) for c in range(1, 5)]
km2_aoa = [float(((rf == c) & (aoa == 1)).sum() * 100 / 1e6) for c in range(1, 5)]
tot = max(sum(km2_all), 1e-9)
pct_aoa = 100 * float((aoa == 1).sum()) / max(float((rf > 0).sum()), 1)

# 5) write the web page
html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yaounde Land Cover Dashboard</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
 body{margin:0;font-family:Segoe UI,Arial,sans-serif;display:flex;height:100vh}
 #map{flex:2} #side{flex:1;min-width:300px;padding:16px;overflow:auto;background:#f7f7f7}
 .kpi{display:inline-block;background:#fff;border-radius:8px;padding:10px 14px;margin:4px;box-shadow:0 1px 3px #0002}
 .kpi b{font-size:22px;display:block} h2{margin:4px 0} small{color:#666}
 .lg span{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:middle;border:1px solid #0004}
 @media(max-width:800px){body{flex-direction:column}#map{height:60vh}}
</style></head><body>
<div id="map"></div>
<div id="side">
 <h2>Yaounde, Cameroon: Land Cover</h2>
 <small>Sentinel-2 L2A, 5 January 2026 &middot; Random Forest with Area of Applicability (Meyer &amp; Pebesma 2021)</small><br><br>
 <div class="kpi"><b>__TOTAL__ km&sup2;</b>mapped</div>
 <div class="kpi"><b>__AOA__%</b>inside AOA</div>
 <div class="kpi"><b>__BUILT__%</b>built-up / bare</div>
 <div class="kpi"><b>__TREE__%</b>tree cover</div>
 <h3>Legend</h3>
 <div class="lg"><span style="background:#1a6b1a"></span>Tree<br><span style="background:#a6d96a"></span>Low vegetation<br>
 <span style="background:#d7191c"></span>Built-up / bare<br><span style="background:#2b83ba"></span>Water<br>
 <span style="background:#ff69b4"></span>Outside AOA (prediction not reliable)</div>
 <h3>Area by class (km&sup2;)</h3><canvas id="bar"></canvas>
 <h3>Layer opacity</h3><input type="range" min="0" max="100" value="80" id="op" style="width:100%">
 <h3>About</h3>
 <small>Training labels sampled from ESA WorldCover 2021 in the western third of the scene; spatial cross-validation;
 AOA shows where the model is applicable. Demonstration product, not validated with field data.<br><br>
 Data: Copernicus Sentinel-2 (ESA) via AWS Earth Search (Element 84); ESA WorldCover 10 m 2021 v200
 (Zanaga et al. 2022). Built with GDAL, Python, Leaflet and Chart.js.</small>
</div>
<script>
const LAYERS = __LAYERS__;
const map = L.map('map');
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {attribution:'Imagery &copy; Esri'}).addTo(map);
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {attribution:'&copy; OpenStreetMap contributors'});
const ov = {};
for (const k in LAYERS) ov[LAYERS[k].label] = L.imageOverlay(LAYERS[k].file, LAYERS[k].bounds, {opacity:0.8});
ov["Random Forest land cover"].addTo(map);
L.control.layers({"Satellite (Esri)":sat, "OpenStreetMap":osm}, ov, {collapsed:false}).addTo(map);
L.control.scale().addTo(map);
map.fitBounds(LAYERS.rf.bounds);
document.getElementById('op').oninput = e => { for (const k in ov) ov[k].setOpacity(e.target.value/100); };
new Chart(document.getElementById('bar'), {type:'bar', data:{labels:__NAMES__, datasets:[
  {label:'All pixels', data:__ALL__, backgroundColor:['#1a6b1a','#a6d96a','#d7191c','#2b83ba']},
  {label:'Inside AOA', data:__INAOA__, backgroundColor:'#999'}]}});
</script></body></html>"""

html = (html.replace("__LAYERS__", json.dumps(layers))
            .replace("__NAMES__", json.dumps(names))
            .replace("__ALL__", json.dumps([round(v, 2) for v in km2_all]))
            .replace("__INAOA__", json.dumps([round(v, 2) for v in km2_aoa]))
            .replace("__TOTAL__", f"{tot:.0f}")
            .replace("__AOA__", f"{pct_aoa:.0f}")
            .replace("__BUILT__", f"{100*km2_all[2]/tot:.0f}")
            .replace("__TREE__", f"{100*km2_all[0]/tot:.0f}"))
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
print(f"Saved website in folder '{OUT}'  (open {OUT}\\index.html)")
