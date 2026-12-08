"""
Radari PNG -> clouds.txt: palju väikeseid pilvi täpselt sinna, kus radar näeb sadu.

Erinevalt make_blobs.py-st (üks pilv linna kohta) jagab see skript Eesti kaardi ruutudeks
(CELL_KM) ja teeb pilve ainult nendesse ruutudesse, kus sajab. Pilve suurus sõltub sellest,
kui suur osa ruudust sajab, ja Precipitation sellest, kui tugevalt sajab.

Loeb out_radar/meta.json + radar_*.png (radar2png.py väljund), kirjutab:
  out_radar/clouds.txt    UE jaoks:  X;Y;Scale;Precipitation;CloudCover|X;Y;...|...
                          X, Y = Unreali maailmakoordinaadid (cm), kohe kasutatavad Spawn Actor'is
  out_radar/clouds.json   sama info + lat/lon, silumiseks

KALIBREERIMINE (üks kord):
  Vaata UE-s ülaltvaates, kus kaardil on Tallinn ja Rakvere (sildid on kaardil näha).
  Pane sinna ajutiselt mõni actor (nt Empty Actor), loe Details paneelist Location X ja Y
  ning kirjuta need allpool CALIBRATION-isse. Kahest punktist piisab: skript arvutab
  kaardi nihke, mõõtkava ja pöörde. Kui lisad kolmanda linna, tehakse täpsem sobitus.

pip install numpy pillow pyproj
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "out_radar"

# ---- KALIBREERIMINE: linnade asukoht Unreali kaardil (Location X, Y Details paneelist) ----
# Mõõdetud Main.umap'is 08.12.2026 (BP_WeatherBlob lohistatud linnade siltide peale).
CALIBRATION = {
    #  nimi       lat      lon       UE X     UE Y
    "Tallinn": (59.437, 24.754,    330.0,  -1570.0),
    "Rakvere": (59.346, 26.355,   1830.0,  -1160.0),
}

# ---- Seaded ----
CELL_KM = 12.0           # ruudu külg km-des; väiksem = rohkem ja väiksemaid pilvi
MAX_CLOUDS = 120         # rohkem pilvi ei tehta (jõudlus); vajadusel suurendatakse ruutu
RAIN_THRESHOLD = 0.5     # mm/h, sellest alates loeme piksli "sajab"
MIN_SHARE = 0.35         # ruut saab pilve, kui vähemalt see osa ruudust sajab
MAX_RAIN = 10.0          # mm/h, millest alates Precipitation = 1
CLOUD_BASE_KM = 60.0     # mitu km läbimõõdus on pilv, kui Scale = 1 (sobita NS_Clouds suurusega)
# Ala, mille kohta pilvi tehakse (terve Eesti + väike varu).
AREA = (21.5, 57.4, 28.4, 59.9)  # lon_min, lat_min, lon_max, lat_max


def to_metric(lat, lon):
    """lat/lon -> meetrid (L-EST97, EPSG:3301), et kaugused oleksid igal pool õiged."""
    try:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", "EPSG:3301", always_xy=True)
        e, n = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
        return np.asarray(e), np.asarray(n)
    except ImportError:  # varuvariant ilma pyprojita (viga Eesti piires paar km)
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        return (lon - 24.0) * 111320 * math.cos(math.radians(58.6)), (lat - 58.6) * 110570


def fit_calibration():
    """(E, N) meetrid -> (UE X, UE Y).
    2 punkti: sarnasusteisendus (nihe + mõõtkava + pööre; UE ülaltvaates on Y lõuna pool,
    seega peegeldus põhja-lõuna suunas). 3+ punkti: üldine afiinteisendus."""
    pts = list(CALIBRATION.values())
    if len(pts) < 2:
        raise SystemExit("CALIBRATION vajab vähemalt kahte linna")
    e, n = to_metric([p[0] for p in pts], [p[1] for p in pts])
    ue = np.array([[p[2], p[3]] for p in pts], float)
    if len(pts) == 2:
        zm = e - 1j * n                       # peegeldus: põhi -> -Y
        zu = ue[:, 0] + 1j * ue[:, 1]
        a = (zu[1] - zu[0]) / (zm[1] - zm[0])
        b = zu[0] - a * zm[0]
        # kirjuta maatriksina, et ülejäänud kood oleks sama: [E, N, 1] @ M
        M = np.array([[a.real, a.imag], [a.imag, -a.real], [b.real, b.imag]])
    else:
        A = np.column_stack([e, n, np.ones(len(pts))])
        M, *_ = np.linalg.lstsq(A, ue, rcond=None)   # 3x2
    ue_per_m = math.sqrt(abs(np.linalg.det(M[:2, :])))
    return M, ue_per_m * 1000.0


def decode(png_path, max_rate):
    px = np.asarray(Image.open(png_path).convert("RGBA"))
    rate = np.expm1(px[..., 0] / 255.0 * math.log1p(max_rate))
    covered = px[..., 1] > 127
    return rate, covered


def cloud_cells(rate, covered, bounds, size, cell_km):
    lon_min, lat_min, lon_max, lat_max = bounds
    w, h = size
    a_lon0, a_lat0, a_lon1, a_lat1 = AREA
    km_y = (lat_max - lat_min) / h * 111.32
    km_x = (lon_max - lon_min) / w * 111.32 * math.cos(math.radians(58.6))
    step_y = max(1, round(cell_km / km_y))
    step_x = max(1, round(cell_km / km_x))
    c0 = int((a_lon0 - lon_min) / (lon_max - lon_min) * w)
    c1 = int((a_lon1 - lon_min) / (lon_max - lon_min) * w)
    r0 = int((lat_max - a_lat1) / (lat_max - lat_min) * h)
    r1 = int((lat_max - a_lat0) / (lat_max - lat_min) * h)

    cells = []
    for r in range(max(0, r0), min(h, r1), step_y):
        for c in range(max(0, c0), min(w, c1), step_x):
            cov = covered[r:r + step_y, c:c + step_x]
            if cov.sum() < cov.size * 0.5:
                continue
            rr = rate[r:r + step_y, c:c + step_x][cov]
            wet = rr >= RAIN_THRESHOLD
            share = float(wet.mean())
            if share < MIN_SHARE:
                continue
            # pilve keskpunkt = sajualade raskuskese ruudus (mitte ruudu keskpunkt)
            ys, xs = np.nonzero((rate[r:r + step_y, c:c + step_x] >= RAIN_THRESHOLD) & cov)
            cy, cx = r + ys.mean() + 0.5, c + xs.mean() + 0.5
            lat = lat_max - cy / h * (lat_max - lat_min)
            lon = lon_min + cx / w * (lon_max - lon_min)
            mm = float(rr[wet].mean())
            cells.append({
                "lat": round(lat, 4), "lon": round(lon, 4),
                "share": share, "mm": mm,
            })
    return cells


def main():
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    bounds, size = meta["bounds"], meta["size"]
    max_rate = float(meta["encoding"]["R"].split("ln(")[1].split(")")[0]) - 1

    observed = [f for f in meta["frames"] if f["kind"] == "observed" and (OUT / f["url"]).exists()]
    if not observed:
        raise SystemExit("Ühtegi vaatluskaadrit ei leitud. Käivita enne radar2png.py")
    frame = observed[-1]
    rate, covered = decode(OUT / frame["url"], max_rate)

    cell_km = CELL_KM
    cells = cloud_cells(rate, covered, bounds, size, cell_km)
    while len(cells) > MAX_CLOUDS:          # liiga palju -> suuremad ruudud
        cell_km *= 1.3
        cells = cloud_cells(rate, covered, bounds, size, cell_km)

    M, ue_per_km = fit_calibration()
    clouds = []
    if cells:
        e, n = to_metric([c["lat"] for c in cells], [c["lon"] for c in cells])
        xy = np.column_stack([e, n, np.ones(len(cells))]) @ M
        for c, (x, y) in zip(cells, xy):
            diameter_km = cell_km * math.sqrt(c["share"])      # pindala ~ sajuosa
            clouds.append({
                "X": round(float(x), 1), "Y": round(float(y), 1),
                "Scale": round(diameter_km / CLOUD_BASE_KM, 3),
                "Precipitation": round(min(1.0, math.log1p(c["mm"]) / math.log1p(MAX_RAIN)), 3),
                "CloudCover": round(min(1.0, 0.2 + c["share"] * 0.8), 3),
                "RainMmH": round(c["mm"], 2),
                "lat": c["lat"], "lon": c["lon"],
            })

    (OUT / "clouds.json").write_text(json.dumps({
        "timestamp": frame["timestamp"], "cell_km": round(cell_km, 2),
        "ue_units_per_km": round(ue_per_km, 3), "clouds": clouds,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    # UE: Parse Into Array "|" -> iga pilv -> Parse Into Array ";"
    #   [0] X  [1] Y  [2] Scale  [3] Precipitation  [4] CloudCover
    txt = "|".join(f"{c['X']:.1f};{c['Y']:.1f};{c['Scale']:.3f};{c['Precipitation']:.3f};{c['CloudCover']:.3f}"
                   for c in clouds)
    (OUT / "clouds.txt").write_text(txt, encoding="utf-8")
    print(f"clouds.txt: {len(clouds)} pilve, ruut {cell_km:.1f} km, kaader {frame['timestamp']}")


if __name__ == "__main__":
    main()
