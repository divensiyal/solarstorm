#!/usr/bin/env bash
# Second pass: archive formats (SWPC warehouse tarballs, NCEI forecast archives).
set -u
OUT=fixtures/archive; mkdir -p "$OUT"
F=ftp://ftp.swpc.noaa.gov/pub/warehouse
N=https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports
c() { curl -sSL --connect-timeout 15 --max-time 120 -o "$2" "$1" -w "%{http_code} %{time_total}s %{size_download}B $1\n" || echo "FAILED $1"; }
for y in 1997 2019 2024; do
  for p in events SRS RSGA; do
    c "$F/$y/${y}_${p}.tar.gz" /tmp/${y}_${p}.tar.gz
    mkdir -p /tmp/x_${y}_${p} && tar -xzf /tmp/${y}_${p}.tar.gz -C /tmp/x_${y}_${p} 2>/dev/null
    find /tmp/x_${y}_${p} -type f | sort > "$OUT/${y}_${p}_members.txt"
    for m in $(find /tmp/x_${y}_${p} -type f | sort | sed -n '130p;131p'); do cp "$m" "$OUT/${y}_${p}_$(basename $m)"; done
  done
  c "$F/$y/${y}_DSD.txt" "$OUT/${y}_DSD.txt"
done
c "ftp://ftp.swpc.noaa.gov/pub/indices/old_indices/2026Q3_DSD.txt" "$OUT/2026Q3_DSD.txt"
c "ftp://ftp.swpc.noaa.gov/pub/warehouse/" "$OUT/warehouse_listing.txt"
for d in 3day_forecast geomag_forecast reports_solar_geophysical_activity daypre; do
  c "$N/$d/" "$OUT/ncei_${d}_index.html"
  c "$N/$d/2024/" "$OUT/ncei_${d}_2024_index.html"
done
c "ftp://ftp.swpc.noaa.gov/pub/forecasts/geomag_forecast/" "$OUT/swpc_geomag_forecast_listing.txt"
c "ftp://ftp.swpc.noaa.gov/pub/forecasts/three_day/" "$OUT/swpc_three_day_listing.txt"
ls -la "$OUT"
