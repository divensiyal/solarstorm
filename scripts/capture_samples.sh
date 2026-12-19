#!/usr/bin/env bash
# Captures real samples of every upstream data product into fixtures/ so parsers
# and tests are written against real payloads (not guesses).
set -u
OUT=fixtures
mkdir -p "$OUT/raw" "$OUT/headers"
fetch() {  # name url [maxbytes]
  local name="$1" url="$2" max="${3:-0}"
  curl -sSL --connect-timeout 10 --max-time 40 -w "%{http_code} %{time_total}s %{size_download}B " -D "$OUT/headers/$name.txt" -o "$OUT/raw/$name" "$url" \
    -H 'Origin: https://divensiyal.github.io' || echo "FAILED $url" >> "$OUT/failures.txt"
  if [ "$max" != "0" ] && [ -f "$OUT/raw/$name" ]; then
    head -c "$max" "$OUT/raw/$name" > "$OUT/raw/$name.tmp" && mv "$OUT/raw/$name.tmp" "$OUT/raw/$name"
  fi
  echo " <- $name"; echo "$(wc -c < "$OUT/raw/$name" 2>/dev/null || echo 0) $url" >> "$OUT/index.txt"
}
S=https://services.swpc.noaa.gov
fetch swpc_json_index.html            "$S/json/"
fetch swpc_json_rtsw_index.html       "$S/json/rtsw/"
fetch swpc_json_goes_primary.html     "$S/json/goes/primary/"
fetch swpc_products_index.html        "$S/products/"
fetch swpc_text_index.html            "$S/text/"
fetch swpc_images_index.html          "$S/images/"
fetch swpc_suvi_index.html            "$S/images/animations/suvi/primary/"
fetch swpc_scn_examples.html          "$S/text/scn/fy26-03/"
fetch rtsw_mag_1m.json                "$S/json/rtsw/rtsw_mag_1m.json"
fetch rtsw_wind_1m.json               "$S/json/rtsw/rtsw_wind_1m.json"
fetch rtsw_ephemerides_1h.json        "$S/json/rtsw/rtsw_ephemerides_1h.json" 20000
fetch noaa-planetary-k-index.json     "$S/products/noaa-planetary-k-index.json"
fetch noaa-planetary-k-index-forecast.json "$S/products/noaa-planetary-k-index-forecast.json"
fetch planetary_k_index_1m.json       "$S/json/planetary_k_index_1m.json"
fetch noaa-scales.json                "$S/products/noaa-scales.json"
fetch xrays-1-day.json                "$S/json/goes/primary/xrays-1-day.json"
fetch xray-flares-7-day.json          "$S/json/goes/primary/xray-flares-7-day.json"
fetch xray-flares-latest.json         "$S/json/goes/primary/xray-flares-latest.json"
fetch xray-background-7-day.json      "$S/json/goes/primary/xray-background-7-day.json"
fetch integral-protons-1-day.json     "$S/json/goes/primary/integral-protons-1-day.json"
fetch solar_probabilities.json        "$S/json/solar_probabilities.json"
fetch solar_regions.json              "$S/json/solar_regions.json" 
fetch f107_cm_flux.json               "$S/json/f107_cm_flux.json"
fetch 10cm-flux-30-day.json           "$S/products/10cm-flux-30-day.json"
fetch summary_10cm-flux.json          "$S/products/summary/10cm-flux.json"
fetch summary_solar-wind-speed.json   "$S/products/summary/solar-wind-speed.json"
fetch summary_solar-wind-mag-field.json "$S/products/summary/solar-wind-mag-field.json"
fetch kyoto-dst.json                  "$S/products/kyoto-dst.json"
fetch ovation_aurora_latest.json      "$S/json/ovation_aurora_latest.json"
fetch edited_events.json              "$S/json/edited_events.json"
fetch 45-day-forecast.json            "$S/json/45-day-forecast.json"
fetch alerts.json                     "$S/products/alerts.json" 30000
fetch predicted_fredericksburg_a_index.json "$S/json/predicted_fredericksburg_a_index.json"
fetch sunspot_report.json             "$S/json/sunspot_report.json" 30000
fetch 3-day-forecast.txt              "$S/text/3-day-forecast.txt"
fetch 3-day-geomag-forecast.txt       "$S/text/3-day-geomag-forecast.txt"
fetch daily-solar-indices.txt         "$S/text/daily-solar-indices.txt"
fetch daily-geomagnetic-indices.txt   "$S/text/daily-geomagnetic-indices.txt"
fetch discussion.txt                  "$S/text/discussion.txt"
fetch sgarf.txt                       "$S/text/sgarf.txt"
fetch srs.txt                         "$S/text/srs.txt"
fetch solar-geophysical-event-reports.txt "$S/text/solar-geophysical-event-reports.txt"
F=ftp://ftp.swpc.noaa.gov/pub
fetch warehouse_index.html            "$F/warehouse/"
fetch warehouse_2024_index.html       "$F/warehouse/2024/"
fetch warehouse_1997_index.html       "$F/warehouse/1997/"
fetch old_indices_index.html          "$F/indices/old_indices/"
fetch 2024_DSD.txt                    "$F/indices/old_indices/2024_DSD.txt"
fetch forecasts_index.html            "$F/forecasts/"
fetch indices_index.html              "$F/indices/"
O=https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni
fetch omni_index.html                 "$O/"
fetch omni2_2024.dat                  "$O/omni2_2024.dat" 60000
fetch omni2.text                      "$O/omni2.text"
fetch ncei_daily_reports.html         "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/"
fetch gfz_kp_since_1932.txt           "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt" 8000
fetch sdo_latest_0193.head            "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_0193.jpg" 200
fetch suvi_195_latest.head            "$S/images/animations/suvi/primary/195/latest.png" 200

fetch warehouse_2024_rsga_probe.txt   "$F/warehouse/2024/2024_RSGA.tar.gz" 100
fetch ncei_srs_index.html             "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries/"
fetch ncei_rsga_index.html            "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/reports_of_solar_geophysical_activity/"
fetch ncei_events_index.html          "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_event_reports/"
echo done
