# Egypt-specific detection datasets - search and audit (2026-10-01)

Target deployment: Egypt (Cairo / Alexandria streets, homes, university). Searched Roboflow Universe
("class:toktok" - the Egyptian word, "class:microbus", "cairo", "cairo car", "egypt street",
"egypt tuktuk", "alexandria") and Kaggle (web search: Egypt / Cairo / tuktuk / microbus detection).
Same rules as every source: licence from the source's own API/page, clean (unaugmented) version,
viewpoint and country checked on a 24-image grid. **Laptop rule (Omar 2026-10-01): nothing was
downloaded to the laptop** - licences/versions from the Roboflow API, image counts from the
image-search API, grids built in memory from 24 originals per project (only the grid was saved,
in the session scratchpad). Probe results: datasets/research/roboflow_probe.json (intent: egypt).

| Roboflow project | licence | images | classes (API, unreliable) | clean version | country / viewpoint | verdict |
|---|---|---:|---|---|---|---|
| ahmed-haytham/cairo-car-v3 | CC BY 4.0 | 601 (v5: 598) | car 2,013, person 1,140, motorbike 77 | v5 (stretch 600x600 only -> originals restored) | **Cairo downtown**, one in-car driving video, Egyptian plates | **T2-egypt** (D35); licence doubt: frames from YouTube video(s) |
| graduation-project-cvgcw/vechicle-annotation | CC BY 4.0 | 5,611 | toktok 906, microbus 688, car, truck, small truck, motorcycle, bus, suzuki | none (all augmented / cropped) | **Egypt** (real toktoks, microbuses) but mostly overpass camera at night + rotated phone photos + Indian "DataCluster" images | unverified - only Egyptian toktok source; needs a fork + clean version (v2) |
| gradworkfinal/vechiles-vlfpb | CC BY 4.0 | 5,272 | Bus, Car, MotorCycle, Toktok, Truck | v1 clean, unstretched | **Delhi-style highway jam from one overpass camera** (single scene) | reject (overhead, not Egypt) |
| smart-road-3/smart-road-24 (+ ~15 "Smart Roads" forks) | CC BY 4.0 | 909 | 17 classes incl. TokTok, MiniBus, Lamb-post | stretched only | worldwide web/stock photos (Getty, Unsplash, alamy) | reject (web photos) |
| lynkeus03/vehicle-detection-by9xs | CC BY 4.0 | 9,326 | bus, car, motorbike, truck, microbus, pickup-van | stretched only | **Dhaka, Bangladesh** (Bengali script), elevated camera | reject (not Egypt) |
| gp-lukld/tuktuk-vluff | CC BY 4.0 | 244 | rickshaw | stretched only | Pakistani web/stock photos (alamy, getty watermarks) | reject |
| meds-workspace-ss286/urbansense | CC BY 4.0 | 329 | toktok | stretched only | South-Asian product/web photos | reject |
| graduation-project-rtgrc/tuk-tuk-labelling | MIT | 281 | rickshaw | stretched only | Pakistani web photos | reject |
| eman-nc8th/truck_clss | CC BY 4.0 | 622 | toktok, truck-clss | none clean | not checked (no clean version) | reject |

Kaggle: "Egypt Cars" (ahmedhaytham) is the same author/data as cairo-car-v3 (YouTube frames,
car / motorbike / person). No other Egyptian street detection set was found; no Kaggle API key is
configured, so Kaggle was checked through web search only.

**Current tuk_tuk training source** (rf_autorickshaw_4gzak) is **Indian** (Bangalore/Hyderabad
road signs, Indian plates, Bajaj RE / Piaggio Ape in Indian yellow-green liveries). Egyptian
toktoks are mostly Bajaj RE too, but with different colours (maroon/blue/black), decorations,
stickers and side curtains - see the Egypt domain gap (DECISIONS D36).

Not found anywhere: Egyptian indoor scenes, Egyptian pedestrian (chest-height) street footage,
donkey/horse carts with boxes (v2 candidate class only).
