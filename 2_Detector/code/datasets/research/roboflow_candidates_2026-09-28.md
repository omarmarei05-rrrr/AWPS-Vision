# Roboflow Universe candidate probe - 2026-09-28

Read from each project page's server-rendered HTML in the built-in browser (Roboflow blocks
non-browser fetches with HTTP 403). Fields: project | license | images (stated) | dataset versions
| classes. After ~280 page reads Roboflow returned HTTP 429 with `Retry-After: 42828` s, so the
remaining ~220 candidates (manhole, barrier, bollard, cart, door, crosswalk variants) were NOT
probed; `pipeline/roboflow_probe.py` will finish via the API.

A project with 0 versions cannot be exported.

## Escalator / stairs
| project | license | images | versions | classes |
|---|---|---:|---:|---|
| escalator-ceoz1/escalator-ih3jv | CC BY 4.0 | 9,560 | 2 | door, person, object, escalator, stairs |
| barton-hill-blind-walking-stick/jien | CC BY 4.0 | 9,562 | 1 | car, bus, motorcycle, book, door, crosswalk, person, stair, escalator, handrail |
| escalatorstairsdetection/escalator-stairs | not shown | 8,685 | 3 | downstair, Escalator, upstair |
| stairs-n9kkx/stairs-lusiz | CC BY 4.0 | 4,089 | 1 | object, stairs |
| mallescalatorsystem/escalator-vsvly | MIT | 628 | 1 | escalator |
| sumitesh-naithani-3ijrc/escalator-falling | MIT | 628 | 1 | Escalator |
| jonaschow111-gmail-com/escalator-augment | CC BY 4.0 | 469 | 1 | Escalator (name says augmented) |
| escalator-dataset/escalator-data | CC BY 4.0 | 1,347 | 1 | Ground, Handrail, Steps (parts, not usable) |
| people-vwzyz/escalator-zyiuo | CC BY 4.0 | 8,036 | 3 | yellow-broken-strip (not usable) |
| ai-iles-0ep8b/escalator-whole-yellow-strip | CC BY 4.0 | 1,752 | 7 | yellow-strip (not usable) |
| objectdetection-3mfka/escalator-kux4s | CC BY 4.0 | 1,316 | 2 | normal, anomaly (not usable) |
| mltraining-custom-dataset/escalator-fall-le1vm | CC BY 4.0 | 1,574 | 2 | normal, falling, suspicious to fall (not usable) |

## Tuk-tuk / auto-rickshaw
| project | license | images | versions | classes |
|---|---|---:|---:|---|
| dataset-car-bqtoy/auto-rickshaw-4gzak | CC BY 4.0 | 5,035 | 1 | (not parsed) |
| autorickshaw-detection/auto-rickshaw-9fpsm | CC BY 4.0 | 4,514 | 2 | Auto Rickshaw |
| ram-pfyl3/auto-rickshaw-9fpsm-ssuxf | CC BY 4.0 | 4,514 | 0 | Auto Rickshaw (copy, not exportable) |
| vit-0mr4g/auto-rickshaw-oobkc | CC BY 4.0 | 1,941 | 8 | rickshaw, 0 |
| dhruv-sharma-mqtwt/auto-rickshaw-scvzb | CC BY 4.0 | 1,844 | 3 | 13 vehicle classes incl. Auto-Rickshaw |
| tuktuk-detection-model/tuk-tuk-detector | CC BY 4.0 | 333 | 1 | Tuk Tuk |
| autos/auto-rickshaw-vhgiv | CC BY 4.0 | 302 | 3 | auto, Auto-rickshaw |
| vehicle-detection-8ljxf/tuk-tuk-detection | CC BY 4.0 | 300 | 2 | tuktuk |
| graduation-project-rtgrc/tuk-tuk-labelling | MIT | 277 | 1 | rickshaw |
| can-3dk0k/tuk-tuk-twcra | CC BY 4.0 | 232 | 1 | tuk tuk |
| shi-no-moy23/tuk-tuk | CC BY 4.0 | 47 | 0 | - |

## Crosswalk / cones
| project | license | images | versions | classes |
|---|---|---:|---:|---|
| john-gouej/crosswalk-evpav | CC BY 4.0 | 3,682 | 7 | crosswalk |
| it-xeoi4/crosswalk-tl4e7 | CC BY 4.0 | 290 | 2 | 0, 1 |
| battery-detection/cone-traffic-tirxp | CC BY 4.0 | 591 | 1 | cone, traffic lights |
