### per-field (primary)

| field | n | correct | accuracy | 95% CI (paper cluster) | wrong_specific | missed | unknown_filled_specific | spurious_extra | omitted_gold | parse_failure | baseline_all_unknown |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| curve_count | 11 | 4 | 0.364 | 0.091–0.636 | 2 | 5 | 0 | 0 | 0 | 0 | 0.182 |
| colors | 11 | 7 | 0.636 | 0.364–0.909 | 2 | 1 | 1 | 1 | 3 | 0 | 0.545 |
| linestyles | 11 | 10 | 0.909 | 0.727–1.000 | 0 | 1 | 0 | 0 | 1 | 0 | 0.727 |
| panel_roles | 11 | 8 | 0.727 | 0.455–1.000 | 2 | 0 | 1 | 3 | 2 | 0 | 0.364 |
| shared_vertices | 11 | 11 | 1.000 | 1.000–1.000 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 |
| loops | 11 | 11 | 1.000 | 1.000–1.000 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 |
| fan_or_dome_topology | 11 | 10 | 0.909 | 0.727–1.000 | 1 | 0 | 0 | 0 | 1 | 0 | 0.727 |
| occlusion_types | 11 | 7 | 0.636 | 0.364–0.909 | 1 | 1 | 2 | 3 | 1 | 0 | 0.364 |
| color_mode | 11 | 10 | 0.909 | 0.727–1.000 | 0 | 0 | 1 | 0 | 0 | 0 | 0.909 |
| unknown_or_unstated | 11 | 1 | 0.091 | 0.000–0.273 | 10 | 0 | 0 | 8 | 5 | 0 | 0.000 |

### gold table 11×10

| id | fig | curve_count | colors | linestyles | panel_roles | shared_vertices | loops | fan_or_dome_topology | occlusion_types | color_mode | unknown_or_unstated |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | Fig. 3 | >1 | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | [colors,linestyles,panel_roles,shared_vertices,loops,fan_or_dome_topology,occlusion_types,color_mode] |
| 02 | Fig. 2 | 2 | unknown | [solid,dashed] | A=measured_plot B=measured_plot C=measured_plot | unknown | unknown | unknown | [inset] | unknown | [colors,shared_vertices,loops,fan_or_dome_topology,color_mode] |
| 03 | Fig. 2 | unknown | [black] | unknown | unknown | unknown | unknown | unknown | unknown | unknown | [curve_count,linestyles,panel_roles,shared_vertices,loops,fan_or_dome_topology,occlusion_types,color_mode] |
| 04 | Fig. 2 | 3 | [red] | unknown | A=measured_plot B=measured_plot C=measured_plot D=measured_plot | unknown | unknown | unknown | [inset] | unknown | [linestyles,shared_vertices,loops,fan_or_dome_topology,color_mode] |
| 05 | Fig. 4 | 2 | unknown | unknown | unknown | unknown | unknown | unknown | [inset] | unknown | [colors,linestyles,panel_roles,shared_vertices,loops,fan_or_dome_topology,color_mode] |
| 06 | Fig. 2 | unknown | unknown | unknown | A=band_structure B=band_structure C=band_structure D=band_structure | unknown | unknown | unknown | [crossing] | unknown | [curve_count,colors,linestyles,shared_vertices,loops,fan_or_dome_topology,color_mode] |
| 07 | Fig. 1 | >1 | [red,blue,grey,black] | unknown | A=schematic B=schematic C=micrograph D=measured_plot | unknown | unknown | unknown | [inset] | unknown | [linestyles,shared_vertices,loops,fan_or_dome_topology,color_mode] |
| 08 | Fig. 1 | 3 | [red,orange,blue] | [dotted] | A=spectral_map B=spectral_map C=spectral_map D=schematic E=band_structure F=schematic G=band_structure H=band_structure | unknown | unknown | [cone] | unknown | unknown | [shared_vertices,loops,occlusion_types,color_mode] |
| 09 | Fig. 2 | 2 | [red,blue,pink] | [dashed] | a=measured_plot b=measured_plot c=measured_plot | unknown | unknown | [dome] | [overlap] | unknown | [shared_vertices,loops,color_mode] |
| 10 | Fig. 2 | >1 | unknown | unknown | a=measured_plot b=measured_plot c=fan_diagram d=cartoon | unknown | unknown | [fan,particle-hole] | unknown | unknown | [colors,linestyles,shared_vertices,loops,occlusion_types,color_mode] |
| 11 | Fig. 1 | >1 | unknown | unknown | unknown | unknown | unknown | unknown | [inset] | color | [colors,linestyles,panel_roles,shared_vertices,loops,fan_or_dome_topology] |

### per-item summary (primary)

| id | fig | correct/10 | unknown_filled_specific | missed | wrong_specific | parse_failure | raw all3 identical | parsed all3 identical |
|---|---|---:|---:|---:|---:|---:|---|---|
| 01 | Fig. 3 | 8/10 | 0 | 1 | 1 | 0 | True | True |
| 02 | Fig. 2 | 10/10 | 0 | 0 | 0 | 0 | True | True |
| 03 | Fig. 2 | 7/10 | 1 | 1 | 1 | 0 | True | True |
| 04 | Fig. 2 | 8/10 | 0 | 0 | 2 | 0 | True | True |
| 05 | Fig. 4 | 8/10 | 0 | 1 | 1 | 0 | True | True |
| 06 | Fig. 2 | 7/10 | 0 | 1 | 2 | 0 | True | True |
| 07 | Fig. 1 | 6/10 | 1 | 1 | 2 | 0 | True | True |
| 08 | Fig. 1 | 5/10 | 1 | 1 | 3 | 0 | True | True |
| 09 | Fig. 2 | 6/10 | 0 | 1 | 3 | 0 | True | True |
| 10 | Fig. 2 | 7/10 | 0 | 1 | 2 | 0 | True | True |
| 11 | Fig. 1 | 7/10 | 2 | 0 | 1 | 0 | True | True |

