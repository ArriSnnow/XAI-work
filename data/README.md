# Data

| File | Content |
|---|---|
| `survey_results_summary.csv` | Aggregated human-study results, with the matching table or figure in the paper |
| `human_study_image_ids.txt` | The three images used in the principal rating trials |
| `consent_text.md` | Participant consent and data handling |

## PASCAL VOC 2007

Images are not redistributed here. Download them from
http://host.robots.ox.ac.uk/pascal/VOC/voc2007/ or through
`torchvision.datasets.VOCDetection(year="2007", image_set="val", download=True)`.

The quantitative evaluation used the first 400 images of the official validation split,
in the order returned by that loader. Image indices in this repository (`voc_index`) are
zero-based positions in that order. Target classes and boxes for all 400 images are in
`results/xai_400_class_conditioned_manifest.csv`.
