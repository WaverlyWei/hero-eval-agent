# Open Images V7 (mini sample)

This is a small sample of the Open Images dataset (https://storage.googleapis.com/openimages/web/).

Each image has:
- **Machine-generated image labels** (silver) — automatically predicted, with a confidence score.
  File: `oidv7-sample-annotations-machine-imagelabels.csv`
- **Human-verified image labels** (gold/human) — checked by human annotators.
  File: `oidv7-sample-annotations-human-imagelabels.csv`
- **Localized narratives** — a spoken caption describing the image (image-text pairs).
  File: `open_images_sample_localized_narratives.jsonl`

Label names are class MIDs; `oidv7-class-descriptions.csv` maps them to readable names.
Labels are joined to images by `ImageID`.
