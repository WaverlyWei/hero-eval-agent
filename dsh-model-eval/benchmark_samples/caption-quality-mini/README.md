# Caption Quality (mini sample)

Image-caption pairs rated for how well the caption describes the image.

- **Silver label:** a model prediction in `MODEL_LABEL` (good / bad).
- **Gold (human) labels:** the pairs were rated by up to 10 human raters answering
  "Is this caption good for the image?" The aggregated human ratings are stored as
  `COUNT_RATINGS`, `COUNT_GOOD_RATINGS`, and `ROUNDED_AVG_USER_RATING` (binned to 0, 1/8, ..., 1).
