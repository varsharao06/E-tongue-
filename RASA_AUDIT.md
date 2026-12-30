# E-Tongue · Taste profile audit

**Team project · Smart India Hackathon 2025**

## Five herb labels produce four chart patterns

Tulsi and Turmeric light up the same two bars, **Katu** and **Tikta**. The chart alone cannot distinguish these labels. The dashboard predicts a herb first and then looks up a fixed profile. This overlap says nothing about how often the classifier confuses the two herbs.

| Chart label | Profiles with this bar active |
|---|---:|
| Katu | 2 of 5 |
| Tikta | 4 of 5 |
| Kashaya | 2 of 5 |
| Madhura | 2 of 5 |
| Amla | 1 of 5 |
| Lavana | 0 of 5 |

These counts describe the five configured herb labels. The repository describes its training data as synthetic. This audit uses only source definitions and makes no claims about measured taste, quality, shelf life or adulteration.

## Which bars distinguish the profiles?

Of the 64 possible selections of chart labels, **28 preserve all four distinct patterns**. The only pair that does so is **Kashaya and Madhura**. With this pair, each of the four on/off combinations occurs. Tulsi and Turmeric still share a pattern. No selection can separate labels with identical full profiles.

| Bars kept | Selections checked | Preserve all four patterns |
|---|---:|---:|
| 0 | 1 | 0 |
| 1 | 6 | 0 |
| 2 | 15 | 1 |
| 3 | 20 | 8 |
| 4 | 15 | 12 |
| 5 | 6 | 6 |
| 6 | 1 | 1 |

The count includes the empty selection. Keeping two bars preserves the differences between these fixed profiles but loses other taste information. The chart labels are separate from the sensor features used by the classifier.

## How the audit works

The script reads the chart axes and herb mapping in [app.py](app.py). It checks them against the two mappings used for generation and prediction in [BioVistaNB.ipynb](BioVistaNB.ipynb). All three agree for all five herbs after removing empty padding and ignoring list order. The dashboard uses membership to turn each bar on or off.

The audit enumerates every subset of chart labels and counts distinct patterns. A second check compares each pair of herbs to verify that the same distinctions survive. The audit parses Python literals without executing notebook cells or loading trained models.

## Reproduce the audit

Run from the existing repository root with Python 3.10 or later. Only the standard library is required.

```sh
python rasa_audit.py
python -m unittest -v test_rasa_audit
```

The audit needs the existing app and notebook. It does not read the CSV, database, notebook outputs or saved model objects as evidence. It generates no samples and leaves the dashboard unchanged.
