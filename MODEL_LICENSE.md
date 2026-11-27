# Model weights licence

The source code in this repository is licensed under the MIT License (see `LICENSE`).

The trained model weights are **not** covered by the MIT License. This applies to every `.onnx` file, including those in `web/public/screen/`, and to any other trained parameters in this repository. They are released under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**: https://creativecommons.org/licenses/by-nc-sa/4.0/

The weights were trained on public datasets that carry their own terms. Some of those terms forbid commercial use, for example CHAOS (CC BY-NC-SA 4.0). For that reason the weights are shared for **research and education only**.

## Training data

The full list, with links, is on the app's Data & privacy page (`web/src/pages/DataPrivacy.tsx`) and in `docs/MODEL_CARD.md`. The main datasets are:

| Dataset | Used for | Source |
|---|---|---|
| Brain Tumor MRI Dataset (Kaggle) and Brain MRI Images for Brain Tumor Detection | brain classifier | Kaggle |
| BraTS 2020 | brain classifier, segmenter, survival model | https://www.med.upenn.edu/cbica/brats2020/ |
| LiTS | liver segmenter | https://competitions.codalab.org/competitions/17094 |
| CHAOS (healthy livers) | liver segmenter | https://chaos.grand-challenge.org/ |
| SIPaKMeD | cell grader | https://doi.org/10.1109/ICIP.2018.8451588 |
| Cervical cytology | cytology segmenter | see `docs/MODEL_CARD.md` |

If you use these weights, credit this repository and cite each dataset as its authors request. Check every dataset's current terms before any reuse.

## Not a medical device

TriScan AI and its models are for research and education only. They are not clinically validated, and they must not be used to diagnose, treat or rule out any condition.
