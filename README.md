# XAI Shortcut Analysis & Model Validation Pipeline

Does a pneumonia classifier look at the lungs, or does it take shortcuts?

This project fine-tunes a DenseNet121 on the [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset and validates what it learned using:

- **Grad-CAM** heatmaps, including an analysis of misclassified images
- **Occlusion experiments** (hide the lungs vs. hide everything else) with McNemar's test
- **A model-randomization sanity check** (Adebayo et al., 2018) on Grad-CAM itself
- **A Gradio demo** that shows the prediction and heatmap for an uploaded X-ray

Everything is in one notebook: [XAI Shortcut Analysis Project Notebook](XAI%20Shortcut%20Analysis%20Project%20Notebook%20-%20Md%20Zubayer.ipynb)

## How to run

The notebook is written for Google Colab.

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/mdzubayer-ahmed/XAI-Shortcut-Analysis-Model-Validation-Pipeline/blob/main/XAI%20Shortcut%20Analysis%20Project%20Notebook%20-%20Md%20Zubayer.ipynb).
2. Select a GPU runtime: **Runtime > Change runtime type > T4 GPU**.
3. Run the cells in order. The dataset is downloaded with `kagglehub`, and Colab will ask for access to your Google Drive.
4. On the first run, the model trains for 5 epochs and saves its weights to your Drive as `densenet_chest.pth`. Later runs load those weights and skip training.

## Findings

Test set: 624 images (234 normal, 390 pneumonia).

| Condition | Accuracy | Drop | McNemar's test |
|---|---|---|---|
| Original images | 83.01% | - | - |
| Lung region occluded | 62.50% | -20.51 pp | p < 0.001 |
| Periphery occluded | 70.19% | -12.82 pp | p < 0.001 |

- The model catches every pneumonia case (100% recall) but flags 106 of 234 healthy X-rays as pneumonia (54.7% normal recall), despite class-weighted loss.
- Occluding either the lung region or the periphery significantly reduces accuracy, which suggests the model uses both lung features and non-lung cues.
- Grad-CAM on some misclassified images highlights corner markers or other non-anatomical regions, consistent with shortcut learning.
- Grad-CAM heatmaps degraded when model weights were randomized (tested on one image), so the explanations depend on what the model learned.

## Limitations

- Single training run on a single-source pediatric dataset, with no external validation.
- The lung region is a fixed central rectangle, not a true lung segmentation.
- Black-fill occlusion is out-of-distribution and may itself push the model toward predicting pneumonia (with the lungs occluded, accuracy equals the share of pneumonia images in the test set), so the accuracy drops alone do not prove reliance on a region.

> This is a research and educational project. It is **not** a medical device and must not be used for diagnosis.

## Author

Md. Zubayer Ahmed

Dataset: Kermany et al. (2018), *Cell* 172(5), via Kaggle (CC BY 4.0).
