# Skin Lesion Triage That Knows When It Does Not Know

An uncertainty-aware skin-lesion classifier. It looks at a photo of a skin lesion, and on the cases it is unsure about, it does the one thing most apps never do: it refuses to guess and says this needs a dermatologist.

## The story

A mother notices a new spot on her child's skin. She takes a photo with her phone, because that is what we all do now, and she wants a first, honest check before the dermatologist appointment.

Most tools she could open will give her an answer with full confidence. They answer when the photo is blurry. They answer when the lesion is rare. They answer when the model behind them is, in effect, guessing. In medicine, one confident wrong answer can cost time that cannot be recovered.

This project starts from that moment, and from a simple question: what would a responsible system do instead?

## The idea

The system classifies a lesion photo into one of the seven HAM10000 categories, and it adds three things a plain classifier does not have:

1. **It measures its own uncertainty** on every photo, using MC Dropout: the model runs many times with dropout active, and disagreement between the runs becomes an uncertainty score (predictive entropy).
2. **It has a referral gate.** If uncertainty is above a threshold chosen on validation data, the system gives no answer and refers the case to a dermatologist.
3. **It shows its work.** A Grad-CAM heatmap marks the region of the photo that influenced the prediction, so the answer can be looked at, not just believed.

The system never diagnoses. It sorts, it flags, and it refers. The human decides.

## The goal, and how it is measured

The claim of this project is testable, and the notebook tests it:

- The plain model is wrong on some test cases while being highly confident (softmax probability at or above 0.90). Those are its dangerous mistakes.
- **Headline metric:** of those confident mistakes, what fraction would the uncertainty gate have referred to a human instead of answering?
- Supporting metrics: accuracy and macro F1 of the plain model on all test cases; accuracy and macro F1 of the gated system on the cases it does answer; and the referral rate, which is the price paid for the safety.

A good result catches most confident mistakes while referring a minority of cases. A result that catches little, or that only works by referring almost everything, is a failure, and the notebook reports it as one.

## How it works

- **Data:** HAM10000, a public dataset of 10,015 dermatoscopic images in 7 classes (Tschandl et al., 2018). The classes are heavily imbalanced, and the imbalance is handled openly: a weighted sampler during training and class weights in the loss.
- **Model:** ResNet-18 pretrained on ImageNet, fine-tuned in two phases (classifier head first, then the full network). The head includes a dropout layer, which the uncertainty step later depends on.
- **Uncertainty:** MC Dropout with 30 stochastic forward passes per image; predictive entropy of the averaged distribution is the uncertainty score.
- **Gate:** one threshold on entropy, chosen on the validation set only, targeting at least 80 percent of validation confident mistakes caught at the lowest possible referral rate.
- **Explanation:** Grad-CAM on the last convolutional block, shown for an answered case, a missed confident mistake, and a referred case.

## How to run it

The notebook is designed for Google Colab on a free T4 GPU.

1. Upload `notebook.ipynb` to Colab (or open it from GitHub once this repo is published).
2. Set the runtime to GPU: Runtime, Change runtime type, T4 GPU.
3. Run all cells: Runtime, Run all.
4. The dataset cell tries, in order: Kaggle (dataset `kmader/skin-cancer-mnist-ham10000`, using Kaggle credentials from Colab Secrets if you added them), a public Hugging Face mirror of HAM10000 (no credentials needed), and a local folder named `HAM10000` if you downloaded the dataset yourself. A fallback cell in the notebook explains the manual route.
5. When the run finishes, results are printed in the notebook and saved to `skin_lesion_triage/outputs/results.json`. Example Grad-CAM figures are saved next to it.

For a fast smoke test before a full run, set `QUICK_RUN = True` in the configuration cell. It trains on a small subset so you can confirm everything works end to end.

## Results

First full run: 31 December 2026, Google Colab free T4 GPU, training took about 14 minutes. Split: 7,010 train, 1,502 validation, 1,503 test images. Full numbers in `outputs/results.json`.

| Metric | Value |
|---|---|
| Baseline macro F1 (answers all test cases) | 0.592 |
| Baseline accuracy | 0.607 |
| System macro F1 (answered cases only) | 0.886 |
| System accuracy (answered cases only) | 0.943 |
| Referral rate | 81.4% |
| Confident mistakes of the plain model (test) | 79 of 1,503 |
| Confident mistakes caught by the gate | 79.7% (63 of 79) |

Read the referral rate honestly: the gate was tuned on validation to catch 80% of the plain model's confident mistakes, and the price of that catch rate is that the system answers only about one photo in five and refers the rest. The answered cases are far more accurate, and 16 confident mistakes still got answered. Whether that trade is right is a product decision, not a math fact; a lower catch target would answer more and miss more.

## Limitations, stated plainly

- This is a research and education demo. It is not a medical device, it has not been clinically validated, and it must never be used to make a real medical decision.
- It does not replace a dermatologist. Its referral behavior is the point: cases it cannot judge go to a human.
- HAM10000 images are dermatoscopic photos taken with specialist equipment, not phone photos. Performance on casual phone photos would be worse, and the dataset is known to underrepresent darker skin tones.
- MC Dropout is an approximation of model uncertainty, not a guarantee. The gate reduces a specific, measured failure mode (confident mistakes); it does not make the answered cases safe by definition.
- Results depend on the random split and on training on a small dataset. Treat any single run as an indication, not a proof.

## Files

- `notebook.ipynb` - the full project: data, training, uncertainty, gate, Grad-CAM, results.
- `requirements.txt` - Python dependencies (Colab already provides most of them).
- `PROJECT.md` - a short private guide in Hebrew for the project owner.

## Credit

Dataset: Tschandl, P., Rosendahl, C. and Kittler, H. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." Scientific Data 5, 180161 (2018).
