# Results and what is next

## First full run, 31 December 2026

The notebook ran end to end in Google Colab on a free T4 GPU. Training took about 14 minutes on all 10,015 HAM10000 images, split into 7,010 train, 1,502 validation and 1,503 test.

The plain model, which answers every photo, reached a macro F1 of 0.592 and made 79 confident mistakes on the test set, cases where it was wrong while at least 90% sure. The referral gate, tuned on validation to catch 80% of such mistakes, caught 79.7% of them (63 of 79). On the cases the system did answer, macro F1 rose to 0.886 and accuracy to 0.943. The price is a referral rate of 81.4%: the system answers about one photo in five and sends the rest to a dermatologist. 16 confident mistakes were still answered. Full numbers are in `outputs/results.json`.

One honest note from the demo cell: a test photo the model classified correctly was still referred, because its uncertainty sat above the gate threshold. That is the system working as designed, and also the clearest picture of the trade this design makes.

## What is next

1. **A product, not just a notebook.** A one page tool where a person uploads a photo of a skin spot and gets a plain language reading: what the model thinks, how sure it is, a heatmap of where it looked, and one clear decision, an answer or a referral to a dermatologist. It will state plainly that it is a first check, not a diagnosis.
2. **A ready demo.** Two or three fixed example photos prepared in advance, one clear case the model answers and one borderline case it refers, so the presentation works smoothly in front of an audience.
3. **A short presentation.** The story from the real problem at home, through the model that knows when it does not know, to the measured results and the live product.
4. **An open decision: the gate balance.** The gate was tuned to catch 80% of confident mistakes, which refers most photos. A softer target would answer more cases and miss more mistakes. This is a product decision to make deliberately before the tool is built, not a default to keep by accident.
5. **Stronger numbers later.** One run is an indication, not a proof. Before any strong claim is made in public, the run should be repeated with different splits and the mean and spread reported.

## Known limitations

This is a research and education demo, not a medical device, and it has not been clinically validated. HAM10000 photos are dermatoscopic images from specialist equipment, not phone photos, and the dataset underrepresents darker skin tones. The gate reduces one measured failure mode; it does not make the answered cases safe by definition.
