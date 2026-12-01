>this cnn model appears to be completely from scratch - why haven't you used any good relevant pre-trained backbone and added head layers to learn (fine tune), surely that would be easier and quicker? either justify your choice, or else change this cnn_model.py to use an appropriate pre-trained model

I intentionally used a small CNN from scratch because this is not an image, waveform, text, or other domain with a compatible pretrained backbone.

The model input is a synthetic `[128, 31]` sequence of timing-cone tokens: pin metadata, net distances, LUT statistics, topology counts, and relative level. No common pretrained CNN has learned useful filters over this feature layout. Using an ImageNet, audio, ECG, or NLP backbone would require arbitrary reshaping/projection and would add unrelated parameters—making CPU cost worse and transfer learning unlikely to help.

Fine-tuning becomes sensible only after one of these is available:

- A backbone pretrained self-supervised on many similar timing graphs/cones.
- A large labeled corpus of comparable netlists and technology libraries.
- A benchmark showing a specific pretrained tabular/sequence model transfers to this representation.

For the current 21-design dataset and “lightweight CPU alternative” goal, the 4,836-parameter model is the faster, more defensible baseline. I would keep it as-is for the first fair comparison.

A useful next upgrade, after the 14-design baseline is established, would be self-supervised pretraining on unlabeled cones from the training designs only, then fine-tuning the same small backbone.