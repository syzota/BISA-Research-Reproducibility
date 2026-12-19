# Model and dataset provenance

- MobileNetV2: https://huggingface.co/ahmzakif/TrashNet-Classification ; `mobnet_model_quantized.tflite`; SHA-256 `411f792d9283c27975e30d264717f1c900e073429ba631571af6e2c561369`. Exact upstream revision and weight license not established.
- MAE ViT-Base: https://huggingface.co/ysfad/mae-waste-classifier ; `best_model.pth`; SHA-256 `d48095d6b863583cdba990b0e27b06eee0952628af1ff972d0eaff47ce2d4557`. Revision recorded in prior VM log: `c46d32e3bda5df7cf7e7492eb983875f8ba9ad75`; not independently verified live. Model card recorded MIT; dataset rights separate.
- TrashNet: https://huggingface.co/datasets/garythung/trashnet ; https://github.com/garythung/trashnet . Scope of photo redistribution rights not confirmed.
- RealWaste: https://archive.ics.uci.edu/dataset/908/realwaste ; DOI 10.24432/C5SS4G. Prior audit recorded differing UCI and GitHub license statements; no images redistributed.

Hashes are from recorded experimental metadata; weights are not included for rehashing. Training sample membership is unknown. Cross-dataset results are exploratory, not independent held-out validation. Original backend: Ubuntu 24.04.4, Python 3.12.3, LiteRT 2.3.0 (one thread), PyTorch 2.9.1+cpu and timm 1.0.31 (four threads). MobileNet uses EXIF/RGB, short side 224, center crop and /255; MAE uses EXIF/RGB, square 224 resize and ImageNet normalization. Optimized Pillow code is included. Full original service code is not included.
