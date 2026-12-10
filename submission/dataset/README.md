# Dataset

- `vietnam_real_estates_clean.csv` — preprocessed Hanoi apartment listings (111,402 rows, 5 columns: `district_name`, `area`, `bedroom_count`, `bathroom_count`, `price_billion`). This is the file used to train M1–M5 and shown in the app.
- Raw data (297 MB) is on Google Drive: https://drive.google.com/drive/folders/1Mpt83dbb8P2p4wZaUcZ_nBMEWOxMqEIl?usp=sharing
- Source: TiniX AI, Vietnam Real Estate Listings 2025–2026 (CC BY-NC 4.0), https://huggingface.co/datasets/tinixai/vietnam-real-estates

To run the code, copy the CSV to `source_code/dataset/processed/vietnam_real_estates_clean.csv` (create the folders if needed). The app still runs without it, but the market-analysis tab needs it.
