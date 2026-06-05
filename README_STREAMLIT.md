# DermaScan Streamlit Dashboard

Dashboard ini dibuat untuk memenuhi checklist Data Science: data wrangling, EDA, explanatory analysis, data dictionary, model readiness, dan ringkasan evaluasi model.

## Cara menjalankan

1. Jalankan notebook sampai bagian penyimpanan artefak production.
2. Pastikan folder `dermascan_ready_dataset` berisi file minimal:
   - `combined_clean.csv`
   - `train_original.csv`
   - `train_balanced.csv`
   - `validation.csv`
   - `test.csv`
   - `evaluation_metrics.json` *(opsional, muncul setelah evaluasi model)*
   - `data_dictionary.csv` *(opsional, bisa dibuat dari notebook revisi)*

3. Install dependensi:

```bash
pip install -r requirements_streamlit.txt
```

4. Jalankan dashboard:

```bash
streamlit run streamlit_app_dermascan.py
```

Jika file CSV belum berada di folder yang sama, masukkan path folder artefak di sidebar dashboard atau upload file CSV secara manual.

## Catatan penting

- Dashboard tidak menggantikan notebook. Notebook tetap menjadi tempat proses gathering, assessing, cleaning, EDA, training, dan evaluasi.
- Dashboard berfungsi untuk menampilkan insight dan kesimpulan secara interaktif.
- Validation dan test set tidak boleh dibalancing agar evaluasi tetap realistis.
- Kolom target seperti `label`, `risk_label`, `label_idx`, dan `risk_idx` tidak boleh dijadikan fitur training.
