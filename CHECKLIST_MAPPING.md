# Mapping Checklist Data Science - DermaScan

| Checklist | Implementasi pada proyek |
|---|---|
| Mengumpulkan dan menganalisis permasalahan | Ditulis pada bagian latar belakang: kebutuhan prioritisasi lesi kulit berisiko tinggi. |
| Menentukan satu solusi utama | Solusi utama: pipeline data science dan model klasifikasi risiko High Risk vs Low Risk berbasis citra ISIC. |
| Mendefinisikan pertanyaan bisnis terukur | Pertanyaan bisnis dibuat seputar distribusi kelas, proporsi risiko, kesiapan data, dan performa model. |
| Gathering Data | Notebook mencari metadata CSV dan gambar dari dataset ISIC 2018 & 2019. |
| Assessing Data | Notebook/dash mengecek struktur kolom, missing value, distribusi label, duplikasi image ID, dan konflik label. |
| Cleaning Data | Standardisasi kolom, penggabungan AK ke AKIEC, drop UNK, filter satu label valid, mapping image_path, deduplikasi, dan drop kelas sangat minor. |
| EDA | Visualisasi distribusi kelas lesi, distribusi risiko, imbalance ratio, dan perbandingan split data. |
| Explanatory analysis | Dashboard menjawab pertanyaan bisnis dengan narasi berbasis grafik dan angka aktual. |
| Dashboard interaktif Streamlit | `streamlit_app_dermascan.py` menampilkan ringkasan, quality check, EDA, explanatory analysis, model readiness, dan data dictionary. |
| Data siap diproses model | Notebook menyimpan `combined_clean.csv`, `train_original.csv`, `train_balanced.csv`, `validation.csv`, dan `test.csv`. |
| Data Dictionary | File template dan cell notebook revisi menyediakan `data_dictionary.csv`. |
| Tidak memakai dataset siap pakai tanpa cleaning manual | Ada cleaning manual: standardisasi, filtering label, path matching, deduplikasi, split, dan balancing train. |
| Tidak analisis tanpa markdown/teks | Notebook revisi menambahkan markdown naratif untuk setiap tahap. |
| Tidak menarik kesimpulan tanpa visualisasi | Kesimpulan di dashboard dikaitkan dengan bar chart, pie chart, dan tabel distribusi. |
| Dataset akhir siap modeling | Dataset akhir memiliki kolom target jelas dan path citra yang siap diproses pipeline TensorFlow. |
| Tidak data leakage | Split setelah cleaning; balancing hanya train; target tidak digunakan sebagai fitur input. |
