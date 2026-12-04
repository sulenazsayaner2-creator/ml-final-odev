# Uçtan Uca Makine Öğrenmesi Final Ödevi

## Proje Amacı
Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitimi kapsamında veri inceleme, veri ön işleme, öznitelik mühendisliği, model eğitimi, çapraz doğrulama/validasyon karşılaştırması, hiperparametre ayarlama, test değerlendirmesi ve model açıklanabilirliği adımlarını uçtan uca uygulamak için hazırlanmıştır.

## Veri Seti Açıklaması
`sklearn.datasets.load_breast_cancer` veri seti (569 örnek, tıbbi görüntü özelliklerinden tümörün kötü huylu [malignant] veya iyi huylu [benign] olduğunu sınıflandırma problemi) kullanılmıştır.

## Nasıl Çalıştırılır?
1. Depoyu klonlayın ve dizine girin:
   ```bash
   git clone <GITHUB_REPO_URL>
   cd ml-final-odev
   ```
2. Gerekli kütüphaneleri kurun:
   ```bash
   pip install -r requirements.txt
   ```
3. Betiği çalıştırın:
   ```bash
   python main.py
   ```

## Sonuç Yorumu
Model karşılaştırmaları ve hiperparametre optimizasyonu sonucunda doğrulama ve test setlerinde yüksek genelleme performansı elde edilmiş, en etkili öznitelikler ve model sınırlılıkları kod çıktısında raporlanmıştır.
