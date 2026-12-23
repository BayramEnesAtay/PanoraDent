# PanoraDent — Panoramik diş röntgenlerinin derin öğrenme ile analizi

## Proje amacı

Panoramik röntgende kalıcı dişleri tespit etmek, 32 FDI koduyla numaralandırmak, her dişin sınırını maske olarak çıkarmak ve dental bulgu tahminlerini ilgili dişle eşleştirerek masaüstü uygulamasında göstermek.

## 1. Diş tespiti ve mimari seçimi

DENTEX'in 634 panoramik görüntüsü 444 eğitim, 95 doğrulama ve 95 test görüntüsüne ayrıldı. YOLOv8n başlangıç modeli olarak kullanıldı. Model kapasitesinin ve mimari ailesinin etkisini değerlendirmek için YOLOv8m, YOLO11m ve YOLO26m eğitildi. Ortak testte kutu mAP50–95 sırasıyla %51,64, %53,90, %53,45 ve %54,10 bulundu. YOLO26m'nin sonuçları segmentasyon deneyine temel oluşturdu.

## 2. Diş sınırlarının çıkarılması

Komşu dişlerin dikdörtgen kutularının üst üste binmesi, dişin gerçek sınırını görselleştirmeyi zorlaştırdı. Ham DENTEX poligonları YOLO segmentasyon formatına çevrildi. Her dişin FDI koduyla birlikte ayrı maskesini üreten örnek segmentasyonu (instance segmentation) için YOLO26m-seg ve literatürde yaygın kullanılan Mask R-CNN aynı veri bölmelerinde karşılaştırıldı. Ortak COCO testinde maske AP50–95 sırasıyla %48,62 ve %49,11 ölçüldü. Yakın maske performansı ve YOLO26m-seg'in daha yüksek kutu AP'si (%54,09) doğrultusunda birleşik sistemde YOLO26m-seg kullanıldı.

## 3. Dental bulgu deneyleri

DENTEX'in 705 bulgu etiketli panoraması 493/106/106 olarak bölündü. Diş veri kümesiyle ortak görüntülerin bölmeleri korundu. Gömülü diş, çürük, periapikal lezyon ve derin çürük için iki yaklaşım denendi. YOLO26m doğrudan panoramadan bulgu kutuları öğrendi. ResNet50 ise 9.627 diş kesiti üzerinden çok etiketli sınıflandırma yaptı. Sınıf dengesizliği için ağırlıklı binary cross-entropy kullanıldı; karar eşikleri doğrulama F1'ine göre seçildi.

## 4. Uçtan uca karşılaştırma ve nihai seçim

İki bulgu yaklaşımı aynı YOLO26m-seg tahminleriyle 106 test panoramasında ölçüldü. Doğru tahmin için FDI kodu ve bulgu sınıfının eşleşmesi istendi.

| Mimari | Doğrulama Macro F1 | Test Macro F1 | Test Macro AP |
| --- | ---: | ---: | ---: |
| YOLO26m-seg + ResNet50 | %44,70 | %43,40 | %39,94 |
| YOLO26m-seg + YOLO26m | **%50,79** | **%44,51** | **%42,50** |

Doğrulamada ve testte daha yüksek Macro F1 veren ikinci yaklaşım masaüstü prototipi için seçildi. Bulgular, maskelerle örtüşme oranına göre FDI kodlarına bağlanacak.

## 5. İyileştirme deneyleri ve son karar

Dengeli örnekleme ve veri artırımıyla yapılan YOLO26m ince ayarı (%48,92 Macro F1) ve transformer tabanlı RT-DETR-L (%42,12 Macro F1), ortak doğrulamada önceki YOLO26m'nin %51,23 Macro F1 değerini geçemedi. Eşik taramasında test F1 %44,51'den %45,13'e çıksa da 33 ek doğru bulguya karşılık 100 ek yanlış pozitif üretildi. Bu nedenle mevcut YOLO26m-seg + YOLO26m mimarisi ve ilk bulgu eşikleri korundu. RT-DETR-L için yalnızca doğrulama sonucu mevcuttur.

## Sınırlılıklar ve sonraki adım

Bitişik dişlerde FDI tekrarları ve özellikle periapikal lezyonda düşük performans gözlendi. Model ağırlıkları doğrulama sonuçlarına göre seçildi. Sonraki adım maskeleri ve diş bazlı bulgu tahminlerini mevcut masaüstü arayüzüne entegre etmek ve uygulamayı uçtan uca test etmektir. Çalışma bir ders projesi ve araştırma prototipidir.
