# PanoraDent mimari deney planı

**Hedefimiz** panoramik röntgende her kalıcı dişi bulmak, 32 FDI kodundan doğru olanı atamak ve dişin sınırını masaüstünde seçilebilir bir maske olarak göstermek. Tespit deneyi model ailesini seçmemize, segmentasyon deneyi ise diş sınırını hangi mimarinin daha iyi çizdiğini görmemize yardım edecek.

## 1. Kutulu tespit ve FDI numaralandırma

Her model panoramanın tamamını alır ve gördüğü her diş için kutu, FDI kodu ve güven puanı üretir. Aynı görüntüde örneğin 16 ve 17 numaralı dişlerin kutularının kesişmesi mümkündür.

| Sıra | Model | Deneyin sorusu | Durum |
|---|---|---|---|
| 1 | YOLOv8n | Küçük bir modelle ne kadar başarı elde ettik? | Ortak test tamamlandı. |
| 2 | YOLOv8m | Aynı ailede kapasite artışı ne kazandırıyor? | 7. epoch seçildi. Ortak test tamamlandı. |
| 3 | YOLO11m | Medium ölçekte aile değişikliği ne kazandırıyor? | 12. epoch seçildi. Ortak test tamamlandı. |
| 4 | YOLO26m | Daha yeni mimari aynı DENTEX bölmesinde ek kazanım sağlıyor mu? | 15. epoch seçildi. Ortak test tamamlandı. |

YOLO26m’nin COCO sonucu bu modeli denememize gerekçe oldu. Aileler arasında medium modellerin parametre ve işlem sayıları değiştiği için masaüstünde kullanacağımız modeli değerlendirirken ağırlık boyutunu ve tahmin süresini de kaydedeceğiz. [YOLO26 model ve ölçüm tabloları](https://docs.ultralytics.com/models/yolo26)

### Ortak Colab protokolü

- Mevcut eğitim notebook’unun DENTEX veri paketini, kayıtlı eğitim/doğrulama/test listelerini ve 32 sınıflı FDI eşlemesini kullan. Her model için başlangıç noktası kendi COCO ön eğitimli ağırlığı olsun. [Referans eğitim notebook’u](https://github.com/BayramEnesAtay/PanoraDent/blob/c75f776/notebooks/02_train_teeth.ipynb)
- İlk turda giriş boyutu 960, epoch üst sınırı 50, erken durdurma sabrı 20, batch 4 ve seed 42 olsun. Sağ-sol FDI kodlarını korumak için yatay çevirme kapalı kalsın. Dikey çevirme ve mosaic de referans deneydeki gibi kapalı olsun.
- YOLO26 destekli bir Ultralytics sürümünü ayrı Colab oturumunda seç. Her adayın modelini yükleyip kısa bir eğitim ve tahmin çalıştır. Başarılı sürümü sabitle. Medium modelleri bu ortak ortamda çalıştır. Mevcut nano sonucu Ultralytics 8.3.200 ile alındı. Sürüm etkisini ayırmak gerekirse nano eğitimini de ortak ortamda tekrarla. GPU belleği batch 4 için yetersizse karşılaştırılan yeni koşulara ortak bir batch seç ve farkı kaydet.
- **Epoch kararını doğrulama eğrisiyle ver.** Nano koşusunda doğrulama kutu mAP50–95, 34. epoch’ta %57,19 ve 50. epoch’ta %56,81 idi. Medium modeller 50’ye yaklaşırken hâlâ iyileşiyorsa finalistleri aynı koşullarda 100 epoch üst sınırı ve 20 epoch sabırla yeniden karşılaştır. En iyi doğrulama ağırlığını sakla. [Referans epoch kayıtları](https://github.com/BayramEnesAtay/PanoraDent/blob/c75f776/results/tooth_detector/results.csv)
- Her koşuda **doğrulama kutu mAP50–95** ile en iyi epoch’u seç. Seçilen dört ağırlığı aynı 95 test görüntüsünde değerlendir ve sonuçları birlikte raporla. Masaüstü için aynı CPU’da, aynı görüntüler ve güven eşiğiyle, modeli bir kez yükleyip ısındırdıktan sonra görüntü başına medyan tahmin süresini ölç. Komşu FDI kodlarının karışmasına, kaçırılan dişlere ve aynı FDI’ın tekrarlanmasına da bak.

### Ortak test sonucu ve deney kapsamı

| Model | Doğrulama kutu mAP50–95 | Test kutu mAP50–95 |
|---|---:|---:|
| YOLOv8n | %57,19 | %51,64 |
| YOLOv8m | %57,67 | %53,90 |
| YOLO11m | **%58,15** | %53,45 |
| YOLO26m | %57,97 | **%54,10** |

YOLOv8n’in doğrulama skoru önceki eğitimin CSV kaydından, üç medium modelin skoru dışa aktarılan ağırlıkların doğrulamasından geliyor. Test sütunu dört modeli aynı 95 görüntüde ölçen `model_test_comparison.csv` dosyasından alındı. YOLO11m doğrulamada, YOLO26m ortak testte önde. Testte üç medium model arasındaki fark 0,65 yüzde puanın altında.

- **YOLO26n deneyi** ancak masaüstü ölçümünde mevcut ağırlıklar hedeflenen hızı karşılayamazsa gündeme gelecek. O durumda 26n için soru, CPU’da hız kazanırken diş tespiti ve FDI doğruluğunun ne kadar değiştiği.
- **YOLO26l deneyi** mevcut bütçede öncelikli değil. COCO’daki artış DENTEX’te ölçülecek kazanımı söylemiyor. Kutulu deney kapasite etkisini YOLOv8n ve YOLOv8m, aile farkını üç medium koşu ile kapsadı.
- **Sonraki eğitim bütçesi diş maskelerine ayrılacak.** Komşu dişlerin dikdörtgen kutuları iyi yerleştiğinde bile kesişebilir. Her dişin konturunu göstermek için örnek segmentasyonuna geçiyoruz.

## 2. Her dişe ayrı maske

**Veri kontrolü eğitimden önce gelir.** Hazırlanan YOLO tespit etiketleri kutu koordinatları içeriyor. Ham DENTEX enumeration kayıtlarında varsa segmentasyon koordinatlarını birkaç röntgene çiz. Köklerin ve diş kenarlarının gerçekten izlendiğini, her konturun doğru FDI ile eşleştiğini kontrol et. Uygun konturlar yoksa numaralı diş maskeleri içeren bir kaynağa geç. Örneğin UFBA-UESC’nin yeniden etiketlenen 450 görüntülük alt kümesinde örtüşen diş maskeleri de bulunuyor. Süt dişleri içeren bir kaynağı kullanırken 32 kalıcı FDI kapsamını ve kapsam dışı etiketlerin nasıl ele alınacağını bölmeden önce belirle. [Veri ve örtüşme örnekleri, Bölüm 2 ve Şekil 3](https://ivisionlab.ufba.br/doc/publication/2021/numbering-permanent-and-deciduous-teeth-via-deep-instance-segmentation-in-panoramic-X-rays-preprint.pdf)

| Model | Nasıl çalışır? | Nasıl karşılaştıracağız? |
|---|---|---|
| YOLO26m-seg | Panoramanın tamamından her diş için FDI, güven puanı ve ayrı maske üretir. | Kutulu testte öne çıkan ailenin maske sürümü, ilk segmentasyon adayı. Başarısını maskeli doğrulama kümesinde ölç. |
| Mask R-CNN | Önce aday bölgeleri bulur, ardından her bölgede dişi sınıflandırıp maskesini çıkarır. | Aynı maskeli veri bölmesi ve FDI sınıflarıyla eğit. Özellikle bitişik dişlerde ve çok köklü azılarda iki modelin çıktılarını yan yana incele. |

Maskeli veri için hasta kimliği mevcutsa hasta bazında bölme yap ve aynı görüntünün kopyalarını aynı bölmede tut. İki modelin giriş çözünürlüğünü, ön eğitimini, eğitim bütçesini ve gerçek çalışma süresini kaydet. Ana seçim ölçütü **FDI sınıfını dikkate alan doğrulama mask mAP50–95** olsun. Ayrıca konuma göre eşleşen dişlerde FDI doğruluğunu ve kaçırılan diş sayısını raporla. Kutu ve maske skorlarını kendi görevleri içinde karşılaştır.

**Sınır hatasını yorumlama.** Gerçek maskede 1.000 piksel varsa, 10 pikseli kaçırıp dışarıya 10 piksel ekleyen tahminin IoU değeri 990/1.010, yaklaşık %98 olur. Ancak bu 10 piksel ince bir kök ucunu kapsıyorsa şekil hatası belirgin olabilir. Sonuç sayfasında aynı örnekler üzerinde gerçek konturu ve iki modelin tahminini göster. Kök ucu kaybı, komşu dişlerin birleşmesi ve doğru kontura yanlış FDI verilmesi ayrı hata örnekleridir.

### Tamamlanan YOLO26m-seg koşusu

Ham poligonlar aynı 634 röntgenle eşleştirildi ve 18.095 diş etiketi YOLO segmentasyon formatına dönüştürüldü. 444 eğitim, 95 doğrulama ve 95 test görüntüsü önceki bölmeleri koruyor. YOLO26m-seg eğitiminde en iyi doğrulama maske mAP50–95 skoru 16. epoch'ta %56,41 oldu. Eğitim 36. epoch'ta durdu. Dışa aktarılan ağırlığın ayrı doğrulama ölçümünde maske mAP50–95 %56,20, kutu mAP50–95 %58,08 olarak ölçüldü. [Doğrulama sonuçları](results/yolo26m_seg/README.md)

Colab önizlemesi yarı saydam maskeleri ve FDI numaralarını çiziyor.

### Ortak segmentasyon testi

Mask R-CNN ResNet-50-FPN v2, aynı 444/95/95 görüntü bölmesiyle eğitildi. En iyi epoch 9, doğrulama maske AP50–95 %51,57. Eğitim 29. epoch'ta durdu. Ortak COCOeval testinde Mask R-CNN maske AP50–95 %49,11, YOLO26m-seg %48,62 aldı. Kutu AP50–95 değerleri sırasıyla %48,71 ve %54,09. İki modelin maskeli performansı birbirine yakın. [Ortak test sonuçları](results/segmentation_comparison/)

Segmentasyon eğitimleri tamamlandı. Masaüstü entegrasyonunda tahmin süresi ve FDI tekrarları değerlendirilecek. Bir sonraki eğitim aşaması dental bulgular.

## 3. Masaüstüne aktarım ve deney kayıtları

Seçilen modelden alınan her maskeyi orijinal röntgen koordinatlarına taşı. Çene çeyreğine bir renk ailesi, yan yana dişlere ayırt edilebilir tonlar ver. Arayüzde yarı saydam dolgu ve ince kontur kullan. Kullanıcı listeden bir FDI seçtiğinde ilgili diş vurgulansın. Yakınlaştırma ve kaydırmada konturun diş üzerinde kaldığını, kesişen maskelerin ayrı ayrı seçilebildiğini ve boş tahminde görüntünün açıldığını kontrol et.

Her Colab koşusu için model adı, veri bölmesi, paket sürümleri, ayarlar, en iyi epoch, doğrulama ölçümleri, eğitim süresi ve örnek çıktılar birlikte saklanacak. Model ağırlıkları Drive’da tutulacak. Nihai raporda kutulu tespit ve maskeli segmentasyon için ayrı sonuç tabloları, seçilen modellerin test sonuçları ve aynı röntgen üzerinde görsel karşılaştırma bulunacak.

## 4. Dental bulgu deneyleri

DENTEX tanı alt kümesindeki 705 röntgen 493/106/106 olarak bölündü. Diş modeliyle ortak olan 260 panoramanın bölmesi korundu, aynı piksel hash'ine sahip görüntüler aynı bölmede tutuldu. Dört bulgu sınıfında 3.528 kutu etiketi hazırlandı.

İlk deney YOLO26m ile tam panoramada bulgu tespiti. En iyi epoch 24, 44. epoch'ta erken durdurma. Genel kutu mAP50–95 doğrulamada %32,27, testte %32,02. [Bulgu dedektörü sonuçları](results/yolo26m_findings/)

İkinci deney mevcut etiketlerden üretilen 9.627 diş görüntüsünde ResNet50 çok etiketli sınıflandırma. Dişin FDI kodu metadata olarak saklandı. 6.873/1.500/1.254 diş örneği aynı panoramik bölmelerden geliyor. %25 çevre payı ve ağırlıklı BCE kullanıldı. En iyi epoch 32. Macro AP doğrulamada %69,88, testte %65,53; macro F1 doğrulamada %69,26 ve testte %61,69. Eşikler doğrulama F1'ine göre seçildi ve testte sabit tutuldu. [Sınıflandırıcı sonuçları](results/resnet50_findings/)

## 5. Uçtan uca bulgu karşılaştırması ve mimari seçimi

Aynı YOLO26m-seg tahminleriyle iki bulgu modelini 106 doğrulama ve 106 test panoramasında FDI-bulgu çifti düzeyinde ölçtük. ResNet50 tahmin edilen maskeden %25 paylı kesit kullanırken YOLO26m tam panoramadan bulgu kutusu üretir. Bulgu kutusu, maske-kutu IoU değeri en az 0,20 olan en uyumlu dişe atanır. Her iki yaklaşımda eşikler testten önce sabitlendi.

| Mimari | Doğrulama Macro F1 | Test Macro F1 | Test Macro AP |
| --- | ---: | ---: | ---: |
| YOLO26m-seg + ResNet50 | %44,70 | %43,40 | %39,94 |
| YOLO26m-seg + YOLO26m | **%50,79** | **%44,51** | **%42,50** |

Birleşik sistem için ikinci yaklaşım seçildi. Test farkı küçük, ResNet50 genel recall ve periapikal lezyon F1'inde önde. 519 bulgulu FDI slotunun 495'i segmentasyon tahminlerinde mevcut (%95,38 kapsama); bu ölçüm lokalizasyon doğruluğunu tek başına göstermez. Periapikal lezyonun düşük performansı ve tekrarlanan FDI tahminleri uygulama sınırlılıklarıdır.

[Ortak değerlendirme sonuçları](results/end_to_end_findings/README.md) · [Proje özeti](docs/PROJE_OZETI.md)

Sonraki aşama seçilen iki YOLO modelini masaüstü arayüzüne entegre etmek, diş maskelerini ve bulguları birlikte göstermek, CPU tahmin süresini ve uygulama davranışını ölçmektir.


## 6. Dengeli örnekleme ve veri artırma deneyi

Bulgu tarafındaki periapikal lezyon sınıfının az temsil edilmesi nedeniyle mevcut YOLO26m 960 piksel bulgu ağırlığından yeni bir ince ayar deneyi başlattık. 78 periapikal lezyonlu eğitim panoraması üç kez örneklendi. 493 özgün eğitim panoramasından 649 liste girdisi oluştu. Yalnızca eğitimde ±5 derece dönüş, ±%3 kaydırma, ±%15 ölçek ve ±%15 parlaklık değişimi uygulandı. Doğrulama ve test bölmeleri korundu. AdamW, 0,0003 başlangıç öğrenme oranı, batch 4, 20 epoch üst sınırı ve 7 epoch erken durdurma ile çalışıldı.

En iyi epoch 2, durma epoch'u 9. Ortak 106 doğrulama panoramasında yeni modelin Macro F1 skoru %48,92, önceki modelin aynı hassas eşik seçimindeki Macro F1 skoru %51,23 oldu. Yeni model çürük F1'ini %44,61'den %47,04'e çıkardı ancak periapikal lezyon F1'i %33,33'ten %22,73'e düştü. Eğitim sınıflandırma kaybı düşerken doğrulama kaybının artması aşırı uyumla tutarlı. Örnekleme ve veri artırma birlikte değiştirilmiştir.

Doğrulama sonucuna göre masaüstü uygulamasında mevcut YOLO26m bulgu dedektörü korunacak. [Deney sonuçları ve gerekçeler](results/yolo26m_balanced_aug/README.md).


## 7. Bulgu karar eşiklerinin iyileştirilmesi

Mevcut YOLO26m bulgu dedektörünün ağırlığı ve segmentasyon modeli sabit tutuldu. 106 doğrulama panoramasında sınıf başına F1 eşikleri 0,01 adımlı tarama ile seçildi. Önceki eşik dizisi 0,35/0,20/0,15/0,25 yerine 0,39/0,14/0,15/0,26 seçildi. Eşikler test öncesi sabitlenerek aynı 106 test panoramasında ölçüldü.

| Eşik yaklaşımı | Doğrulama Macro F1 | Test Macro F1 | Test Macro Recall | Test TP / FP |
| --- | ---: | ---: | ---: | ---: |
| Önceki F1 | %50,79 | %44,51 | %43,49 | 245 / 280 |
| Hassas F1 | **%51,24** | **%45,13** | %46,01 | 278 / 380 |
| F2 | %47,13 | %44,75 | **%58,62** | 359 / 729 |

F1 deney karşılaştırmalarında ana ölçüt olarak korunmuştur. Hassas eşik dizisi testte 33 ek doğru bulgu sağlarken 100 ek yanlış pozitif üretti. Masaüstü prototipinde daha az yanlış pozitif için önceki doğrulama eşikleri (0,35/0,20/0,15/0,25) tercih edildi. Test bölmesi daha önce kullanılmış bir iç değerlendirme kümesidir. [Eşik karşılaştırması](results/finding_thresholds/README.md).


## 8. Transformer tabanlı alternatif (RT-DETR-L)

Panoramik görüntülerde dental bulgu tespiti ve diş eşleştirmesi için RT-DETR'nin başarılı sonuç verdiği [Eftimie ve ark., MethodsX 2025](https://doi.org/10.1016/j.mex.2025.103696) çalışmasından hareketle RT-DETR-L alternatifi değerlendirildi. Önceden eğitilmiş COCO ağırlığı, 1024 piksel giriş, aynı 493/106/106 veri bölmesi, 35 epoch üst sınırı ve 10 epoch erken durdurma kullanacak deney notebook'u hazırlandı.

106 doğrulama panoramasındaki ortak FDI-bulgu karşılaştırmasında YOLO26m Macro AP %45,50, precision %52,34, recall %51,67, Macro F1 %51,23; RT-DETR-L için sırasıyla %35,32, %40,79, %52,40 ve %42,12 ölçüldü. RT-DETR-L'nin recall değeri az miktarda yüksek olsa da Macro F1'i 9,11 yüzde puan daha düşük. Mevcut YOLO26m bulgu modeli ve önceki doğrulama eşikleri nihai masaüstü çözümü olarak korunuyor. RT-DETR sonuçları Colab ekranındaki yuvarlanmış doğrulama değerleridir; resmi test ölçümü ve epoch geçmişi henüz kaydedilmemiştir. [Deney sonucu](results/rtdetr_findings/README.md).
