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

### Bir sonraki çalışma oturumu

1. Ham DENTEX enumeration verisinde diş başına segmentasyon alanını incele. Birkaç panoramada konturları FDI numaralarıyla üst üste çiz. Özellikle komşu dişlerin, köklerin ve azıların etiketlerini kontrol et.
2. Konturlar boşsa veya dikdörtgen çıkarsa FDI numaralı gerçek maskeler sunan bir veri kaynağına geç. Erişimi ve etiket kapsamını doğrula. Aynı görüntüdeki komşu dişlerin ayrı maskeleri olduğunu görsel olarak kontrol et.
3. Uygun veriyle ortak eğitim, doğrulama ve test listesini sabitle. YOLO26m-seg için küçük bir Colab denemesi çalıştır ve tahmin maskelerini orijinal röntgenin üstünde göster. Mask R-CNN karşılaştırmasını aynı veri bölmesiyle hazırla. Bu oturumun hedefi veri kaynağını doğrulamak ve uygun etiketler erişilebilir durumdaysa kısa denemeyi tamamlamak.

## 3. Masaüstüne aktarım ve deney kayıtları

Seçilen modelden alınan her maskeyi orijinal röntgen koordinatlarına taşı. Çene çeyreğine bir renk ailesi, yan yana dişlere ayırt edilebilir tonlar ver. Arayüzde yarı saydam dolgu ve ince kontur kullan. Kullanıcı listeden bir FDI seçtiğinde ilgili diş vurgulansın. Yakınlaştırma ve kaydırmada konturun diş üzerinde kaldığını, kesişen maskelerin ayrı ayrı seçilebildiğini ve boş tahminde görüntünün açıldığını kontrol et.

Her Colab koşusu için model adı, veri bölmesi, paket sürümleri, ayarlar, en iyi epoch, doğrulama ölçümleri, eğitim süresi ve örnek çıktılar birlikte saklanacak. Model ağırlıkları Drive’da tutulacak. Nihai raporda kutulu tespit ve maskeli segmentasyon için ayrı sonuç tabloları, seçilen modellerin test sonuçları ve aynı röntgen üzerinde görsel karşılaştırma bulunacak.
