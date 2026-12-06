# Panoramik İnceleme

Diş röntgenlerini yerelde açıp incelemek için hazırlanmış Python ve Qt masaüstü prototipi. Açık ve koyu temalar aynı diş odaklı yerleşimi kullanır. Uygulama son seçilen temayı hatırlar.

Windows PowerShell'de proje klasöründen çalıştırın:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app_desktop.py
```

Model ağırlığı için Google Drive indirme bağlantısı daha sonra bu bölüme eklenecektir. İndirdiğiniz ağırlığı `tooth_best.pt` adıyla proje köküne, `app_desktop.py` ile aynı klasöre yerleştirin.

**Görüntü aç** (Ctrl+O) ile yerel PNG, JPEG, BMP veya desteklenen TIFF dosyasını seçin ve **Analiz et** düğmesine basın. Model CPU üzerinde çalışır. İlk analizde ağırlıklar yüklenir.

Model 32 kalıcı diş numarasını (FDI) tahmin eder. Tespit listesinden veya kutudan seçim yaptığınızda ilgili dişin yakın görünümü açılır. Model skoru, dedektörün tahmin skorudur. Bu ağırlığın etiketleri diş numaralarıyla sınırlıdır ve patoloji sınıflandırması içermez.

Aynı FDI numarası birden fazla kutuda tahmin edilirse adaylar listede işaretlenir. Durum çubuğu toplam kutu sayısını ve farklı FDI numarası sayısını gösterir.

Arayüz testleri:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m unittest -v test_app_desktop
```

Gerçek ağırlığı da çalıştırmak için önce `$env:PANORAMIK_REAL_MODEL = "1"` ayarlayın. Test varsayılan olarak projedeki sentetik röntgeni kullanır. Yerel bir röntgeni kullanmak için `PANORAMIK_TEST_IMAGE` değişkenine dosya yolunu verin.
