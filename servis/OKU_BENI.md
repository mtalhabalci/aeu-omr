# Nota okuma servisi

Musiki Akademisi uygulamasının çağırdığı servis: fotoğraf ya da PDF alır, MusicXML döndürür. Model v24'tür (tezin
son modeli v20'nin karışımı + 1.600 hakemli el yazısı porte; çözümleme kuralları açık). Tez v20'de kalır. Uygulamada ve servis yanıtlarında kaynak aldığımız açık kaynak
projenin adı geçmez (Talha'nın kuralı); MusicXML'deki `<software>` alanı `OMR_YAZILIM` ile verilir.

## Çalıştırma

    cd C:\projects\yl\homr
    C:\projects\yl\venv\Scripts\python.exe -m servis.nota_servisi

`127.0.0.1:8765` adresinde dinler. Model ilk açılışta yüklenir (~10 sn).

| Ortam değişkeni | Varsayılan | Ne işe yarar |
|---|---|---|
| `OMR_MODEL` | `training/architecture/transformer/pytorch_model_1-819bee2…pth` (v24) | ağırlık dosyası (git dışında) |
| `OMR_MODEL_SURUM` | `v24+kurallar-2026-10-16` | yanıttaki `modelVersion` |
| `OMR_YAZILIM` | `Musiki Akademisi OMR` | MusicXML `<software>` |
| `OMR_ANAHTAR` | boş | doluysa `X-Omr-Anahtar` başlığı buna eşit olmalı |
| `OMR_PORT` | `8765` | port |
| `OMR_GPU_SEGMENTASYON` | kapalı | `1`: porte bulma da ekran kartında |
| `OMR_TEMPO_MODEL` | `training/architecture/tempo/tempo_okuyucu_1.pt\|_2.pt\|_3.pt` | tempo okuyucuların ağırlıkları (git dışında), `\|` ile ayrılmış; birden çoksa oylar, çoğunluğun okuduğu geçer; hiçbiri yoksa tempo okunmaz |
| `OMR_TEMPO_ARALIK_MODEL` | `training/architecture/tempo/tempo_okuyucu_aralik.pt` | aralıkları (♩ = 72–84) daha iyi okuyan ikinci okuyucu; yalnız aralık okuduğu yerde kullanılır, yoksa atlanır |
| `OMR_TEMEL_MODEL` | `training/architecture/transformer/pytorch_model_331-e103465…pth` | çok sesli porteleri okuyan temel model (v24'ün ince ayara başladığı homr koşusu 331; git dışında). Dosya yoksa servis yine açılır, bütün porteleri v24 okur |
| `OMR_COKSES_B` | kapalı | `1`: akor ve ikinci ses yazılır, tek porteli sistemler de iki modelle okunur (aşağıda "Çok seslilik") |
| `OMR_TOPLU_PORTE` | `0` | bir sayfanın portelerinden en çok bu kadarı birlikte okunur; `0`/`1`: tek tek. Her porte tek başına okunduğu gibi okunur, notalar ve güvenler son bitine kadar aynı (`training/architecture/transformer/exact_batch.py`). Önerilen `4`: okuma ~%30 hızlanır, tepe bellek artmaz (aşağıda "Süre") |
| `OMR_BASLIK_OKU` | `1` | `0`: başlık bilgisi okunmaz. `baslikBilgisi` uyarısız `null` döner; MusicXML'de eser adı, bestekâr, güfte, makam, form ve usul olmaz. Künyesi katalogdan gelen toplu okuma içindir: eser başına ~1 sn kazandırır. Gerisi başlık okunduğundaki gibidir, bayt bayt (aşağıda "Süre") |
| `OMR_BELLEK_BIRAK` | kapalı | `1`: her okumadan sonra glibc'nin `malloc_trim(0)`'ı boştaki belleği sisteme geri verir. Yalnız Linux'ta çalışır, başka yerde bir şey yapmaz; okumayı değiştirmez (aşağıda "Süre") |
| `OMR_SOZ_OKU` | kapalı | `katman`: dijital PDF sayfalarının (notası çizim olarak basılmış, `kaynak: dijital`) metin katmanındaki sözler, altında durdukları notalara MusicXML `<lyric number="kıta">` olarak yazılır (`syllabic` hep `single`: baskılarda heceler arasında tire yok). `1`: metin katmanı olmayan sayfalarda (tarama, fotoğraf) sözler OCR'la okunur (RapidOCR latin tanıyıcısı, 18.11.2026'dan beri imajda; resimli sayfaya ~9 sn, okuma süresine ~%37 ekler). OCR'ın sözleri az ya da belirsizse (`heceSayisi` < 20 ya da `guven` < 0,85) yazılmaz; başlıkta güvenle okunan sözsüz formda (peşrev, saz semaisi, longa, sirto) OCR çalışmaz (aşağıda "Sözler"). Çok partili eserler sözsüz kalır; söz adımı hata verirse okuma sözsüz sürer. Kapalıyken cevap bayt bayt aynıdır (aşağıda "Sözler") |
| `OMR_VOLTA_ONAR` | `1` | `0`: voltalar okunduğu gibi yazılır. Varsayılan: başı okunamamış voltanın başı konur, hiç kapanmayan 3. volta ile önündeki tekrar yazılmaz, başıboş volta kapanışı atılır; ilk ikisi `uyarilar`'a yazılır. Notalar, süreler ve ölçüler değişmez (aşağıda "MusicXML yapısı") |
| `OMR_DONANIM_ONAR` | `1` | `0`: her porte okunduğu donanımla yazılır. Varsayılan: tek partili bir notanın porteleri birden çok donanımla okunmuşsa, okuması kararsız olan porte öteki portelerin donanımını alır; `uyarilar`'a ve `porteler[].donanim`'e yazılır. Porteler tek donanımla okunmuşsa hiçbir şey değişmez, ek süre olmaz (aşağıda "MusicXML yapısı") |

## Uç noktalar

- `POST /v1/omr` — multipart `dosya` (JPEG, PNG, WebP, PDF; en çok 20 MB), isteğe bağlı `tur` (`basili` |
  `el_yazisi`; tek model ikisini de okur, yalnız geri yazılır) ve `sayfalar` (yalnız PDF: 1 tabanlı aralık listesi,
  ör. `"1-3,5"`; boşsa bütün sayfalar; resimde yok sayılır). Yalnız seçilen sayfalar okunur; MusicXML yalnız onları
  içerir ve ölçüler yine 1'den boşluksuz numaralanır. Yanıt: `musicxml`, `modelVersion`, `olcuGuven`
  (`[{olcu, guven}]`, ölçü numaraları MusicXML'dekiyle aynı), `uyarilar`, `porteSayisi`, `sayfaSayisi` (okunan),
  `toplamSayfa`, `sayfalar` (okunan sayfa numaraları), `sureMs`, `yanitSurumu` (yanıt biçiminin sürümü, şimdi 2)
  ve `cokSesli` (okunan sistemlerden birinde birden çok porte varsa `true`: akolad, köşeli parantez ya da ortak
  ölçü çizgisiyle bağlı porteler; uygulama tam gösteremeyeceği bir notayı buradan anlar). `porteler`: okunan her porte için
  `{porte, sayfa, kutu: [x0, y0, x1, y1], olcuBas, olcuSon, sistem, parti, partiPortesi, okuyan, aeuDenetlenmeli,
  ustSesKirpildi, donanim}`
  (`sistem`'den `ustSesKirpildi`'ye kadar olanlar yanıt sürümü 2 ile geldi; "Çok seslilik"e bakın. `donanim`:
  `"duzeltildi"`, `"uyusmuyor"` ya da `null`; "MusicXML yapısı"na bakın). `porte` bütün sayfalar boyunca artan sıra numarasıdır,
  çok porteli sistemde de her porte kendi numarasını alır. Kutu, porte çizgilerinin o sayfanın resmindeki
  piksel konumudur: fotoğrafta yüklenen resmin kendisi, PDF'te servisin 1920 piksel genişlikte çizdiği sayfa.
  Ölçü numaraları MusicXML'dekiyle aynıdır; satır sonunda bölünen bir ölçü iki portede de görünür, ölçüsü
  olmayan bir portede ikisi de `null`'dır. `sayfaResimleri`: okunan her sayfa için `{sayfa, genislik, yukseklik,
  dpi, kaynak}` (fotoğrafta `dpi` `null`). Kullanıcı düzeltmelerinin porte görüntüsüne eşlenmesi içindir.
  `kaynak`: `fotograf` (resim yüklendi), `tarama` (PDF sayfası bir resim: taranmış ya da fotokopi) ya da `dijital`
  (PDF sayfası nota programından çıkmış çizim). Tarama ve fotoğrafta okuma, özellikle tempo, daha az güvenilirdir.
  `tempolar`: sayfada yazılı tempo işaretleri (♪ = 112 gibi), her biri `{olcu, birim, noktali, deger, aralik,
  guven, porte, sayfa, kutu}` (kutu: işaretin sayfa resmindeki yeri); `birim` MusicXML adıyla (`eighth`,
  `quarter`, …). Aralık yazılmışsa (♩ = 72–84) `aralik` `[72, 84]`, `deger` ortası (78); değilse `aralik` `null`.
  Dörtlük karşılığı dakikada 20–300 dışında kalan okuma yanlış sayılır ve gönderilmez. Aynı işaret MusicXML'de o
  ölçünün başında `<metronome>` (aralıkta `<per-minute>72-84</per-minute>`) ve dörtlük cinsinden `<sound tempo>`
  olarak yazılır. İşaret okunamadıysa liste boştur; uygulama usule göre varsayılan tempoyu kullanır. `?kuyruk=1` ile iş kuyruğa alınır ve hemen
  `{"isId", "sayfaSayisi", "toplamSayfa"}` döner (202). İşler yalnız bellekte durur; servis yeniden başlarsa iş
  kaybolur (`GET` 404 döner, uygulama yeniden gönderir).
- `GET /v1/omr/{isId}` — `{"durum": "isleniyor" | "tamam" | "hata" | "iptal", "islenenSayfa", "islenenPorte", ...}`;
  ilerleme her sayfa bitince güncellenir.
- `DELETE /v1/omr/{isId}` — süren iş bir sonraki porteden önce durur ve `durum: "iptal"` olarak kalır (202,
  `{"isId", "durum": "iptal ediliyor"}`); bitmiş, hatalı ya da iptal edilmiş iş silinir (200, `"silindi"`); yoksa 404.
- `POST /v1/sayfa-sayisi` — multipart `dosya` → `{"sayfaSayisi"}` (resim 1).
- `GET /v1/saglik` — `{"modelVersion", "cihaz"}`
- Hatalar: `{"hata", "mesaj"}`; 400 `gecersiz_tur` / `bos_dosya` / `gecersiz_sayfalar`, 401 `yetkisiz`, 413
  `dosya_cok_buyuk`, 415 `desteklenmeyen_dosya`, 422 `porte_bulunamadi`, 500 `ic_hata`.

## Ölçü güveni

Her satırın güveni, modelin seçtiği ritim, perde ve arıza olasılıklarının en küçüğüdür; ölçü işareti, ölçü
çizgisi, tekrar ve volta satırlarında yalnız işaretin kendisi sayılır. Ölçünün güveni içindeki satırların en
düşüğüdür. 0,5'in altı `uyarilar`'a yazılır. Örnek: basılı Mus2 ve dizgi sayfalarda düşük güvenli ölçü yok, el
yazısı bir sayfada 32 ölçünün 5'i. Süreleri ölçü işaretini tutmayan ölçüler de numaralarıyla `uyarilar`'a tek
satırda yazılır ("Ölçü 6, 7: süreler ölçü işaretini tutmuyor; kontrol edilmeli."; ilk ve son ölçü yalnız
uzunsa, kısa olmaları ön vuruş olabilir); aynı numaralar `sureyiTutmayanOlculer` listesinde de gelir.

## MusicXML yapısı

- Notasız ölçü yazılmaz; ölçüler 1'den boşluksuz numaralanır.
- İleri tekrar ölçünün `left` barline'ında, geri tekrar `right`'ta. Volta numaraları sırayla (1, 2); bitişi
  okunmamış birinci volta geri tekrarda, açık kalan son volta son ölçüde (`discontinue`) kapanır.
- Voltalar yazılmadan önce onarılır (`homr/volta_mend.py`; `OMR_VOLTA_ONAR=0` kapatır). Açık volta yokken bir
  ölçü çizgisinin ya da geri tekrarın hemen ardından gelen volta kapanışı, başı okunmamış bir voltanındır: o
  çizginin kapattığı ölçü volta olur (sayfalarda bu voltaların çoğu tek ölçü; başı en çok porte başında ya da
  numara yerine "MEYÂN'A", "KARAR" yazılı parantezlerde kaçıyor). Hiç kapanmayan bir 3. volta ve 2. voltanın
  sonundaki geri tekrar yazılmaz. Başka bir başıboş kapanış atılır; notadan sonra geldiyse ölçü çizgisi olur.
  `uyarilar`'a "Porte 7: bir voltanın başı okunamadı; parantezin bittiği ölçü volta sayıldı. Volta daha uzunsa
  kontrol edilmeli." ya da "Porte 9: hiç kapanmayan bir 3. volta okundu; …" yazılır. Notalar, süreler ve ölçü
  numaraları değişmez; atılan bir işaretin güveni artık ölçünün güvenine sayılmaz.
  Atkoşar el yazısı sınavında (230 eser) eski okumada 54 eserin ilk voltası 1 değildi ve 69 eserde hiç başlamamış
  bir volta kapanıyordu; ikisi de 0'a indi. 77 eserin voltaları değişti. Değişen 123 yer kör olarak sayfayla
  karşılaştırıldı: onarılmış okuma 113'ünde sayfaya daha yakın (78'inde tam uyuyor), 5'inde eskisi daha yakın
  (sayfada parantez olmayan bir çift çizgiye tek ölçülük volta), 5'i eşit ya da belirsiz.
- Donanım yazılmadan önce portelerin donanımları karşılaştırılır (`homr/key_mend.py`; `OMR_DONANIM_ONAR=0`
  kapatır). Her porte tek başına okunduğundan, her portede aynı basılan donanım kimi portede başka okunabiliyor:
  THM sayfalarında yanında küçük 2 olan bemol çoğu portede öyle, kimi portede düz bemol ya da Si ve Mi bemol
  diye okunuyor. Tek partili bir notanın porteleri birden çok donanımla okunmuşsa çözücüye, okunan her donanımı
  her portenin başında ne kadar olası bulduğu sorulur (`ScoreDecoder.score_signatures`; porte yeniden kodlanır,
  notalar yeniden okunmaz). Her porte her donanıma bu olasılıkla oy verir, ama hiçbirine en iyisinden 3,0'dan
  (log-olasılık) fazla karşı çıkamaz. Eserde okunan başka bir donanımın rakamı düşmüş hâli olan donanım (Si bemol
  2 okunan eserde düz Si bemol) her portede 2,0 daha az olası sayılır: okuyucu rakamı düşürüyor ve düşürdüğünde
  emin oluyor, rakam uydurmuyor (rakamlı basılmış 737 portenin 300'ünde rakam düşmüş, rakamsız basılmış 1.241
  portenin 1'inde rakam okunmuş). Bir porteden ötekine donanım değişimi 4,0'a mal olur; böylece birkaç porte
  süren başka bir donanım (geçki) yerinde kalır. İçinde donanım yeniden yazılmış bir porteden sonra değişim
  bedelsizdir. Porte, öteki portelerin donanımını yalnız çözücü onu kendi okumasından en çok 3,0 daha az olası
  bulduysa alır; okumasından emin porte donanımını korur. Donanımsız açılan porte donanımsız kalır. Çok partili
  notada ve temel modelin okuduğu portede kural çalışmaz.
  `uyarilar`'a "Porte 4: donanım öteki portelerdekinden farklı okunmuştu ve okuma kararsızdı; öteki portelerin
  donanımı yazıldı. Kontrol edilmeli." ya da "Porte 9: donanım bir önceki portedekinden farklı okundu. Eserde
  donanım değişmiyorsa bu portelerin donanımı kontrol edilmeli." yazılır. `porteler[].donanim` ilkinde
  `"duzeltildi"`, ikincisinde `"uyusmuyor"`, öteki portelerde `null`'dır. Donanımı değişen portenin notaları
  yeni donanıma göre yazılır; nota önündeki arızalar okunduğu gibi kalır. Yazılan donanım işaretlerinin güveni,
  çözücünün o donanıma o portede verdiği olasılıktır.
  Ölçüm (19.12.2026). Dört arşivden 270 eser okundu; 171'i birden çok donanımla okundu, bunların 165'inin
  (1.978 porte) doğru donanımı sayfadan gözle etiketlendi. Donanımı doğru porte, kural kapalı → açık: THM
  %52,8 → %84,3 (808 porte; 259 düzeldi, 5 bozuldu), TRT sanat müziği %60,4 → %62,4 (404; 23, 15), Üsküdar
  %81,1 → %84,3 (396; 14, 1), Atkoşar el yazısı %95,7 → %99,7 (370; 15, 0); toplam %68,0 → %82,7 (311 düzeldi,
  21 bozuldu). Bütün porteleri doğru eser 32'den 118'e çıktı. Eser içinde donanımın gerçekten değiştiği 172
  portenin doğru okunmuş 169'u korundu, kural hiçbirini bozmadı.
  Rakam kuralı olmadan toplam %77,8, THM %72,3 idi (246 düzelen, 53 bozulan): rakamsız okuma çoğunluktaysa ♭2'si
  doğru okunmuş porteye de düz bemol yazılıyordu. Kural yalnız rakamlı işaret okunan eserde bir şey değiştirir
  (okunan 270 eserin 16'sı, 139 porte); öteki üç arşivin sayıları onsuz da aynıdır. Seçenekler ve değerleri
  eserlerin yarısında ayarlandı (ayar yarısı). Öteki yarıda (83 eser, 1.015 porte) %65,5 → %82,9, rakam
  kuralsız %78,8. Ayar yarısında seçilen, rakam kuralına bir de "işareti eksik okuma" için tavan ekleyen
  seçenekti; tavan öteki yarıda bir şey kazandırmadığı için (837'ye karşı 841 porte) sade olan alındı, yani son
  seçim iki yarı da görüldükten sonra yapıldı.
  Kuralın bir şey bulmadığı 26 eserde yanıt, kural kapalıyken olanla bayt bayt aynı. Kural kapalıyken MusicXML
  kuraldan önceki servisinkiyle bayt bayt aynı (10 eser); yanıtta yalnız `donanim` alanı yeni.
  Zayıf yerleri: kalan 21 bozulmanın 15'i TRT'de. Kötü taramada çoğu portede bir işaret kaybolmuşsa kural onu
  işareti okunmuş porteden de alıyor (T10230'da Si koma bemolü 6 portede). Hâlâ yanlış kalan 321 portenin
  182'sinde doğru donanım eserin hiçbir portesinde okunmamış (THM'de ♭3 hiç okunmadı); kural bunları düzeltemez.
  Rakamlı basılan eserlerde donanımın gerçekten değiştiği yalnız 2 porte vardı: ♭2'den düz bemole geçen bir
  bölümün korunduğu sınanmış sayılmaz (okumasından emin porte yine donanımını korur). Tek donanımla okunan 99
  eserin donanımına bakılmadı, kural onlara dokunmaz. Etiketleri tek göz koydu; TRT taramaları kötü, 16 eserin
  etiketi kesin değil.
  Süre: birden çok donanımla okunan 15 eser ekran kartında 184,0 sn'den 201,5 sn'ye çıktı (eser başına ~1,2 sn),
  5 eser işlemcide 66,3 sn'den 83,5 sn'ye (eser başına ~3,4 sn). Tek donanımla okunan eserde ek süre yok. Rakam
  kuralı çözücüyü yeniden çağırmaz, süreyi değiştirmez.
- `location="middle"` barline yazılmaz. Süsleme (çarpma) notaları `<grace/>` ile gelir.
- Nota önüne yazılmış arıza ölçü sonuna kadar ve yalnız kendi oktavında geçerli sayılır; donanım bütün oktavları
  kapsar (`homr/makam_key.py`). Gerçek sayfalar böyle yazılmış: el yazısı ve eski baskı sayfaların etiketlerinde
  (290.674 nota) "yalnız kendi oktavı" ile "bütün oktavlar" 260 notada ayrışıyor; SymbTr 207'sinde "kendi
  oktavı"nın verdiği sesi doğruluyor, 33'ünde doğrulamıyor, 20'si hizalanmamış (`python -m
  training.check_octave_rule`, 19.12.2026). Mus2 tersini yapıyor: SymbTr'nin Mus2 baskılarında işaret öteki
  oktavı da kapsıyor (denetlenmiş 261.501 notada ayrışan 41 notanın 39'u). Mus2 baskısı bir sayfada bu yüzden on
  bin notada 1,5 nota yanlış seslendirilir; kural bilerek değiştirilmedi.
- Arıza adları SMuFL özniteliğiyle: AEU (`accidentalKomaFlat` …) ve THM 2/3 koma (`accidental2CommaSharp`,
  `accidental3CommaSharp`, `accidental2CommaFlat`, `accidental3CommaFlat`).

## Çok seslilik (yanıt sürümü 2)

v24 makam notasında ince ayar görürken çok sesliliği unuttu: akor yazmıyor, büyük portede alt porteyi atıyor, fa ve
do anahtarını sol anahtarı sanıyor. İnce ayarın başladığı homr temel modeli (koşu 331) bunları hâlâ okuyor ama AEU
arızalarını bilmiyor. Servis ikisini birlikte kullanır (çok seslilik sınavının karma okuyucusu,
`C:\projects\yl\cokses-sinav\RAPOR.md`).

**Okuma.**
- Porte bulucu porteleri sistemlere ayırır (akolad, köşeli parantez ya da ortak ölçü çizgisi bağlar). Bir sistemin
  porteleri artık büyük porte resminde birleştirilmez; her porte tek başına kesilip okunur.
- Birden çok porteli sistemde her porteyi önce temel model okur. Okuması akor, ikinci porte ya da sol anahtarı
  dışında bir anahtar gösterirse o okuma alınır (`okuyan: "temel"`). Göstermezse porteyi v24 okur (`okuyan: "v24"`),
  AEU arızaları da doğru gelir.
- Tek porteli sistemlere (makam notasının olağan sayfası) dokunulmaz: yalnız v24 okur, sonuç önceki servisle bayt
  bayt aynıdır.
- Sayfanın çoğu tek porteliyse, ne akoladı ne köşeli parantezi olan çok porteli bir "sistem" tesadüfen değen
  porteler sayılır (uzun sap, bağ, volta çizgisi) ve porteleri tek tek okunur.

**Parçalar.** Sistemin başındaki dikey işaretler sayfa resminde ölçülür (`homr/staff_groups.py`): akolad kıvrılır,
köşeli parantez düz ve kalın bir çubuktur, uçları dış çizgileri aşar; ince düz çizgi sistemin başlangıç çizgisidir.
- Akoladlı porte çifti tek parça olur: `<staves>2</staves>`, her notada `<staff>`, parça
  `<part-group type="start|stop"><group-symbol>brace</group-symbol>` içinde.
- Köşeli parantezli grup `group-symbol` `bracket` olan bir `<part-group>` olur, her portesi ayrı parça.
- Diğer her porte kendi parçasıdır.
- Parçalar en çok porteli sistemden (onların en sık görülen düzeninden) çıkar. Aynı sayıda portesi olan sistem
  porte porte aynı parçalara gider. Daha az portesi olan sistem, anahtarı ve akoladı en iyi uyan parçalara sırayla
  yerleşir; o sistemde olmayan parça tam ölçü susu alır.
- Bir sistemin bütün parçaları o sistemin en uzun okumasının ölçü sayısını alır; kısa kalan porte tam ölçü
  susuyla tamamlanır. Böylece yanlış okunan bir ölçü çizgisi parçaları yalnız kendi sisteminde kaydırır.
- Sistemin solunda porte adı yazılıysa (Soprano, Piano, S, A …) OCR ile okunur ve `<part-name>` olur. Adın
  okunduğu ilk sistem geçer. Okunamazsa ad eskisi gibi `Voice` (tek porte) ya da `Piano` (iki porte) kalır.
  Dar şerit OCR'a sayfa ölçeğinde girer (kâğıt tonunda bir tuvalde). Tek başına bir harf bazen okunmaz: "A"yı
  OCR her ölçekte zaman zaman "4" okur ya da hiç görmez.
- Alt portenin sesleri 5-8 numaralıdır (homr'un düzeni: porte başına 4 ses). Parçalar arası ölçü numaraları
  aynıdır.

**Akor ve ikinci ses (`OMR_COKSES_B`).**
- Kapalıyken (varsayılan) her porte tek çizgi olarak yazılır. Her vuruşta orada başlayan en tiz nota kalır, bir
  sonraki vuruşa kadar sürer ("üst ses"). Akordan en tiz perde kalır. Alttaki ses kıpırdarken tutulan üst nota orada
  kesilir ve kesilen notanın bağı düşer. Yalnız sus başlayan yerde en kısa sus kalır. `uyarilar`'a "Porte 3, 4:
  akor ya da ikinci ses vardı; yalnız üst ses yazıldı." satırı düşer.
- Açıkken (`OMR_COKSES_B=1`) temel modelin akorları ve ikinci sesleri yazılır: `<chord/>`, `<voice>`, `<backup>`.
  Temel modelin bazen ürettiği "susla başlayan akor" (geçersiz MusicXML) düzeltilir: sus akordan ayrılır,
  `<backup>` ile kendi sesi olur. Tek porteli sistemler de iki modelle okunur (tek portede akor için), bu yüzden
  makam sayfası da iki kat sürer. Temel model akor görmezse yine v24'ün okuması yazılır.

**Yanıt.**
- `yanitSurumu: 2`. `cokSesli`: bir sistemde birden çok porte ya da akolad/köşeli parantez varsa `true`.
- `porteler[]`'e eklenenler. Eski alanlar aynen durur; `porte` yine bütün sayfalar boyunca artan sıra numarasıdır.
  - `sistem`: 1'den başlar; aynı sistemin porteleri aynı numarayı taşır.
  - `parti`: 0'dan başlar, MusicXML'deki P1, P2, … sırası.
  - `partiPortesi`: 1'den başlar; parça içindeki porte, MusicXML'deki `<staff>` numarası.
  - `okuyan`: `"v24"` ya da `"temel"`.
  - `aeuDenetlenmeli`: temel model okuduysa `true`. Temel model AEU koma arızalarını tanımaz; bu portelerin arızaları
    düz diyez/bemol gelir, uygulama kullanıcıya göstermeli.
  - `ustSesKirpildi`: portede akor ya da ikinci ses vardı ve yalnız üst ses yazıldıysa `true` (`OMR_COKSES_B=0`).
    Böyle bir portenin düzeltilmişi yalnız üst sesi taşır; eğitim tarafı onu eksiksiz etiket saymaz.
- Tek porteli notada `sistem` her portede bir artar, `parti` 0, `partiPortesi` 1, `okuyan` `"v24"`,
  `aeuDenetlenmeli` `false`, `ustSesKirpildi` `false`.
- Temel modelin okuduğu portelerin numaraları `uyarilar`'da tek satırda gelir.

**Sınav (27.10.2026).** Çok seslilik sınavının 76 sistemi (`C:\projects\yl\cokses-sinav`, kitap telifli, depoya
girmez) servisin kendi yoluyla okundu, `olc.py` ile uzlaşılmış etiketlere göre puanlandı. Nota F1:

| Okuyucu | Hepsi | Büyük porte | Tek porte akor | Ezgi | Çok porte | Akor tam |
|---|---|---|---|---|---|---|
| Önceki servis | 0,42 | 0,32 | 0,47 | 0,94 | 0,30 | 0,32 |
| Sınavın karma okuyucusu (hazır porte kesitleri) | 0,90 | 0,90 | 0,95 | 0,95 | 0,87 | 0,88 |
| Servis, `OMR_COKSES_B` kapalı | 0,71 | 0,64 | 0,47 | 0,94 | 0,83 | 0,53 |
| Servis, `OMR_COKSES_B=1` | 0,88 | 0,85 | 0,94 | 0,94 | 0,90 | 0,85 |
| Servis kapalı, resme 60 px beyaz kenar | 0,74 | 0,68 | 0,51 | 0,94 | 0,84 | 0,56 |
| Servis `=1`, resme 60 px beyaz kenar | 0,905 | 0,896 | 0,951 | 0,944 | 0,899 | 0,89 |

- 50 çok porteli sistemin hepsinde parça yapısı doğru çıktı: 34 akoladlı çift, 12 köşeli parantez ya da bağsız
  porte, 4 ses + piyano.
- Kapalıyken alt porte artık var, perdesi doğru: büyük portede yazılan notaların %84'ü doğru (önceki servis %58),
  ama akorların alt sesleri yazılmadığı için bulunan %51. Fa ve do anahtarlı portelerde F1 0 → 0,64 (kenarlı 0,69).
- Sınav resimleri mürekkebin bittiği yerden kesilmiş. homr'un porte kesimi resmin kenarına değen büyük şekilleri
  siler; alt portenin aşağı saplı kirişleri böyle gidiyor. Beyaz kenar eklenince sonuç karma okuyucuya eşit. Gerçek
  sayfada porte ile kâğıt kenarı arasında boşluk olur; sıkı kırpılmış fotoğrafta aynı kayıp olabilir.
- Çıkan 152 MusicXML'in hepsi MusicXML 4.0 şemasına (XSD) uyuyor. `=1` çıktılarında 700 akor notası var; hiçbiri
  susla başlamıyor.
- Tek porteli 30 makam sayfasında (neyzen.com'dan 20, SymbTr Mus2'den 10) MusicXML önceki servisle bayt bayt aynı;
  yanıt da yeni alanlar dışında aynı. `OMR_COKSES_B=1` iken 27'si aynı: 3 sayfada 255 portenin 9'unda temel model
  akor gördü (sayfa başına 1-3 akor). Bu porteler temel modelden gelir ve AEU arızalarını kaybeder
  (`aeuDenetlenmeli`). 30 sayfanın süresi 967 sn'den 1.323 sn'ye çıktı.

**Süre ve bellek (27.10.2026, bu bilgisayar, yalnız işlemci, ekran kartı gizli).** Süre sayfa başına.

| | Önceki servis | `OMR_COKSES_B` kapalı | `OMR_COKSES_B=1` |
|---|---:|---:|---:|
| Açılıştan sonra bellek | 1.208 MB | 1.576 MB | 1.577 MB |
| Tek porteli sayfa (neyzen hicaz hümayun, 11 porte) | 35,4 sn | 35,4 sn | 55,5 sn |
| Piyano sayfası (Cemal Reşit Rey, 4 sistem, 8 porte) | 20,9 sn (alt porteler yok) | 52,4 sn | 55,1 sn |
| Piyano sayfası (s081, 5 sistem, 10 porte) | 13,8 sn (alt porteler yok) | 29,8 sn | 31,3 sn |
| Tepe bellek (üç sayfa) | 1.992 MB | 2.468 MB | 2.465 MB |

- İkinci model belleğe ~370 MB ekler, tepe bellekte ~480 MB.
- Tek porteli sayfa kapalıyken eskisi kadar sürer; `=1` iken her porteyi iki model okur, ~%55 uzar.
- Çok porteli sayfada her porte ayrı okunur (önceki servis iki porteyi tek resimde okuyordu). Temel model akor
  görürse v24 hiç çalışmaz; görmezse iki model de okur. Porte başına 3-6,5 sn.

**Sınırlar.**
- Temel modelin okuduğu portede AEU arızası düz diyez/bemol olur (`aeuDenetlenmeli`). Çok sesli AEU notası için
  kalıcı çözüm iki sesliliği de bilen yeni bir model (v25).
- Tenor anahtarı (sol-8) modellerin sözlüğünde yok; 8'i sayfadan ayrıca okunur (aşağıda "Oktav anahtarı").
- İç köşeli parantez (bir grubun içindeki ikinci parantez, keman I-II gibi) yazılmaz; yalnız dıştaki.
- Ses numaraları sap yönüne göre değil zamandaki çakışmaya göre verilir (sınavda ses ayrımı katı ölçümle %70).
- Tek porteyi saran köşeli parantez aranmaz; tek porteli sistem hep tek parçadır.

## Oktav anahtarı (tenor anahtarı)

Modellerin sözlüğünde 8'li sol anahtarı yok. Tenor portesi (altında küçük 8 olan sol anahtarı) `clef_G2` okunur ve
bütün sesler bir oktav tiz çıkar. Servis, okuması sol anahtarıyla başlayan her portede 8'i sayfa resminde arar
(`homr/octave_clef.py`):

1. **Anahtar.** Portenin başında porte çizgileri silinir (çizgi üstündeki kısa dikey mürekkep). Porte başına en yakın,
   üst çizgiyi aşan, alt çizgiye inen, orta çizgilerde de geniş olan uzun parça anahtardır. Köşeli parantezin ve
   akoladın çubuğu orada dardır.
2. **Rakam.** Anahtarın altındaki bantta (8va için üstündekinde), tek mürekkep parçasında üst üste iki delik aranır.
   Boyu rakam kadar olmalı, anahtarın ortasının altında ve ucuna yakın durmalı, iki yanı boş olmalı. Ölçü numarası,
   söz hecesi ve "O" (tek delik) böyle elenir. Anahtarın topuna değen 8 de bulunur. Bulanık ya da kaba baskıda 8'in
   bir deliği dolabilir; o zaman tek delik 8'in üst ya da alt gözü sayılır.
3. **OCR.** Başlık bilgisini okuyan RapidOCR'ın tanıyıcısı rakamın kutusunu okur. "8" okumazsa (güven iki delikte
   0,5'ten, tek delikte 0,55'ten azsa) anahtar düz sol sayılır.

Bulununca MusicXML'de anahtar `<clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>`
olur (8 üstteyse `1`), portenin notaları bir oktav pes (tiz) yazılır. `uyarilar`'a "Porte 3: sol anahtarının altında
8 var (tenor anahtarı); notalar porte üzerinde göründüklerinden bir oktav pes yazıldı. …" satırı düşer. 8 bulunmayan
sayfanın çıktısı değişmez.

Sistemin üst portesinin üstünde 8 aranmaz. Orada sistemin ilk ölçüsünün numarası durur, tam anahtarın üstünde
(sınavın porte kesitlerinde bir "4" ile bir "6" orada). 8. ölçüyle başlayan bir sistem 8va anahtarı sanılırdı.

**Ölçüm (27.10.2026).**

| Girdi | Tenor portesi (8'li) | Bulunan | Yanlış bulunan (8'siz portelerde) |
|---|---:|---:|---:|
| Sınavın 76 sistemi, servisin porte bulucusu | 7 | 7 | 0 / 140 |
| Kitabın 752 sistem resmi, servisin porte bulucusu | 72 | 56 | 0 / 1.364 |
| Hazır porte kesitleri (1.527; 35'inde porte bulunamadı) | 69 | 57 | 0 / 1.356 |

- Doğru cevap sınavda uzlaşılmış etiketler, kitapta ve kesitlerde envanterin anahtar sütunu. Kitap taramasında 85,
  kesitlerde 67 portenin anahtarı bilinmiyor (bulunan
  porte sayısı envanterle tutmadı ya da envanterde "?"); bunlar sayılmadı, aralarında 8 bulunan da yok. Bulunan 56
  sistem portesine ve 57 kesite tek tek bakıldı: hepsinde anahtarın altında 8 var, kutu 8'in üstünde.
- Kitapta kaçan 16 tenor: 7'si üç sayfanın (p193, p200, p201) pikselli taraması, 8 birkaç pikselden ibaret. 2'sinde
  8 ince, OCR "X" okuyor. 4'ünde OCR başka harf ya da düşük güvenle "8" okuyor. 2'sinde 8 topa kaynamış, aday
  çıkmıyor. 1'i kalın çizgili bir tarama, anahtar bulunamıyor.
- İki işaret birlikte gerekli. Tek başına şekil (iki delik) kitapta 54 aday verdi, hepsi 8. Tek delikli 16 adayın
  8'i 8, ötekiler "4", "6", "9", "A" (sistemlerin üst portesinin üstündekiler dahil; OCR hepsini eledi). Şekilsiz OCR, anahtarın altında sabit bir bantta sınavın
  7 tenorundan 5'ini okudu: iki taramada bant anahtarın topunu da aldı, "B" ve "g" okundu.
- Parti adları ("T", "Tenor") kullanılmıyor; sınavın 7 tenoru adsız da bulundu.
- Puan. Sınavın `olc.py`'si tenor portesini, iki anahtarın oktav farkı kadar kaydırarak karşılaştırır. Bu yüzden
  nota F1'i değişmedi (`OMR_COKSES_B` kapalı 0,713, açık 0,877); kaydırmak zorunda kaldığı porte 7'den 0'a indi.
  Sesler kaydırmadan, yazıldığı gibi karşılaştırılınca nota F1 kapalıyken 0,679 → 0,713, açıkken 0,845 → 0,877.
  Tenor portelerinin nota F1'i 0'dan 0,69–1,00'a çıktı (p226'nın tenoru bu sistemde yalnız sus).
- Sınavın 69 sistemi önceki çıktıyla bayt bayt aynı (kapalı ve açık). Değişen yalnız 7 tenor sistemi: anahtara
  `<clef-octave-change>-1</clef-octave-change>` eklendi, tenor notalarının `<octave>`'ı bir azaldı.
- Tek porteli 30 makam sayfası (neyzen.com'dan 20, SymbTr Mus2'den 10, önceki değişikliğin bayt sınavı): MusicXML
  ve yanıt `OMR_COKSES_B` kapalıyken de açıkken de önceki servisle bayt bayt aynı (30/30). Hiçbir portede 8
  bulunmadı.
- Süre: 8'siz portede arama ortalama 1,5 ms (en çok 17 ms); OCR yalnız aday bulununca çalışır, 8'li portede 8 ms.
  Bellek değişmez (OCR başlık bilgisi için zaten yüklü).

**Sınırlar.**
- Kötü taramada 8 kaçabilir; o porte eskisi gibi bir oktav tiz yazılır.
- 8 her portede ayrı aranır. Bir sistemde bulunup ötekinde kaçarsa parça sistemden sisteme bir oktav atlar.
- Sistemin üst portesinde 8va aranmaz. 15'li anahtar ve 8'li fa anahtarı hiç aranmaz.

## Süre (14.10.2026, bu bilgisayar)

| Sayfa | Porte | Ekran kartı | İşlemci |
|---|---:|---:|---:|
| Mus2, 2 sayfa (hicaz) | 16 | 13,6 sn | – |
| Dizgi, 1 sayfa | 8 | 6,6–7,0 sn | 11,2 sn |
| El yazısı, 1 sayfa | 8 | 7,0 sn | – |

### Porteleri birlikte okuma (08.11.2026, işlemci, 4 iş parçacığı)

10 eser (20 sayfa) ve 6 çok porteli sistem resmi (142 porte), tek süreç, makine boşken:

| | Toplam | Porte okuma | Sayfa/saat | Tepe bellek |
|---|---:|---:|---:|---:|
| Önceki kod | 362 sn | 171 sn | 199 | 4,33 GB |
| `OMR_TOPLU_PORTE=0` | 324 sn | 164 sn | 222 | 2,88 GB |
| `OMR_TOPLU_PORTE=4` | 275 sn | 106 sn | 262 | 2,68 GB |
| `OMR_TOPLU_PORTE=8` | 257 sn | 96 sn | 280 | 2,75 GB |

- Kapalıyken de ~%7 hızlı: tempo okuyucusu bir şeridin kesitlerini her modelden bir kez geçirir (aralık modeli
  üçüncü modelle aynı dosyaydı, iki kez okunuyordu).
- Toplu okumada tepe bellek düşer: çapraz dikkatin önbelleği her adımda kopyalanmaz.
- Okumaların aynı olduğu 240 girdide (150 eser, 200 sayfa, 1.630 porte; 90 çok porteli sistem, 299 porte) önceki
  kodla bayt bayt karşılaştırıldı: `4` ve `8` ile 240/240, kapalıyken 60/60 aynı (MusicXML ve yanıt, `sureMs` hariç).
- Önceki kodda tepeyi 9 porteli bir sistem resmi (1858×1358) çıkarıyordu: soldaki parti adı şeridi (46×1311) OCR'a
  16 kat büyüyerek giriyordu (9,7 sn, +2,1 GB). Şerit artık sayfa ölçeğinde okunuyor (`homr/part_names.py`); tepe
  bir Mus2 sayfasından geliyor. 428 çok porteli sistemde parti adı okuması toplam 507 sn'den 56 sn'ye, tepesi
  2,84 GB'tan 181 MB'a indi. Bu değişiklikle 240 girdinin 26'sında parti adları değişti; nota ve porte aynı.
- Okuma, sürecin önce ne okuduğuna bağlı değil: 247 girdi (240 ve 7 Atkoşar eseri) tek süreçte düz ve ters sırayla
  bayt bayt aynı. Önceden nota başı sayılan birkaç piksellik bir leke her okumada başka bir elips alabiliyor,
  bir ölçü çizgisini örtüp porte düşürebiliyordu (`homr/bounding_boxes.py`).
- `OMR_BASLIK_OKU=0` (aynı set, `OMR_TOPLU_PORTE=4`, art arda): 263 sn → 251 sn. Eser başına 0,4–1,4 sn, sistem
  resmi başına ~0,6 sn kazanç; tepe bellek aynı. Başlık bilgisi eserin portesi olan ilk sayfasında bir kez okunur.
  247 girdide başlık dışında her şey (MusicXML ve yanıt) başlık okunduğundaki gibi, bayt bayt.
- Uzun süren süreçte bellek (tek süreç, `OMR_TOPLU_PORTE=4`). 40 farklı eser okundu: süreç belleği (private)
  2,25 GB'tan ilk ~20 eserde 2,90 GB'a çıktı, sonraki 20 eserde 2,91–2,94 GB'ta kaldı. 7 eser 4 tur okununca da
  aynı: 2,9–3,0 GB'ta duruyor. Python'un kendi belleği (tracemalloc, numpy dahil) ilk okumadan sonra 1,4 MB'ta sabit.
  Okuma başına biriken bir şey yok. Linux'ta ise bir toplu okuma süreci ~25 eserde 1,6 GB'tan 3,4 GB'a çıktı:
  glibc, okumanın iş parçacıklarının bıraktığı belleği kendi arenalarında tutuyor. `OMR_BELLEK_BIRAK=1` bunu her
  okumadan sonra geri verir. glibc 2.31'de (WSL) dört iş parçacığının bıraktığı 1.282 MB, `malloc_trim(0)` ile
  63 MB'a indi; `MALLOC_ARENA_MAX=2` tek başına yalnız 1.028 MB'a indirdi.
  Sunucuda (Atkoşar, T=4, 08.11.2026) ayarsız süreç ~25 eserde 1,6 GB'tan 3 GB'a çıktı. `MALLOC_ARENA_MAX=2` ile
  ~52 eserde 3 GB'a vardı. Her okumadan sonra `malloc_trim(0)` ile ~80 eser boyunca eser aralarında 1,6–2,3 GB
  kaldı; okurken tepe 3,0 GB'a çıkıp hemen indi. Hız değişmedi (10 dakikada 32–33 eser).

## Örnekler

`servis/ornekler/`: aynı servisin okuduğu üç sayfa (Mus2 basılı hicaz, Erdinç Bal dizgi, Erdinç Bal el yazısı;
hiçbiri eğitimde yok), MusicXML ve yanıtın geri kalanı (`.json`). `python -m servis.ornek_uret` yeniden üretir.

## Sözler

`OMR_SOZ_OKU` açıkken yanıtta bir de `soz` alanı bulunur. Bayrak kapalıyken bu alan yoktur. Alanın içeriği:

- `kaynak`: sözlerin nereden geldiği. `katman` (PDF'in metin katmanı), `ocr`, `karma` (sayfaların bir kısmı
  katmandan, bir kısmı OCR'dan) ya da `null` (söz bulunmadı).
- `heceSayisi`: notalara yazılan hece sayısı.
- `bagsizHece`: okunduğu hâlde hiçbir notanın almadığı, bu yüzden yazılmayan hece sayısı.
- `kitaSayisi`: bir portenin altındaki en çok kıta sayısı.
- `sozluPorte`: sözü olan porte sayısı.
- `ortalamaGuven`: hecelerin ortalama tanıma puanı. Metin katmanında 1'dir.
- `guven`: `ortalamaGuven` × yazılan hecelerin payı. Söz yoksa `null`.
- `yazilmadi`: söz bulunduğu hâlde yazılmadıysa nedeni: `cok_partili`, `sol_anahtari_degil`, `hata`, `esik_alti`
  (OCR'ın okuduğu sözler eşiğin altında kaldı; sayılar okunanı gösterir) ya da `sozsuz_form` (başlıkta güvenle
  okunan sözsüz form yüzünden OCR çalışmadı). Yazıldıysa `null`.

OCR'la okunan sözlerin eşiği okuyucudadır (18.11.2026; uygulama yalnız MusicXML'deki `<lyric>`leri gösterir, `soz`
alanını okumaz):

- OCR'ın okuduğu portelerin heceleri için `heceSayisi` < 20 ya da `guven` < 0,85 ise hiç `<lyric>` yazılmaz,
  `yazilmadi` = `esik_alti` olur. Bir belgede hem metin katmanlı hem resimli sayfa varsa (`karma`) eşik yalnız OCR
  sayfalarına uygulanır; altında kalırsa o sayfaların sözü yazılmaz, metin katmanınınki kalır (`kaynak` `katman`).
- Metin katmanının sözleri eşiğe girmez, eskisi gibi yazılır (`guven` orada 1'dir).
- Başlıkta form peşrev, saz semaisi, longa ya da sirto okunduysa ve formun `guven`i ≥ 0,9 ise o eserde OCR hiç
  çalışmaz (`yazilmadi` = `sozsuz_form`). Form okunamadıysa ya da güveni düşükse OCR çalışır, çöpü eşik gizler. Bunun
  için `OMR_SOZ_OKU=1` iken başlık bilgisi ilk porteli sayfanın sözlerinden önce okunur; sonucu aynıdır.
- `guven` kalibre değildir. Pilotta eser ortalaması 0,85–0,98 çıktı, oysa hakemlerin ölçtüğü metin isabeti %46–98
  arasındaydı. İkisinin eser düzeyinde korelasyonu 0,6. Ortalaması 0,86'nın altındaki eserlerde isabet %46–76 kaldı.
  Atkoşar'ın örnek dışı ölçümünde (15.11.2026) `guven` ≥ 0,98 olan hecelerde bile metin isabeti %80 civarındaydı.
  Eşik bu yüzden metnin doğruluğunu garanti etmez; az ve belirsiz okunmuş sözü (sözsüz bir taramadaki çöp:
  notaarsivleri saz semaisi 6 hece, `guven` 0,69) ayıklar. Gerçek sözü de gizleyebilir: aşağıdaki kitap taramalarından
  2 sayfalık uşşak fantezi (117 hece, `guven` 0,82) eşiğin altında kalır.

`OMR_SOZ_OKU=1` ile, resimli sayfada (OCR):

- Doğruluk (15.11.2026, Atkoşar parti-001'den örnek dışı 10 eser, 841 hece, 3 hakemli kör kontrol): hecenin doğru
  notaya bağlanması %96,3 (%95 aralık 94,8–97,4); metin harfi harfine doğru %78,9, harf işareti ve büyük-küçük harf
  ayrımı sayılmazsa %93,6; kaçan hece %14,5; söz olmayan yazı %5,7. Hataların yarısı ı/i, ş/s, â/a. 17.11.2026 kural
  düzeltmeleri (aşağıda) bu ölçümden sonradır.
- Süre (18.11.2026; masaüstü 7600X, sunucu konteyneri gibi 4 çekirdek ve 4 iş parçacığı, arka planda iki düşük
  öncelikli süreçle; her dosya iki kipte ikişer kez, sırası değişerek): 8 dosya, 11 sayfa.

  | Sayfa | Okuma (`katman`) | OCR'lı (`1`) | Fark |
  |---|---|---|---|
  | Atkoşar el yazısı, 3 eser (6–10 porte) | 20,5–29,0 sn | 29,4–40,2 sn | +8,1–11,3 sn (%36–43) |
  | Kitap taraması, sözlü 3 eser, 4 sayfa (7–17 porte) | 24,3–47,3 sn | 34,0–69,4 sn | +9,7–22,1 sn (%30–47) |
  | Sözsüz tarama (saz semaisi, 2 sayfa) | 44,1 sn | 54,9 sn | +10,8 sn (%25) |
  | Dijital PDF (Üsküdar, 2 sayfa) | 40,1 sn | 38,2 sn | 0 (OCR çalışmaz) |

  Resimli 9 sayfada OCR sayfa başına ortalama 8,6 sn (5,7–11,5) sürdü; okuma sayfa başına 25,0 sn'den 34,1 sn'ye çıktı
  (%37). OCR ilk kullanımda 0,7 sn'de yüklenir ve 10 MB ekler; işlemin tepe belleği (2,47 GB) değişmedi. Bu ölçüm
  form atlamasından öncedir: saz semaisi taramasında başlık formu 0,905 güvenle okuduğu için OCR artık çalışmaz.

`OMR_SOZ_OKU=katman` ile (14.11.2026 ölçümü):

- Bir portenin söz bandı, porte boyunca altındaki şerittir; aşağıdaki porteye kadar sürer, en çok dört porte boyu olur.
  Bantta yazılar yüksekliklerine göre satırlara ayrılır ve en üstteki satır 1. kıta sayılır. Şunlar hece sayılmaz:
  - bölüm, saz ve tempo adları: ARANAĞMESİ, SAZ, MEYAN, Çabuk, Ağır...;
  - büyük harfle yazılmış başlıklar: tek kelime (RAST, ÜMC), çok heceli kelimeler (ARANAĞME, GİRİŞ SAZI) ya da
    kelimeleri bir boşluk arayla yazılmış satır (RAST MARŞ, tırnak içinde eser adı); usulün hece satırı (DÜM TEK TE
    KE). Büyük harfle yazılmış söz satırı ise söylenir: hecelerinin çoğu tek ünlülüdür ve heceler notalarının
    altına aralıklı dizilir (AK SA RAY DAN GE ÇER, HEY HEY HEY; 16.11.2026);
  - söz satırının yanında yazılmış kişi adı: düzenleyen ya da imza (Faruk Şahin), iki-dört kelime, her biri büyük
    harfle başlayan çok heceli kelime;
  - harfleri aralıklı yazılmış yönergeler;
  - nota yazı tipinin işaretleri (ünlüsüz tek harfler);
  - sayfa altındaki güfte metni (tam kelimelerden oluşan satırlar).
- Birden çok heceli bir kelime Türkçe hece kuralıyla bölünür.
- Her hece, ortasının altındaki notaya bağlanır. Notalar porte bulmanın bulduğu nota başlarıdır; yazılmış notalarla
  porte üzerindeki yerlerine göre eşlenir. Hece, sus, çarpma ya da bağın ikinci notası hece almaz.
- Ölçüm: Üsküdar baskısı 10 sözlü eser, 816 hece, 5 hakemli kör kontrol. Hecelerin hepsi doğru notada ve doğru yazılmış
  (%95 aralık %99,5–100), kaçan hece yok.
- Ölçülmedi: başka yayınevlerinin vektör PDF'leri (Mus2, MuseScore, Sibelius dışa aktarımları).

Taranmış sayfada (OCR ile okunan satırlar; 17.11.2026, Atkoşar) üç kural gevşer, çünkü OCR'ın kendi hataları gerçek söz
satırını atıyordu. Metin katmanında kurallar aynıdır (Üsküdar taraması: 8.441 eserde değişen satır yok):

- Kapanışı okunmamış parantez ("(-SAZ" yazılmış, ")" kaçmış) satırın sonuna kadar sürmez; yalnız açılan kelime atılır.
  Eskiden "göz le ri (-SAZ göz le ri nem" satırının "(-SAZ"dan sonrası atılıyordu.
- İki nokta yalnız satırın ilk iki kelimesinde, harften sonra gelirse künyedir (Güfte:, B.T.:). Uzatma noktaları ":"
  okunabildiği için ("ben de ği im :.SAZ") başka yerdeki iki nokta satırı atmaz. Sayı ancak yalnız rakamsa (07, 1963) ya
  da kelimede dört rakam varsa künyedir; harflerle karışık rakam yanlış okunmuş hecedir ("son" → "50n").
- Altı ya da daha çok kısa parçalı (yarısı en çok üç harf) büyük harfli satırda, OCR birkaç heceyi birleştirse de (EY Â
  HIDI GAYB AL ELI) yalnız heceler arasındaki boşluğa bakılır.
- 40 Atkoşar eserinde: 49 hece kazanıldı (gerçek söz), OCR çöpü 15 hece atıldı, kaybolan gerçek hece yok.
- `servis/soz_katmani.py --onbellek <klasör>`: eserin porteleri, nota başları ve OCR kelimeleri saklanır; kurallar
  değişince katman OCR'sız, saniyede yeniden yapılır.
