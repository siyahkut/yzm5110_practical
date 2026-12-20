# 5S-Bench – Etiketleme protokolü v0.1

Girdiler: fotogerçekçi çalışma alanı görüntüsü, sabit denetim sorusu, geçerli çalışma alanı gereksinimleri. Görseller gerçek fabrika kaynaklı olmayacaktır. Görsel üretim yöntemi, model/sürüm, prompt ve düzenleme geçmişi ayrı manifestte kaydedilmelidir; prompt etiket değildir.

1. Önce kuralın alana uygulanabilirliğini belirle (`applicable`). Uygulanamazsa iki etiket de null; eğitim dışı.
2. Görüntüyü ve gereksinimi incele. Mevcut kanıt kesin karar vermeye yeterli mi? (`observable`).
3. Yeterliyse `compliant=true/false`, değilse `compliant=null`. Görünmeyen ekipmanı eksik kabul etme.
4. Asimetrik kanıt: örneğin tüm alan görünmese bile yasaklı nesne açıkça görülürse ihlal kararı verilebilir; yokluğunu doğrulamak ise tüm ilgili alanı gerektirebilir.
5. Gerekçe notu gir; belirsiz etiketleri ikinci değerlendiriciye gönder. Model girdisine gerekçe, etiket, split, dosya adı ve üretim prompt'u verilmez.
6. Aynı temel sahnenin düzenlenmiş, kırpılmış, farklı standartla eşleştirilmiş tüm sürümleri aynı `scene_group` ve aynı split içinde kalır. Görsel benzerlik kontrolü de yapılmalıdır.
7. S5.01 tek fotoğrafla ölçülemez; ilk eğitim kapsamı dışında tutulur. Uygulanamaz ile kanıt yetersizliği ayrı tutulur.

## İlk pilot
Üç alan: bakım tezgâhı, takım panosu, malzeme rafı. Her biri için 10 bağımsız fotogerçekçi sahne ailesi; uygun/ihlalli/kısmen görünür varyasyonlar. Önce 30 aile ile pilot yap, ardından çeşitliliği artır. Aynı görüntüye farklı gereksinimler uygulayarak metinsel koşullandırmayı test et. Train/val/test ayrımı aile bazında yapılmalı; pilot kesin performans iddiası için yeterli değildir.

## V2 atomik etiketleme

Her satır bir görüntü ve revizyonu belirli tek bir gereksinimi kapsar. Önce uygulanabilirliği yapılandırmayla karşılaştırın. Kural kapsam dışındaysa observable ve compliant null kalır. Kanıt yetersizse observable false ve compliant null olur. Yeterli kanıt için gözlemi ve karar gerekçesini kaydedin.

Bir nesnenin yokluğunu doğrulamak için ilgili bölgenin tamamı yeterli çözünürlükte incelenebilmelidir. Görüş dışında veya örtülü bir bölgeyi boş saymayın. Doğrulanmış ihlal kısmi görüntüde yeterli olabilir. Görünür sayım alt sınırı doğrulayabilir veya üst sınırı çürütebilir. Tersi için çoğunlukla tam kapsama gerekir. S5.01 zaman serisi gerektirir.

Aynı görüntüde değişen sayılar veya karşılaştırmalar için ayrı semantic_group kullanın. Eşdeğer çeviriler ve yeniden ifadeler aynı grupta, aynı etiketlerle kalır. Tüm sahne türevleri aynı scene_group ve split içinde tutulur. Üretim kaynağı ve insan incelemesi ayrı manifestte yer alır. Üretilmiş görüntüleri gerçek fabrika fotoğrafı olarak tanımlamayın. Ayrıntılar için dataset_schema_v2.md belgesine bakın.
