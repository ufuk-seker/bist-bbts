# BIST100 Bottom-to-Bullish Transition Score (BBTS v3 HMM)

BIST100 (ve likit BIST30 hisseleri) günlük verisi üzerinde dipten dönüş ve yükseliş başlangıcının gücünü ölçen, sıfır look-ahead bias ilkesiyle tasarlanmış kantitatif model ve TradingView Pine Script v6 indikatörü.

## Dosya Yapısı
- `pine/bist100_bbts_v3_hmm.pine`: **Ana TradingView Pine Script v6 indikatörü** (5 bağımsız sütun + gömülü 3 durumlu nedensel HMM rejim filtresi + `A+ ONAY / CONF / TEPKİ / EARLY / AV / 70+` + 11 satırlı canlı pano).
- `pine/bist100_bbts.pine`: v2 yedek sürüm (HMM'siz).
- `bugun_tara.bat` & `src/daily_scanner.py`: Tek tıkla günlük BIST100 BBTS + HMM canlı tarayıcısı.
- `src/data_loader.py`: Aşama 1 veri indirme ve kalite denetimi (2020-07-27 hacim kırılması düzeltmeli).
- `src/features.py` & `src/evaluate_features.py`: Aşama 2 matematiksel özellikler ve tekil ablasyon testi.
- `src/bbts_model.py`: Aşama 3 BBTS 0–100 skor modeli ve dönem bazlı walk-forward backtest.
- `src/hmm_regime_test.py`: Aşama 4 yıllık genişleyen pencere (walk-forward) HMM karşılaştırması.
- `src/test_stocks.py`: 8 büyük BIST30 hissesi üzerinde genelleme testi.
- `src/compare_trend_filters.py`: `EMA50` vs `SuperTrend` vs `KAMA` vs `20g BOS` kıyaslama testi (`XU100` + 8 BIST30 hissesi).
- `run_all.py`: Tüm Python analiz hattını baştan sona çalıştıran tek komut betiği.
