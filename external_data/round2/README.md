# 第二輪外部資料實驗

比較四個新來源的六種接法，主要指標為五折平均 Average Precision（AP）。每次只在 49 個既有欄位上追加一組資料。完整結果見 [兩輪平均與區間](results/summary.csv)、[逐折數據](results/folds.csv) 和 [相對 SCF 與付款類別的配對差值](results/contrasts.csv)。

## 結果摘要

兩輪共 12 種接法。相對於臨床基準，所有 AP 差值的個別及多重比較調整後 95% 區間都包含零。第一輪 SCF 的平均 AP 最高（0.247590）。本輪 GSS 與 NHDS 住院背景的平均 AP 相差 0.000009。

| 來源 | 平均 AP | 與臨床模型的 AP 差值 | AP 提高的折數 | 前 10% 額外命中筆數 |
|---|---:|---:|---:|---:|
| 臨床基準 | 0.246917 | — | — | — |
| SCF（第一輪） | 0.247590 | +0.000674 | 3/5 | +3 |
| GSS 社會互動 | 0.247455 | +0.000539 | 2/5 | +10 |
| NHDS 住院背景 | 0.247446 | +0.000530 | 4/5 | +5 |
| ACS 家戶背景 | 0.247184 | +0.000267 | 3/5 | +18 |
| NHTS 交通 | 0.246884 | −0.000032 | 2/5 | −3 |
| NHDS 推估 CCS | 0.246743 | −0.000174 | 2/5 | −9 |
| ACS 加入付款類別 | 0.246515 | −0.000401 | 1/5 | −7 |

差值以未四捨五入的 AP 計算。ACS 的付款類別版本能區分 267 種背景組合，一般版有 106 種。付款類別版在五折的 AP 均低於一般版，平均相差 −0.000669。NHDS 能替 32,851 筆原本分類有歧義的主診斷中的 32,832 筆提供外部眾數，但這項推估沒有提高平均 AP。兩個結果都顯示，增加可區分的群組或填補代碼，未必能把實際再入院的個案排得更前面。

## 比較條件

沿用 [團隊 repo](https://github.com/Roy4016/-diabetes-project/tree/4a1b13380405a98acfc7f59c4978101ce47f2c5c) 的 Raw ICD-9 + CCS CatBoost。99,343 筆住院、69,990 位病人。依病人分層五折，切分 seed 777，模型 seed 2026，深度 6，750 棵樹，學習率 0.035，L2 為 15，CPU 8 執行緒。模型與前處理參數均沿用第一輪。基準在五折的 AP、AUROC、Brier、前 10% 命中數等指標逐一與團隊報表核對。

## 新增來源

| 設定 | 來源及樣本 | 接法與特徵 |
|---|---|---|
| gss | [General Social Survey](https://gss.norc.org/get-the-data/stata.html)，2000 至 2008 年雙數年，14,853 人 | 年齡、性別、族群。信任他人、感到不快樂、財務不滿意，以及每週至少一次和親戚、朋友、鄰居共度晚間的比例，共 6 欄。 |
| acs | [2008 American Community Survey](https://www.census.gov/programs-surveys/acs/microdata/documentation.2008.html)，2,918,165 位住在一般住宅的居民，1,185,351 戶 | 先以 SERIALNO 連結 ACS 住戶與成員，再依年齡、性別、族群計算無車、獨居、近一年搬家、住宅支出占收入至少 30%、英語能力有限、低於貧窮線的比例，共 6 欄。 |
| acs_payer | 同一份 ACS | 沿用相同 6 欄。另以 UCI 付款代碼 MC、MD 近似 Medicare、Medicaid，分別取 ACS HINS3、HINS4 投保群體的統計。其餘使用不分保險的 ACS 數值。 |
| nhts | [2001 National Household Travel Survey](https://nhts.ornl.gov/download.shtml#2001)，157,078 人 | 依年齡、性別及家戶受訪者族群，計算家中無車、非駕駛者、無公共運輸可用、調查日未出行、回報步行旅次為零的比例，共 5 欄。 |
| nhds | [2007 National Hospital Discharge Survey](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHDS/nhds07/)，325,615 筆非新生兒出院紀錄 | 以每個 UCI 診斷的 ICD-9-CM 前綴查詢 NHDS 中任一診斷相符的住院紀錄。同一筆住院在相同前綴只算一次。每個診斷追加平均住院天數、診斷數、轉至長短期機構的比例與急診入院比例，共 12 欄。 |
| nhds_ccs | 同一份 NHDS，配合 AHRQ CCS | 對無法唯一分類的 ICD-9 前綴，取外部紀錄中加權最常見的 CCS 類別與占比。每個診斷增加 2 欄，共 6 欄。保留原始代碼及原有 CCS。 |

**付款類別屬探索性對照。** 沒有完整的 UCI 付款代碼對照表，MC、MD 的語義為假設。這兩碼合計 34,806 筆，約 35%。其餘紀錄使用一般 ACS 群組。保險種類與實際支付人可能不同。

所有社會調查分組按十歲年齡帶，80 歲以上合併。每個欄位排除不適用及無效回答，以 GSS WTSSPS、ACS PWGTP、NHTS WTPERFIN 加權。有效樣本少於 30 時依序改用年齡與性別、年齡、全體平均。NHDS 以出院權重估計，排除無法辨識的轉院或入院狀態。診斷支援量低於 30 筆時改用全體住院背景，無法判別的 CCS 則保留原分類。原本明確的類別占比欄設為 1，無從判斷者設為 0。[NHDS 代碼文件](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHDS/NHDS_2007_Documentation.pdf)及[覆蓋表](nhds_coverage.csv)。

各查表均由外部資料建立，沒有使用 UCI 的再入院標籤。只有同組平均，沒有辨認同一病人。UCI 未提供可精確配對的住院年份與地區，因此使用歷史時期的固定參考值。外部調查提供的是對既有人口屬性或診斷碼的不同描述。未驗證其他院所、後續年份或個人層級的效應。

## 檢驗方式

在各測試折內以病人為單位配對抽樣 5,000 次。同一病人的所有住院一起抽取，每個模型共用同一組抽樣權重。每次分別計算各折 AP，再取五折算術平均。區間針對已訓練模型的測試病人組成，不含重新切分或重新擬合的不確定性。

- `ci_low`、`ci_high` 是各組 AP 差值的 95% 百分位區間。
- `simultaneous_low`、`simultaneous_high` 同時考量兩輪 12 組與臨床模型的比較。每次取所有組別中心化差值除以其 bootstrap 標準差後的最大絕對值，以其第 95 百分位建立同時區間。下界高於零才視為通過這輪多重比較。
- `contrasts.csv` 是補充的逐組配對區間。前 10% 的名額按每折 1,986 筆計算，五折合計 9,930 筆。命中數以住院紀錄為單位。

## 重跑

使用上一層 [實驗設定](../METHODS.md) 中的環境與第一輪結果。請在上一層資料夾執行。若已具備第一輪全部預測，可略過第一行。

```bash
python run.py --prepare --join
python round2/screen.py gss acs acs_payer nhts nhds nhds_ccs --workers 3
python round2/evaluate.py --draws 5000
```

已附上 6 份群組查表，可直接離線訓練。若要從外部調查重建查表，在第一行完成後另執行以下指令。原始調查保存在本機 cache，下載來源與 SHA-256 見 [sources.json](sources.json)。

```bash
python round2/sources.py
python round2/prepare_demo.py
python round2/prepare_other.py
```
