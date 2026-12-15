# 外部資料與實驗設定

主結果見 [五折比較](results/summary.csv) 和 [逐折結果](results/fold_results.csv)。七組皆使用單一 CatBoost。AP 是各測試折的 Average Precision 算術平均，差值以同次重跑的臨床模型為準。

## 第一輪調查

| 來源 | 平均 AP | 相對基準的 AP 差值 | AP 提高的折數 | 前 10% 命中筆數 |
|---|---:|---:|---:|---:|
| 僅臨床欄位 | 0.246917 | — | — | 2,831 |
| CPS ASEC | 0.247271 | +0.000355 | 3/5 | 2,849 |
| CE | 0.246815 | −0.000101 | 4/5 | 2,828 |
| SCF | **0.247590** | **+0.000674** | 3/5 | 2,834 |
| ATUS | 0.247260 | +0.000344 | 2/5 | 2,836 |
| CPS-FSS | 0.246716 | −0.000200 | 3/5 | 2,845 |
| 全部合併 | 0.246926 | +0.000009 | 3/5 | 2,832 |

所有差值均先以未四捨五入的 AP 計算。SCF 的平均 AP 最高，第 2、3、4 折提高。相對於團隊先前 [MEPS All-Disease Teacher 單一 CatBoost](https://github.com/Roy4016/-diabetes-project/blob/4a1b13380405a98acfc7f59c4978101ce47f2c5c/results/meps_all_disease_30d_transfer_seed777/summary.csv) 的 0.247298，SCF 高出 0.000292。MEPS 數字引用自團隊結果，未納入這輪訓練。SCF 相對於臨床基準的 95% 配對區間為 −0.000286 至 +0.001574，適合優先進行多個 seed 的驗證。詳見 [配對抽樣結果](results/paired_patient_bootstrap.csv)。

若追蹤名額固定為每折前 10%，ASEC 多命中 18 筆，五折分別增加 6、5、5、0、2 筆。SCF 多命中 3 筆。AP 衡量整體排序，前 10% 的命中數則直接反映有限名額能涵蓋多少再入院紀錄。

## 實驗設計

沿用 [團隊 repo 4a1b133](https://github.com/Roy4016/-diabetes-project/tree/4a1b13380405a98acfc7f59c4978101ce47f2c5c) 的 49 欄模型。原始 46 欄保留 ICD-9，再附上三個 AHRQ CCS 分組。以病人為單位進行五折分層交叉驗證，seed 777。每折直接讀取團隊已完成的內層驗證選擇，皆為深度 6、750 棵樹、learning rate 0.035、L2 15、模型 seed 2026。七組使用相同的訓練列、順序和參數，未重抽樣或加權 UCI 標籤。

UCI 共 99,343 筆、69,990 位病人、11,314 筆正例。每折取分數最高的 1,986 筆，合計 9,930 筆。表中的 top10_tp 是這些紀錄中實際在 30 天內再入院的筆數。wins 為 AP 高於本機基準的折數。

團隊 [原始報表](https://github.com/Roy4016/-diabetes-project/blob/4a1b13380405a98acfc7f59c4978101ce47f2c5c/results/ccs_catboost_5fold_seed777/summary.csv) 的 catboost_raw_plus_ccs 平均 AP 為 **0.246917**。本機依原程式重建各折，逐折的筆數、病人數、陽性率及 AP 均吻合，亦與本機先前保存的 seed 777 分配逐筆一致。每個 CatBoost 模型都固定使用 **8 個執行緒**。試跑時改為 2 或 5 個執行緒，基準 AP 分別為 0.246780 與 0.246451，足以影響小幅增益的判讀。正式比較全部使用 8 個執行緒。

## 2007 年調查與對應方式

同一調查年度可減少不同來源之間的年代差異。UCI 未提供每次住院的日期，因此無法逐案對齊年份，這是一項回溯性探索。群組背景只由 UCI 年齡、性別和族群查表得出，沒有個人收入、家庭財務或生活作息的實際量測值。原始臨床欄位不變。

| 實驗 | 資料與分析單位 | 新增欄位 | 對應方式 |
|---|---|---|---|
| ASEC | [Census 2007 CPS ASEC](https://www.census.gov/data/datasets/2007/demo/cps/cps-asec-2007.html)，206,639 人 | 個人年收入、失業率、低於貧窮線比例、大學以上比例 | 年齡、性別、族群 |
| CE | [BLS 2007 Consumer Expenditure Survey，表 3](https://www.bls.gov/cex/2007/standard/age.pdf) | 住房、娛樂、交通、食品年支出 | 消費單位參考人的年齡 |
| SCF | [Fed 2007 Survey of Consumer Finances](https://www.federalreserve.gov/econres/scf_2007.htm)，4,417 戶 | 總債務、儲蓄帳戶餘額、總資產、信用卡餘額 | 家戶參考人的年齡、性別、家庭族群 |
| ATUS | [BLS American Time Use Survey](https://www.bls.gov/tus/data/datafiles_2007.htm)，[多年度檔備份](https://github.com/UBICenter/time-use-services/blob/d82a2f87d23bf17ca108e797c524c783a1e106aa/data/atussum_0319.dat.gz) 中的 12,248 位 2007 年受訪者 | 每日工作、睡眠、工作往返、休閒、社交分鐘 | 年齡、性別、族群 |
| FSS | [USDA Household Food Security in the United States, 2007，表 5](https://ers.usda.gov/sites/default/files/_laserfiche/publications/46084/11227_err66.pdf#page=23) | 住在食物不安全家庭及食物安全程度極低家庭的人口比例 | 家庭族群 |
| All | 五份調查 | 共 19 欄 | 依各來源分別查表 |

- ASEC 使用 MARSUPWT。收入限 15 歲以上，失業率分母為 16 歲以上勞動人口，大學以上比例限 25 歲以上。收入對應前一曆年。ATUS 使用 TUFNWGTP。SCF 使用 WGT，五個插補版本各占五分之一，計算樣本數時只算一戶。
- 這三份微資料先以十歲年齡帶、性別、族群做調查加權平均。80 歲以上合併。每欄有效人數或戶數不足 30 時，依序用年齡加性別、年齡、整體平均。CPS 和 ATUS 先區分 Hispanic，再對應 White、Black、Asian 與 Other。
- CE 與 FSS 使用已發布的統計表，原始數值見 [published_2007.csv](published_2007.csv)。CE 按年齡區間重疊年數加權，例如 60–69 歲各取 55–64 與 65–74 歲組的一半。FSS 和 SCF 沒有獨立的 Asian 欄位，併入 Other。FSS 族群未知者使用全體比例。家戶的參考人與 UCI 病人的人口屬性只能近似對應。
- 19 欄合計只有 107 組數值。相同人口分組內，外部資料無法進一步區分個人。AP 變動可能來自模型對既有人口欄位的不同切分方式。這輪沒有驗證個人行為與再入院的因果關係。


## 第二輪調查

[第二輪實驗](round2/README.md) 加入社會互動、家戶、交通與住院背景等來源。[合併結果](round2/results/summary.csv) 列出兩輪共 12 種接法，以及病人配對抽樣 5,000 次的區間。各種接法相對於臨床基準的 95% 區間都涵蓋零。

## SCF 與模型權重

HGB 將三個 ICD-9 欄位換成 CCS 類別。CatBoost 同時保留原碼與 CCS。每折先固定兩個模型的預測，依權重加總再計算 AP。只有 CatBoost 加入 SCF。

- [固定比例](scf_blend/fold_grid.csv) 將 CatBoost 從 50% 加到 100%，每次增加 5 個百分點。最高分是看過測試折後的探索結果。
- [各折獨立選權重](scf_blend/validation_grid.csv) 在每個外層訓練折內，按病人留出 20% 做驗證。CatBoost 權重從 0% 到 100%，間隔 10 個百分點，採驗證 AP 最高的一組，再評估外層測試折。臨床與 MEPS 對照值取自[團隊逐折報表](https://github.com/Roy4016/-diabetes-project/blob/4a1b13380405a98acfc7f59c4978101ce47f2c5c/results/validation_selected_ensemble_seed777/fold_metrics.csv)。
- [HGB 參數](scf_blend/hgb_params.json) 固定為原五折實驗各折選出的設定。程式會檢查臨床模型在 50/50 和 30/70 下的逐折 AP 是否能重現。

## 重跑

使用 Python 3.12，建議另建虛擬環境。以下指令都在 `external_data` 目錄執行。CatBoost 的原始結果使用 Ubuntu 24.04、CPU 8 執行緒。請保留套件版本與資料順序。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/Roy4016/-diabetes-project.git cache/team
git -C cache/team checkout 4a1b13380405a98acfc7f59c4978101ce47f2c5c
python ../scripts/download_data.py
```

另外從 [AHRQ CCS for ICD-9-CM](https://hcup-us.ahrq.gov/toolssoftware/ccs/ccs.jsp) 取得 `Single_Level_CCS_2015.zip`，放在 `cache/`。已有檔案時可用環境變數 `TEAM_REPO`、`UCI_FILE`、`CCS_FILE` 指定團隊程式、UCI CSV 及 CCS 壓縮檔的位置。

只重跑 SCF 與臨床基準可直接使用隨附的[群組統計表](results/group_lookup.csv)。模型預測與病人層級的中間檔會留在 `cache/`。

```bash
python run.py --prepare --join --models baseline scf
python scf_blend/outer_hgb.py
python scf_blend/inner.py hgb
python scf_blend/inner.py cat
python scf_blend/compare.py
```

若要重跑兩輪所有來源，使用以下指令。第一輪使用 2,000 次病人配對抽樣，第二輪合併比較使用 5,000 次。重跑會更新結果表。

```bash
python run.py --prepare --join
python verify.py
python round2/screen.py gss acs acs_payer nhts nhds nhds_ccs --workers 3
python round2/evaluate.py --draws 5000
```

如需從第一輪的調查原始檔重建群組統計，在完成 `--prepare` 後執行 `python fetch_surveys.py` 與 `python features.py`。第二輪資料來源與建表步驟見[第二輪說明](round2/README.md)。
