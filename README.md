# SemEval-2027 Task 2: DiCo-NLI

## Track 1 --- English

本專案為 SemEval-2027 Task 2: DiCo-NLI（Track 1, English）的實驗紀錄，內容包含資料分析、Baseline 模型比較，以及 Checkpoint 2、Checkpoint 3 的模型實驗與評估結果。

## 1. 任務簡介

DiCo-NLI
以兩個短語（`text1`、`text2`）為輸入，判斷兩者之間的語意關係，共分為四類：

| Label                 | 說明               |
|:----------------------|:-------------------|
| `FORWARD_ENTAILMENT`  | text1 蘊涵 text2   |
| `BACKWARD_ENTAILMENT` | text2 蘊涵 text1   |
| `EQUIVALENCE`         | 兩個短語語意等價   |
| `NEGATIVE_OTHER`      | 不屬於以上三種關係 |

主要評估指標：

-   **Weighted F1**：依各類別樣本數加權計算的 F1-score。
-   **SoftCons**：評估原始句對與反向句對的預測是否符合對應的反向標籤關係。
-   **HardCons**：評估原始句對與反向句對是否都預測正確。

## 2. Repository 結構

``` text
SemEval-2027-Task-2-DiCo-NLI/
│
├── EDA_outputs/
│
├── Baseline/
│   ├── deberta_v3_base/
│   ├── nli_deberta_v3_base/
│   └── modernbert_base/
│
├── checkpoint2/
│   ├── E1/ ... E9/
│   └── shared_models/
│
├── checkpoint3/
│   ├── A0_LS0.1_gamma0_lambda0/
│   ├── B0_LS0.1_gamma1_lambda0/
│   ├── B1_LS0.1_gamma1_lambda0.1/
│   ├── B2_LS0.1_gamma1_lambda0.5/
│   ├── B3_LS0.1_gamma1_lambda1/
│   ├── B4_LS0.1_gamma1_lambda2/
│   ├── C1_LS0.1_gamma0_lambda0.1/
│   ├── C2_LS0.1_gamma0_lambda0.5/
│   ├── C3_LS0.1_gamma0_lambda1/
│   ├── C4_LS0.1_gamma0_lambda2/
│   ├── official_cache/
│   └── reports/
│
├── experiment_inventory.csv
├── experiment_summary.csv
├── copy_report.csv
├── baseline_copy_report.csv
├── .gitattributes
├── .gitignore
└── README.md
```

## 3. EDA --- 資料分析

`EDA_outputs/`
存放資料探索與分析結果，包含資料分布、文字長度、句對差異及標籤關係等分析圖表與資料檔。

| 主要檔案                        | 內容                           |
|:-------------------------------|:-------------------------------|
| `01_train_dev_label_pct.png`   | Train 與 Dev 資料集的標籤比例  |
| `02_word_count_hist.png`       | 文字詞數分布                   |
| `03_length_difference_box.png` | 句對文字長度差異               |
| `04_jaccard_box.png`           | 句對 Jaccard 相似度分布        |
| `05_reverse_label_matrix.png`  | 正向與反向句對的標籤對應關係   |
| `dev_pair_check.csv`           | Dev 資料中句對與標籤的檢查結果 |
| `dev_with_eda_features.csv`    | 加入 EDA 特徵後的 Dev 資料     |
| `eda_summary.txt`              | 資料分析摘要                   |
| `jaccard_by_label.csv`         | 各標籤的 Jaccard 相似度統計    |
| `label_distribution.csv`       | 各資料集標籤數量統計           |
| `length_summary.csv`           | 文字長度相關統計               |

資料分析圖表用於觀察類別分布、文字長度與句對相似度等特性，作為後續模型訓練與結果分析的參考。

## 4. Baseline

`Baseline/`
保存三種預訓練模型的基礎訓練與評估結果，作為後續實驗比較的基準。

| 資料夾                 | 模型                |
|:-----------------------|:--------------------|
| `deberta_v3_base/`     | DeBERTa-v3-base     |
| `nli_deberta_v3_base/` | NLI-DeBERTa-v3-base |
| `modernbert_base/`     | ModernBERT-base     |

各模型資料夾依實際實驗內容保存訓練設定、預測結果與評估輸出，包含：

-   `config.json`、tokenizer 相關檔案：模型與 tokenizer 設定。
-   `training_args.bin`：訓練參數紀錄。
-   `predictions*.csv`：模型預測結果。
-   `confusion_matrix*.csv`、`confusion_matrix*.png`：混淆矩陣數值與圖表。
-   metrics 或 per-class metrics 檔案：整體及各類別評估結果。

## 5. Checkpoint 2 --- E1 至 E9

`checkpoint2/` 保存以 DeBERTa-v3-base
為主的九組實驗，記錄不同訓練設定與推論方式的測試結果。

| 資料夾           | 內容                                                                     |
|:-----------------|:-------------------------------------------------------------------------|
| `E1/` 至 `E7/`   | 前期模型訓練與設定調整實驗                                               |
| `E8/`            | 整合資料增強、Label Smoothing、對稱化推論及多 Seed Ensemble 等策略的實驗 |
| `E9/`            | 後續模型實驗與多 Seed 結果紀錄                                           |
| `shared_models/` | 多組實驗共用的模型及相關檔案                                             |
  -----------------------------------------------------------------------

各實驗資料夾依執行內容保存 Seed
訓練結果、模型輸出、預測檔案與評估結果。部分實驗包含 single 與 symmetric
推論結果，可用來比較不同推論方式的表現。

## 6. Checkpoint 3 --- A0 至 C4

`checkpoint3/` 保存 Label Smoothing、Gamma 與 Lambda等參數組合的實驗結果，用來比較不同設定下模型的一致性表現。

資料夾名稱中的參數代表：

-   `LS`：Label Smoothing。
-   `gamma`：Gamma 參數。
-   `lambda`：Lambda 參數。

| Experiment |  LS | gamma | lambda |
|:-----------|----:|------:|-------:|
| A0         | 0.1 |     0 |      0 |
| B0         | 0.1 |     1 |      0 |
| B1         | 0.1 |     1 |    0.1 |
| B2         | 0.1 |     1 |    0.5 |
| B3         | 0.1 |     1 |      1 |
| B4         | 0.1 |     1 |      2 |
| C1         | 0.1 |     0 |    0.1 |
| C2         | 0.1 |     0 |    0.5 |
| C3         | 0.1 |     0 |      1 |
| C4         | 0.1 |     0 |      2 |

各實驗資料夾保存對應參數設定下的 Seed
結果、預測檔案及評估資料。`reports/` 存放實驗彙整報告；`official_cache/`
存放評估流程相關的快取檔案。

## 7. 常見實驗輸出檔案

各實驗資料夾會依實際執行流程產生不同檔案，常見內容如下：

| 檔案                     | 用途                                 |
|:-------------------------|:-------------------------------------|
| `metrics_single.json`    | 單方向推論的評估指標                 |
| `metrics_sym.json`       | 對稱化推論的評估指標                 |
| `predictions_single.csv` | 單方向推論預測結果                   |
| `predictions_sym.csv`    | 對稱化推論預測結果                   |
| `confusion_matrix*.csv`  | 混淆矩陣數值                         |
| `confusion_matrix*.png`  | 混淆矩陣圖表                         |
| `per_class_metrics*.csv` | 各類別 Precision、Recall 與 F1-score |
| `submission*.csv`        | 競賽提交格式的預測結果               |
| `seed_summary.csv`       | 多個 Seed 的實驗結果彙整             |
| `checkpoint_info.json`   | 模型 checkpoint 資訊                 |
| `trainer_state.json`     | Trainer 訓練狀態紀錄                 |

## 8. 實驗盤點檔案

Repository 根目錄另保存以下 CSV，方便查閱檔案與實驗資料：

| 檔案                       | 用途                                         |
|:---------------------------|:---------------------------------------------|
| `experiment_inventory.csv` | 列出實驗檔案的路徑、檔名、副檔名與大小等資訊 |
| `experiment_summary.csv`   | 彙整各實驗的檔案數量與資料量                 |
| `copy_report.csv`          | Checkpoint 2、Checkpoint 3 檔案複製紀錄      |
| `baseline_copy_report.csv` | Baseline 檔案複製紀錄                        |

註記:完整實驗結果保存在 Google Drive，由於檔案容量較大，GitHub 僅上傳部分實驗紀錄與分析結果。
