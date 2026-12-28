# SemEval-2027 Task 2: DiCo-NLI

## Track 1 --- English

本專案為 SemEval-2027 Task 2: DiCo-NLI（Track 1, English）的資料分析、模型訓練與實驗評估紀錄。內容依照專案進行順序分為資料探索（EDA）、Baseline、Checkpoint 2 與 Checkpoint 3，並保留各階段的主要預測結果、評估指標及實驗設定，方便檢視不同模型與方法的差異。

完整實驗輸出結果與模型權重保存在 Google Drive 雲端資料夾。由於檔案容量限制，GitHub 僅整理並上傳部分實驗紀錄、預測結果、評估資料及分析檔案；若需查看完整輸出，請以雲端資料夾中的資料為準。

## 1. 任務簡介

DiCo-NLI（Directional Consistency in Natural Language Inference）主要探討兩個文字片語之間的語意蘊涵關係，以及當句對順序反轉時，模型是否能維持相對應的判斷結果。

每筆資料包含兩個文字欄位 `text1` 與 `text2`。模型需要根據兩者的語意關係，將資料分類為以下四種標籤：

| Label                 | 說明               |
|:----------------------|:-------------------|
| `FORWARD_ENTAILMENT`  | text1 蘊涵 text2   |
| `BACKWARD_ENTAILMENT` | text2 蘊涵 text1   |
| `EQUIVALENCE`         | 兩個短語語意等價   |
| `NEGATIVE_OTHER`      | 不屬於以上三種關係 |

由於任務重視語意關係的方向性，因此除了檢查模型對原始句對的分類結果，也需要觀察交換 `text1` 與 `text2` 後，預測標籤是否符合對應的反向關係。例如，原本的 `FORWARD_ENTAILMENT` 在句對反轉後，應對應 `BACKWARD_ENTAILMENT`；`EQUIVALENCE` 與 `NEGATIVE_OTHER` 則不因句對順序交換而改變類別。

主要評估指標：

-   **Weighted F1**：根據各類別樣本數加權計算的 F1-score，用來衡量整體分類表現。
-   **SoftCons**：衡量原始句對與反向句對的預測分布，是否符合任務定義的方向一致性關係。
-   **HardCons**：衡量原始句對與反向句對是否同時符合正確的標籤對應關係。

## 2. Repository 結構

依照實驗階段整理，主要資料夾與檔案如下：

``` text
SemEval-2027-Task-2-DiCo-NLI/
│
├── EDA_outputs/  # 資料探索與分析結果
│
├── Baseline/  # 三種預訓練模型的基準實驗
│   ├── deberta_v3_base/
│   ├── nli_deberta_v3_base/
│   └── modernbert_base/
│
├── checkpoint2/  # 三種預訓練模型的基準實驗
│   ├── E1/ ... E9/
│   └── shared_models/
│
├── checkpoint3/   # A0 至 C4 參數實驗結果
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
├── experiment_inventory.csv  # 實驗檔案清單
├── experiment_summary.csv   # 實驗資料統計
├── copy_report.csv   # Checkpoint 實驗檔案整理紀錄
├── baseline_copy_report.csv   # Baseline 檔案整理紀錄
├── .gitattributes
├── .gitignore
└── README.md
```
各資料夾的用途與內容說明如下。

## 3. EDA --- 資料分析

`EDA_outputs/`
保存模型訓練前的資料探索（EDA）結果。分析內容包含資料集的標籤分布、文字長度、兩個片語之間的字詞相似度，以及句對反轉前後的標籤關係。

這些分析用來了解資料本身的特性，例如各類別的樣本數是否平均、兩個片語的長度差異，以及正向與反向句對的標籤是否符合任務設定。

| 主要檔案                        | 內容                           |
|:-------------------------------|:-------------------------------|
| `01_train_dev_label_pct.png`   | 比較 Train 與 Dev 資料集的各類別標籤比例  |
| `02_word_count_hist.png`       | 呈現文字詞數的分布情形                  |
| `03_length_difference_box.png` | 比較句對中兩個片語的文字長度差異               |
| `04_jaccard_box.png`           | 呈現不同標籤下句對的 Jaccard 字詞相似度分布     |
| `05_reverse_label_matrix.png`  | 檢視原始句對與反向句對之間的標籤對應關係   |
| `dev_pair_check.csv`           | Dev 資料集中句對及其標籤的檢查結果 |
| `dev_with_eda_features.csv`    | 加入資料探索相關特徵後的 Dev 資料     |
| `eda_summary.txt`              | 資料探索結果的文字摘要                   |
| `jaccard_by_label.csv`         | 依照標籤整理的 Jaccard 相似度統計    |
| `label_distribution.csv`       | 各資料集及標籤的樣本數分布           |
| `length_summary.csv`           | 文字長度及句對長度差異的統計資料               |

資料分析圖表用於觀察類別分布、文字長度與句對相似度等特性，作為後續模型訓練與結果分析的參考。

## 4. Baseline

`Baseline/`
保存三種預訓練模型的基準實驗結果。此階段主要建立模型在相同任務資料上的基本表現，作為後續調整訓練策略與比較實驗結果的參考。

使用的模型如下：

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

`checkpoint2/` 保存第二階段的模型實驗結果，主要以 DeBERTa-v3-base 為基礎，透過不同訓練設定與推論方式進行實驗，觀察模型分類表現及方向一致性的變化。

| 資料夾           | 內容                                                                     |
|:-----------------|:-------------------------------------------------------------------------|
| `E1/` 至 `E7/`   | 前期模型訓練與設定調整實驗                                               |
| `E8/`            | 整合資料增強、Label Smoothing、對稱化推論及多 Seed Ensemble 等策略的實驗 |
| `E9/`            | 模型設定同於E8, 15 seed                                     |
| `shared_models/` | 多組實驗共用的模型及相關檔案                                             |
  -----------------------------------------------------------------------

各實驗資料夾依執行內容保存 Seed 訓練結果、模型輸出、預測檔案與評估結果。部分實驗包含 single 與 symmetric 推論結果，可用來比較不同推論方式的表現。

## 6. Checkpoint 3 --- A0 至 C4

`checkpoint3/` 保存第三階段的參數比較實驗。此階段以 Label Smoothing、Gamma 與 Lambda 等參數設定為主要調整項目，透過不同組合比較模型訓練結果及方向一致性表現。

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

各實驗資料夾保存對應參數設定下的 Seed 結果、預測檔案及評估資料。`reports/` 存放實驗彙整報告；`official_cache/` 存放評估流程相關的快取檔案。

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


