# SemEval-2027 Task 2: DiCo-NLI
## Track 1 — English

本 Repository 整理第 12 組參與 **SemEval-2027 Task 2: DiCo-NLI（Track 1, English）** 的模型實驗、參數測試、預測結果與分析紀錄。

本專案主要分成三個階段：

1. **Baseline**：比較三個預訓練模型的基礎表現。
2. **Checkpoint 2（E1–E9）**：以 DeBERTa-v3-base 為主，進行後續模型訓練與推論策略實驗。
3. **Checkpoint 3（A0–C4）**：針對 Label Smoothing、Gamma 與 Lambda 等設定進行參數比較。

> **資料與結果說明**
>
> - Repository 以保存實驗過程與結果為主，包含各實驗資料夾、Seed 紀錄、評估輸出及彙整檔案。
> - Google Drive 中的原始資料不會因本次整理而刪除或移動。
> - 部分大型 `.safetensors` 權重檔在搬移時刻意略過，因此不能將本 Repository 視為所有模型權重的完整備份。
> - 比賽官方資料集及其文字內容不隨 Repository 提供，請至[官方任務網站](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)取得。
> - 若結果來自 dev set，應視為開發階段的模型選擇與比較依據，不等同於隱藏 test set 的最終表現。

---

## 1. Task Overview

DiCo-NLI 的輸入為兩個短語（`text1`、`text2`），模型需要判斷兩者之間的語意關係，共有四種類別：

| Label | 說明 |
|---|---|
| `FORWARD_ENTAILMENT` | `text1` 蘊涵 `text2` |
| `BACKWARD_ENTAILMENT` | `text2` 蘊涵 `text1` |
| `EQUIVALENCE` | 兩個短語語意等價，雙向蘊涵 |
| `NEGATIVE_OTHER` | 不屬於上述三種關係 |

### Evaluation Metrics

本專案主要關注以下三項評估指標：

- **Weighted F1**：依各類別樣本數加權計算的 F1-score，用來衡量整體分類表現。
- **SoftCons**：衡量模型對可反向句對（`(A, B)` 與 `(B, A)`）的預測是否符合標籤反向關係。
- **HardCons**：衡量可反向句對的兩個方向是否都預測正確。

反向標籤關係如下：

| 原始方向 | 反向方向 |
|---|---|
| `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` |
| `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` |
| `EQUIVALENCE` | `EQUIVALENCE` |

`NEGATIVE_OTHER` 不屬於上述可反向句對的三種正向語意關係。

---

## 2. Project Models

本專案的 Baseline 階段比較三種預訓練語言模型：

| Model | 說明 |
|---|---|
| DeBERTa-v3-base | 以 DeBERTa-v3-base 作為基礎的分類模型 |
| NLI-DeBERTa-v3-base | 經 NLI 任務訓練的 DeBERTa 模型 |
| ModernBERT | ModernBERT 預訓練模型 |

其中，Checkpoint 2 與 Checkpoint 3 的實驗紀錄另外整理於各自資料夾，不應與 Baseline 混為同一組實驗。

---

## 3. Baseline Experiments

`Baseline/` 保存三種模型的基礎實驗結果，作為後續實驗比較的起點。

主要內容包含：

- 各模型的實驗資料夾與 Seed 紀錄。
- 模型評估指標與分類結果。
- Confusion Matrix。
- Per-class metrics。
- Predictions 與 submission 檔案（依各實驗實際產出而定）。
- 模型訓練或推論過程的相關紀錄（依資料夾實際保存內容而定）。

### Baseline DeBERTa reference result

原始 README 記錄的 DeBERTa baseline（單一 Seed、未套用對稱化後處理）dev set 結果如下：

| Metric | Score |
|---|---:|
| Weighted F1 | 82.69 |
| SoftCons | 90.25 |
| HardCons | 84.48 |

以上數值沿用原始實驗紀錄，作為該組 Baseline 的參考結果；不同模型或不同評估設定的數值應以各自結果檔案為準。

---

## 4. Checkpoint 2 — E1 to E9

`checkpoint2/` 收錄 Checkpoint 2 的九組實驗（E1–E9）。這一階段與 Checkpoint 3 是不同的實驗階段，請勿將兩者合併解讀。

### Experiment inventory

依 `experiment_summary.csv` 的盤點結果，Checkpoint 2 各實驗的檔案數量與資料量如下：

| Experiment | Files | Approx. size | Model artifacts* | Result files |
|---|---:|---:|---:|---:|
| E1 | 26 | 0.690 GB | 2 | 19 |
| E2 | 26 | 0.690 GB | 2 | 19 |
| E3 | 26 | 0.690 GB | 2 | 19 |
| E4 | 76 | 2.070 GB | 6 | 57 |
| E5 | 76 | 2.070 GB | 6 | 57 |
| E6 | 76 | 2.070 GB | 6 | 57 |
| E7 | 76 | 2.070 GB | 6 | 57 |
| E8 | 251 | 6.900 GB | 20 | 190 |
| E9 | 376 | 10.350 GB | 30 | 285 |

另外，`shared_models/` 盤點到 164 個檔案，主要保存共用模型相關的訓練與結果紀錄。

*`Model artifacts` 是 inventory 中歸類為模型權重的檔案數，不等於 Seed 數量；其中可能包含 `.safetensors` 與 `.bin`。Seed 數量請以各實驗實際的 `seed_*` 資料夾為準。

### Experimental development

Checkpoint 2 主要用來記錄 DeBERTa-v3-base 在不同訓練設定與推論策略下的實驗演進。已記錄的調整方向包括：

- 訓練資料處理與資料增強。
- Label Smoothing 等訓練設定。
- 單一方向（single）與對稱化（symmetric）推論結果比較。
- 不同 Seed 的訓練結果與多 Seed Ensemble。
- 模型預測、分類指標及錯誤分析輸出。

E8 的實驗整理包含資料增強、Label Smoothing、對稱化推論及多 Seed Ensemble 等策略。E9 則保留後續實驗與更多 Seed 的輸出紀錄。

> E1–E9 的完整參數差異與各次實驗結果，請搭配 Repository 中的 `experiment_inventory.csv`、`experiment_summary.csv`（若有更新版本）及各實驗資料夾中的設定檔、metrics 檔案判讀。本 README 不以推測方式補寫未經結果檔確認的單次實驗參數或分數。

### Shared models

`checkpoint2/shared_models/` 保存不同實驗共用的模型或相關資源，避免在每個實驗資料夾重複存放相同檔案。

---

## 5. Checkpoint 3 — A0 to C4

`checkpoint3/` 收錄 Checkpoint 3 的參數比較實驗，包含 A0、B0–B4 與 C1–C4。這些實驗與 Checkpoint 2 的 E1–E9 分開管理。

### Experiment settings and inventory

實驗資料夾名稱包含參數資訊，例如：

`B1_LS0.1_gamma1_lambda0.1`

其中：

- `LS`：Label Smoothing 設定。
- `gamma`：實驗中使用的 Gamma 參數。
- `lambda`：實驗中使用的 Lambda 參數。

依資料夾名稱與 `experiment_summary.csv`，目前盤點如下：

| Experiment | LS | gamma | lambda | Files | Approx. size | Model artifacts |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 0.1 | 0 | 0 | 28 | 0.690 GB | 2 |
| B0 | 0.1 | 1 | 0 | 28 | 0.690 GB | 2 |
| B1 | 0.1 | 1 | 0.1 | 28 | 0.690 GB | 2 |
| B2 | 0.1 | 1 | 0.5 | 28 | 0.690 GB | 2 |
| B3 | 0.1 | 1 | 1 | 267 | 4.152 GB | 16 |
| B4 | 0.1 | 1 | 2 | 28 | 0.690 GB | 2 |
| C1 | 0.1 | 0 | 0.1 | 28 | 0.690 GB | 2 |
| C2 | 0.1 | 0 | 0.5 | 28 | 0.690 GB | 2 |
| C3 | 0.1 | 0 | 1 | 28 | 0.690 GB | 2 |
| C4 | 0.1 | 0 | 2 | 28 | 0.690 GB | 2 |

B3 的模型權重檔案數量與其他單次實驗不同，保留較多 Seed 實驗輸出。依先前掃描結果，B3 的 `seed_48` 至 `seed_51` 未掃描到模型權重；這些 Seed 的其他可取得檔案仍保留。請勿將這四個 Seed 描述為已保存模型權重。

`checkpoint3/` 另外包含：
- `official_cache/`：官方評估或推論流程產生的快取相關檔案。
- `reports/`：報告與彙整輸出。

### Purpose

Checkpoint 3 用來比較不同 Gamma 與 Lambda 組合下的實驗表現。A、B、C 各組的差異可由資料夾名稱中的參數值辨識；實際結果與各組優劣應以實驗輸出的 metrics、summary 與報告檔為準。

---

## 6. Repository Structure

```text
SemEval-2027-Task-2-DiCo-NLI/
│
├── Baseline/
│   ├── deberta_v3_base/
│   ├── nli_deberta_v3_base/
│   └── modernbert_base/
│
├── checkpoint2/
│   ├── E1/
│   ├── E2/
│   ├── E3/
│   ├── E4/
│   ├── E5/
│   ├── E6/
│   ├── E7/
│   ├── E8/
│   ├── E9/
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

實際 Repository 仍可能包含 Notebook、程式碼、submission、預測結果及其他分析檔案；上方僅列出主要資料夾與代表性檔案。

---

## 7. Experiment Output Files

各實驗資料夾可能依實驗階段與執行流程，包含下列輸出：

| File / Folder | Purpose |
|---|---|
| `best_model/` | 保存該次實驗選出的最佳模型（若有） |
| `metrics_single.json` | 單方向推論的整體評估指標 |
| `metrics_sym.json` | 對稱化推論的整體評估指標 |
| `confusion_matrix_single.csv/png` | 單方向推論的混淆矩陣 |
| `confusion_matrix_sym.csv/png` | 對稱化推論的混淆矩陣 |
| `per_class_metrics_*.csv` | 各類別的 Precision、Recall、F1 等指標 |
| `predictions_*.csv` | 模型預測結果 |
| `submission_*.csv` | 提交格式的預測檔 |
| `MODEL_COMPLETE.json` | 模型或實驗完成狀態紀錄（若有） |
| `trainer_state.json` | Trainer 訓練狀態紀錄（若有） |
| `seed_summary.csv` | 多 Seed 實驗彙整（若有） |

並非每個實驗都一定會產生以上全部檔案；請以各實驗資料夾實際內容為準。

---

## 8. Inventory and Copy Reports

依目前提供的盤點 CSV：

- Checkpoint 2 共盤點 1,174 個項目，估計資料量約 27.606 GB（包含實驗資料與 `shared_models`）。
- Checkpoint 3 共盤點 841 個項目，估計資料量約 10.363 GB（包含 A0–C4、`official_cache` 與 `reports`）。
- 兩階段合計盤點 2,015 個檔案／項目。這是來源盤點數，不代表每個項目都已上傳到 GitHub。

Repository 根目錄保留資料盤點與複製檢查檔案：

| File | Description |
|---|---|
| `experiment_inventory.csv` | 實驗資料夾與檔案盤點資訊 |
| `experiment_summary.csv` | 實驗層級的摘要資訊 |
| `copy_report.csv` | Checkpoint 2、Checkpoint 3 搬移作業的檔案複製與核對紀錄 |
| `baseline_copy_report.csv` | Baseline 搬移作業的檔案複製與核對紀錄 |

其中 `experiment_summary.csv` 提供各實驗的檔案數量、估計資料量、模型權重檔數及結果檔數；`experiment_inventory.csv` 則列出逐檔相對路徑、檔名、副檔名、分類與大小。這些數字是來源資料盤點結果，不等同於 GitHub 最終成功追蹤或上傳的檔案數。若 README 與最新 CSV 內容不一致，應以最新的實驗輸出與盤點紀錄為準，並同步更新 README。

---

## 9. Reproducibility

若要重新執行實驗，請先確認以下事項：

1. 依照官方任務網站取得所需資料集。
2. 確認 Python、PyTorch、Transformers 與其他依賴套件版本。
3. 檢查各 Notebook 或程式碼中的資料路徑、模型路徑及輸出路徑。
4. 依各實驗資料夾中的設定與 Seed 紀錄執行。
5. 使用相同的評估流程比較 single、symmetric 或 ensemble 結果。
6. 將新產生的 metrics、predictions、submission 與訓練紀錄保存至對應實驗資料夾。

本 Repository 主要提供實驗紀錄與結果整理；由於部分大型模型權重未納入，重新執行時可能需要從模型來源重新下載預訓練權重，或使用原始儲存位置中保留的模型檔案。

---

## 10. Data Migration Record

本次從 Google Drive 搬移資料時，依終端機完成訊息記錄：

| Data group | Copied and size-verified | Data volume | Skipped |
|---|---:|---:|---|
| Checkpoint 2 + Checkpoint 3 | 1,518 files | 約 0.179 GB | 55 個大型 `.safetensors`、1 個捷徑資料夾 |
| Baseline | 61 files | 約 0.017 GB | 3 個大型 `.safetensors` |

所有已複製檔案均通過大小核對，兩次複製錯誤數量皆為 0。原始 Google Drive 資料未被刪除或移動。

注意：來源盤點 CSV 的檔案數與複製程式實際複製數量可能不同，因為複製流程會略過指定的大型權重或資料夾；請以 `copy_report.csv` 與 `baseline_copy_report.csv` 的逐檔狀態作為搬移核對依據。

---

## 11. Large Files and Git LFS

本專案包含較多 Seed、模型輸出及大型權重檔案。為避免一般 Git 直接處理大型檔案，Repository 已設定 Git LFS 追蹤部分模型權重副檔名。

目前搬移時略過大型 `.safetensors` 檔案；因此：

- `.safetensors` 權重不應被視為已完整上傳至本 Repository。
- 其他大型權重檔案是否納入 Git LFS，應以 `.gitattributes`、GitHub Desktop 變更清單及實際 Push 結果確認。
- Git LFS 仍受帳號儲存空間與頻寬配額限制。
- 若需要完整模型權重，請使用原始 Google Drive 或其他另行保存的位置。

---

## 12. Notes and Limitations

- 本專案包含多階段實驗，Baseline、Checkpoint 2 與 Checkpoint 3 的目的與實驗設定不同，分析時應分開比較。
- 多 Seed 結果可用來觀察模型對隨機種子的敏感程度，但不同實驗若使用不同資料處理或推論策略，不宜只比較單一分數就認定某個參數是唯一原因。
- 超參數與推論策略若依 dev set 表現選擇，dev 結果可能偏樂觀。
- 模型權重、官方資料及部分大型檔案未必包含在 GitHub Repository 中。
- 實驗結果應搭配對應的設定檔、Seed、metrics 與官方 scorer 輸出解讀。

---

## 13. Official Resources

- [SemEval-2027 Task 2: DiCo-NLI — Official Task Website](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)
- [Hugging Face — DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base)
- [Hugging Face — ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)
