# SemEval-2027 Task 2: DiCo-NLI — DeBERTa-v3-base（Track 1, English）

本 repo 收錄我們以 `microsoft/deberta-v3-base` 參與 SemEval-2027 Task 2（DiCo-NLI）Track 1（英文）的實驗設定、結果與分析。
**模型權重與比賽資料不在此 repo 內**；資料請至[官方任務網站](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)取得。

> 所有分數皆為 **dev set** 上的結果。超參數、seed 數量與推論偏置 b 都是依 dev 表現選定，因此 dev 分數會偏樂觀，不代表隱藏 test set 的表現。

---

## 1. 任務簡介

給定兩個短語 (text1, text2)，預測其關係，共 4 類：

| 標籤 | 意義 |
|---|---|
| FORWARD_ENTAILMENT | text1 蘊涵 text2（單向） |
| BACKWARD_ENTAILMENT | text2 蘊涵 text1（單向） |
| EQUIVALENCE | 雙向等價 |
| NEGATIVE_OTHER | 以上皆非 |

評估指標共三項：**Weighted F1**、**SoftCons**、**HardCons**。後兩者只計算「可反向」的句對（gold 為 Forward / Backward / Equivalence）：

- **SoftCons**：模型對 (A,B) 與 (B,A) 的預測是否互相相容（F 的反向是 B，E 的反向是 E），不論對錯。
- **HardCons**：兩個方向都預測正確才算。
- 依我們在 dev 上的驗證，把可反向句對預測成 NEGATIVE_OTHER 會被算成不一致。

## 2. 資料概況（EDA）

| 項目 | Train | Dev |
|---|---|---|
| 筆數 | 3,042 | 660 |
| FORWARD_ENTAILMENT | 881 | 190 |
| BACKWARD_ENTAILMENT | 881 | 190 |
| EQUIVALENCE | 802 | 174 |
| NEGATIVE_OTHER | 478 | 106 |

觀察：

- Train 共 1,760 個 `pair_id`：1,282 個各含 2 筆（正反兩個方向），478 個只含 1 筆（即 478 筆 NEGATIVE_OTHER，各自獨立）。
- 可反向的樣本（F / B / E，共 2,564 筆）**在原始訓練資料中幾乎都已成對出現**：F 與 B 互為反向，E 的反向仍為 E。
- NEGATIVE_OTHER 在 train 中只有 3 筆找得到反向句對，因此它的反向標籤規則無法由資料充分驗證。
- Dev 的 554 筆可反向樣本（277 組句對）同樣正反成對。

## 3. 方法

### 3.1 反向句對資料增強（實際效果需注意）

將 (A,B) 對調為 (B,A)，標籤依 Forward ↔ Backward 互換，Equivalence 與 NEGATIVE_OTHER 不變，並以文字去除重複（原始資料優先）。

實際結果：訓練筆數 **3,042 → 3,466**。

| 類別 | 增強前 | 增強後 |
|---|---|---|
| FORWARD_ENTAILMENT | 881 | 859 |
| BACKWARD_ENTAILMENT | 881 | 859 |
| EQUIVALENCE | 802 | 796 |
| NEGATIVE_OTHER | 478 | 952 |

由於 F / B / E 本來就已經雙向成對，反向後的樣本幾乎全被去重；**新增的資料主要是 NEGATIVE_OTHER 的反向版本（+474 筆）**，同時有 50 筆文字重複的樣本被移除（F 22、B 22、E 6）。因此增強同時改變了類別比例（NEGATIVE_OTHER 約由 15.7% 升至 27.5%），並非單純「多了兩個方向的資料」。

### 3.2 模型與訓練設定

| 項目 | 設定 |
|---|---|
| 模型 | `microsoft/deberta-v3-base` + 4 類分類頭 |
| 輸入長度上限 | 64 |
| 損失函數 | Cross Entropy，label smoothing 0.1，無類別加權 |
| 優化器 / 排程器 | AdamW（Trainer 預設）/ 線性衰減 |
| 學習率 / weight decay | 3e-5 / 0.01 |
| warmup 比例 | 0.1 |
| Batch size / epochs | 16 / 5 |
| 精度 | fp32 |
| 模型選擇 | 每個 epoch 評估，以 dev Weighted F1 選最佳 checkpoint |
| Seeds | 42–51（10 個）<!-- TODO：若最終改用 42–56，請同步更新此處與第 4 節 --> |

### 3.3 推論後處理

1. **對稱化**：每個句對預測 (A,B) 與 (B,A) 兩次，機率依標籤對應互換後平均，使兩個方向的預測互為鏡像。
2. **NEGATIVE_OTHER 偏置 b**：將 NEGATIVE_OTHER 的 log 機率減去常數 b（最終 b = 2.5），以減少可反向句對被誤判為 NEGATIVE_OTHER。b 越大，SoftCons / HardCons 越高，但 NEGATIVE_OTHER 召回率與 Weighted F1 下降。
3. **Ensemble**：多個 seed 的機率取平均。

## 4. 實驗結果（dev）

| # | 設定 | seed 數 | 後處理 | Weighted F1 | SoftCons | HardCons | 來源 |
|---|---|---|---|---|---|---|---|
| 1 | Baseline（lr 2e-5） | 1 | 無 | 82.69 | 90.25 | 84.48 | 官方 scorer |
| 2 | + Weighted CE | 1 | 無 | 82.81 | 87.73 | 83.03 | 官方 scorer |
| 3 | + 反向增強 | 1 | 無 | 83.18 | 87.36 | 82.31 | 官方 scorer |
| 4 | 同 3 | 1 | 對稱化（b=0） | 81.59 | 89.17 | 82.67 | 官方 scorer |
| 5 | 反向增強 | 3 | 對稱化 + b=2 | 81.92 | 95.67 | 87.00 | Codabench |
| 6 | 同 5 | 3 | b=3 | 82.01 | 97.47 | 88.09 | 近似值 |
| 7 | + warmup 0.1 | 3 | b=3 | 80.93 | 98.19 | 89.17 | 近似值 |
| 8 | + lr 3e-5 + label smoothing 0.1 | 3 | b=3 | 81.87 | 98.56 | 90.61 | 近似值 |
| 9 | 同 8 | 10 | b=2.5 | 83.01 | 98.92 | 92.06 | 近似值 <!-- TODO：換成官方 scorer 輸出 --> |

說明：

- 「近似值」來自 ensemble 掃描表，SoftCons / HardCons 以對稱化後等價的公式計算；請以 `official_*` 檔案中的官方 scorer 輸出為準。
- 第 8 列同時改了學習率、warmup 與 label smoothing，無法分開評估各自貢獻。
- 單一 seed 的 Weighted F1 標準差約 1–1.7 個百分點，單次的小差距不可靠。
- 目前**沒有**「baseline 套用相同後處理（對稱化 + b）」的對照，因此無法拆分「後處理」與「訓練改動」各自的貢獻。

## 5. 錯誤分析摘要

最終版（10 seeds，b=2.5）在 660 筆 dev 上答錯 104 筆：

| 錯誤類型 | 筆數 |
|---|---|
| NEGATIVE_OTHER 被判成非 N | 60 |
| Equivalence 被判成單向蘊涵 | 22 |
| 單向蘊涵被判成 Equivalence | 12 |
| 可反向句對被判成 NEGATIVE_OTHER | 6 |
| Forward / Backward 互換 | 4 |

- 104 筆錯誤中有 67 筆在至少 80% 的 seed 中重複出現（穩定錯誤，多半是標籤邊界模糊或模型的共同弱點）。
- 主要困難在上下位概念的方向性（如 `at the station` / `at the train station`）、詞序或介系詞改寫的等價，以及語意相近但標為 NEGATIVE_OTHER 的句對。

## 6. Repo 內容

| 檔案 | 說明 |
|---|---|
| `seed_summary.csv` | 每個 seed 的設定與 dev 指標（single / sym）。可用來核對各 seed 設定是否一致 |
| `submission_ensemble_*.csv` | 各 ensemble 組別在選定 b 下的預測（`instance_id`, `label`） |
| `official_ensemble_*` | 官方 scorer 對 ensemble submission 的輸出 |
| `*.ipynb` | 訓練（多 seed）、ensemble 與 b 掃描、錯誤分析的 notebook |

不含：模型權重、官方資料、含資料集文字的預測與錯誤分析檔。

## 7. 重現方式

1. 自官方網站下載資料，放入 `data/`（路徑依 notebook 內設定調整）。
2. 依序執行訓練 notebook：安裝套件並重啟工作階段 → 設定 `SEEDS` 與 `EXP_TAG` → 執行多 seed 訓練與評估。每個 seed 會輸出 `predictions_sym.csv` 等檔案，已完成的 seed 會自動跳過。
3. 執行 ensemble notebook：設定 `GROUPS`、`SEED_RANGE` 與 `B_FINAL`，掃描 b 並輸出 submission，同時以官方 scorer 驗證。
4. 執行錯誤分析 notebook 取得錯誤實例。

環境：Python 3.13、PyTorch 2.14、Transformers 4.57.6、單張 T4 GPU（Colab）。

## 8. 限制

- 所有選擇（設定組合、seed 數、b）都在同一份 dev 上完成，dev 分數偏樂觀。
- 最終版 Weighted F1 僅比 baseline 高 0.32 個百分點，在 660 筆資料上約為 2 筆的差距，不具統計顯著性；SoftCons 與 HardCons 的提升較為明確。
- 反向增強同時改變了類別比例（見 3.1），其單獨貢獻尚未釐清。
