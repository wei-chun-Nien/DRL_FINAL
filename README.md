# 基於深度強化學習之服務功能鏈 (SFC) 部署模擬器與動態視覺化
**(Deep Reinforcement Learning for Service Function Chaining Deployment Simulation and Visualization)**

---

## 📖 專案簡介與動機 (Motivation)
在軟體定義網路（SDN）與網路功能虛擬化（NFV）的架構下，服務功能鏈（Service Function Chaining, SFC）的部署本質上是一個高度動態的**資源分配與裝箱問題 (Bin Packing Optimization)**。傳統演算法在面對流量突發與背景負載搶佔時，往往缺乏即時適應能力。

本專案運用**深度強化學習（DRL）**技術，構建並對比 **Naive DQN** 與 **Dueling DQN** 代理人（Agent），使其在複雜多變的約束條件下自主學會最佳的 VNF 放置策略。為擺脫傳統網路模擬器過於沉重的負擔，專案完全遵循 **Gymnasium** 標準打造了高度客製化的輕量化強化學習環境，並深度整合 **Pygame** 提供流暢、高質感的實時推演視覺化介面。

---

## 🏛️ 系統架構與進階環境設計 (Advanced Environment Design)
為了大幅提升模擬真實度並避免 AI 產生背誦死板軌跡的作弊行為，本專案實作了多維度的環境挑戰機制：

### 核心網路與請求約束
- **伺服器拓撲**：底層由 **5 個伺服器節點 (Nodes)** 構成資源池。
- **動態隨機鏈長度**：每條 SFC 請求到來時，所需連續部署的 VNF 總數不再固定，而是於 **`3 ~ 6` 個之間動態抽取**。
- **背景負載搶佔 (Resource Contention)**：每次重設回合時，各伺服器初始可用 CPU 容量隨機落在 **`[40.0, 90.0]`** 範圍內，高度模擬雲端環境的不可預測背景干擾。
- **異質需求分布**：每個 VNF 的 CPU 消耗量隨機取自 `[10.0, 20.0, 30.0]`。

---

### 1. 完備觀測狀態空間 (20-Dim Model-ready State Space)
為了解決傳統狀態設計缺乏前瞻性與難度感知的瓶頸，環境層內部預先提取並封裝了 **20 維度預設正規化向量 ($0.0 \sim 1.0$)**，達成與代理人控制器的完美模組化解耦：

$$\text{State} = \big[\underbrace{\text{NormCPU}}_{5\text{維}}, \underbrace{\text{CurrDemand}}_{1\text{維}}, \underbrace{\text{RemSteps}}_{1\text{維}}, \underbrace{\text{PaddedDemands}}_{6\text{維}}, \underbrace{\text{Mean/Std}}_{2\text{維}}, \underbrace{\text{ActionMask}}_{5\text{維}}\big]$$

1. **容量感知 (5 維)**：各伺服器剩餘 CPU 比例佔總上限的數值。
2. **難度感知 (1 維)**：當前需放置的 VNF 需求數值正規化值。
3. **進度感知 (1 維)**：剩餘待部署 VNF 佔最大可能鏈長的比例。
4. **前瞻規劃 (6 維)**：整條 SFC 原始需求的完整 Padding 序列，賦予神經網路預判後續突發高負載的能力。
5. **分布統計 (2 維)**：全體剩餘資源分布的均值與標準差，引導學習「集中存放」或「分散攤平」策略。
6. **合法遮罩 (5 維)**：各節點當前容量是否大於等於該需求的二元遮罩（`1.0` 表示合法放得下，`0.0` 表示會超載）。

---

### 2. 多目標複合獎勵函數 (Multi-objective Reward Shaping)
結合稀疏終局回饋與稠密每步引導，全方位約束代理人的決策品質：

$$\text{Reward} = \text{Base} - 0.05 \times \text{Step} - 0.1 \times \text{Fragmentation} + 0.5 \times \text{LoadBalanceScore}$$

- **精緻主目標 (Base)**：成功放完全鏈獲得 **`+5.0`**；踩中容量死胡同導致超載失敗重扣 **`-5.0`**。
- **省步數代價**：每步正常推進收取 **`-0.05`** 的部署開銷。
- **消除碎片化 (Fragmentation)**：動態偵測剩餘 CPU 小於最小需求（$<10.0$）但大於 0 的無效碎片伺服器數量，每多一個碎片給予 **`-0.1`** 懲罰。
- **負載平衡激勵 (Load Balance)**：計算全體伺服器剩餘比例的標準差，得分定義為 $1.0 - \text{std}$，分布越平均得分越高，每步給予額外正向回饋。

---

## 🧠 核心演算法設計 (Core Algorithms)
專案實作並對比兩種 DQN 變體模型，驗證進階架構在資源競爭瓶頸下的拆解優勢：

### 基礎對照組：Naive DQN
- 依賴單一網路直接輸出所有動作的 $Q(s, a)$ 估計值。
- **侷限**：在面對所有節點皆瀕臨滿載的狀態時，容易因過度估計（Overestimation）而選擇錯誤動作。

### 進階實驗組：Dueling DQN
- **優勢流拆分架構**：將隱藏特徵分為**「環境狀態價值 $V(s)$」**與**「相對動作優勢 $A(s,a)$」**兩股獨立流：
  $$Q(s, a) = V(s) + \left(A(s, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a')\right)$$
- 此舉能讓 AI 迅速評估當前整體環境是否處於惡劣高壓狀態，有效濾除必敗動作，在隨機長度與緊缺容量中展現出顯著優於基礎模型的最終部署成功率。

---

## 🖥️ GUI 動態視覺化模組 (Visualization Module)
整合 Pygame 引擎與標準化中文字型回退支援（如微軟正黑體），提供頂級觀賞體驗：
- **容量儀表板**：各節點具備實時進度條與圓形指示燈，依據水位自動變色（充裕綠色、警戒黃色、危急紅色）。
- **決策追蹤**：AI 選中放置的伺服器會激發亮眼的霓虹藍綠色動態邊框反饋。
- **極端案例展示**：推論展示模式特別設計在常規演練結束後，**自動載入必定失敗的極限狀態（全伺服器容量僅剩 5.0）**，直觀展現系統對資源超載的紅色警報攔截與扣分演示。

---

## 🚀 快速上手指南 (Quick Start)

### 1. 安裝相依套件
請確保系統運行於 Python 3.x 環境下，安裝必要套件（包含 Pygame-CE 與 PyTorch）：
```bash
pip install -r requirements.txt
```

### 2. 啟動 AI 代理人訓練
執行完整訓練迴圈，自動對比訓練 Naive 與 Dueling 模型：
```bash
python train.py --mode both --episodes 800
```
> 模型權重 (`.pth`) 與訓練日誌 (`.npy`) 將自動落入 `results/` 目錄。

### 3. 產出實驗評估對比圖表
匯入日誌數據並生成平滑化學習曲線、損失下降圖及最後階段成功率長條圖：
```bash
python evaluate.py
```
> 匯出的視覺化圖檔（`learning_curve.png`, `loss_curve.png`, `success_rate_comparison.png`）自動儲存於 `results/`。

### 4. 觀賞高質感實時動態推演
載入最佳權重，啟動介面親眼見證長短請求鏈的自動化部署與極端超載攔截：
```bash
python visualize.py --mode dueling --episodes 5
```

---

## 📊 實驗成效指標解說 (Evaluation Metrics)
- **收斂曲線圖 (Learning Curve)**：顯示平滑化後的移動平均累積獎勵，呈現 AI 從初期隨機探索頻繁踩雷，到後期策略成型後的穩定高分趨勢。
- **Loss 曲線圖**：展示 MSE 損失數值隨迭代次數呈指數級別下降的平穩訓練過程。
- **成功率對比圖**：統計收斂階段中代理人成功避開地雷完成 SFC 的比例，凸顯出多目標特徵引導與 Dueling 架構在複雜裝箱問題上的壓倒性優勢。
