# 训练对比：学习型方法（YOLO）vs 现有差分法

> 目的：按导师要求，为毕业设计补一组**学习型方法（YOLO）与现有差分＋规则方法**的对照实验，
> 用于论文第 2 章（相关技术、国内外研究现状中的深度学习路线）与第 4 章（对比实验与讨论），
> 解决"论文正文内容偏少"的问题。
>
> **本目录不改动交付用的 `PCB缺陷检测程序/` 与它的 `.venv`**：训练环境是这里独立的
> `.venv`，评测复用主程序的匹配口径代码（`pcb/evaluate.py`），保证两套方法**同一把尺子**。

## 1. 实验设计

| 项 | 差分法（本课题，已有） | YOLO 基线（本目录新增） |
|---|---|---|
| 是否需要训练 | 不需要 | 需要（900 例标注、GPU） |
| 输入 | 同板型参考图 + 待检图 | 单张待检图 |
| 检测方式 | 配准 → 差分 → 阈值 → 形态学 → 连通域 | 端到端回归检测框 + 类别 |
| 分类方式 | 6 条物理判据（可追溯） | 网络输出（数据驱动） |
| 训练数据 | 无 | DeepPCB 官方 trainval 1000 例，切 900 训练 / 100 验证 |
| 测试数据 | **DeepPCB 官方 test 500 例**（与 YOLO 完全相同的一批图同一份真值） | 同左 |
| 置信度/阈值选择 | 参数由前期参数实验标定（容差门 2 等） | 置信度阈值只在**验证集**上选，测试集只报告 |

**为什么用 YOLOv8n**：YOLO 系列是 PCB 缺陷检测文献里出现最多的学习型路线（任务书参考文献几乎都是
YOLO 变体）；选最小模型 `yolov8n` 是为了在本科算力（单卡 6 GB，甚至 CPU 也能推理）上可复现，
同时保证对比是"同等场景下的基线"，不是"拿大模型刷指标"。

## 2. 数据划分（`prepare_dataset.py`）

```
DeepPCB 原始 PCBData/
├─ trainval.txt 1000 例 ──seed=0 随机切──▶ 900 训练 + 100 验证
└─ test.txt      500 例 ─────────────────▶ 500 测试（与差分法评估同一批图）
```

- 类别顺序与差分法一致：`open断路 / short短路 / mousebite鼠咬 / spur毛刺 / copper残铜 / pin-hole针孔`；
- YOLO 标签为归一化 `class cx cy w h`（`data.yaml` 里类别名用 ASCII，避免画图中文字体缺失）；
- 生成时自动做**泄漏检查**（train/val ∩ test = 0），并核对 test 集缺陷总数 3140、类别分布与差分法用的标注一致。

## 3. 复现命令（全部在 `训练对比\` 下执行）

```powershell
# 0) 建独立训练环境（torch 装 CUDA 版 wheel；本机踩坑见第 6 节）
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --index-url https://pypi.org/simple ultralytics

# 1) 生成 YOLO 数据集（900/100 划分 + 500 测试）
.\.venv\Scripts\python.exe prepare_dataset.py

# 2) 训练 YOLOv8n（COCO 预训练微调，640，100 epochs）
.\.venv\Scripts\python.exe train_yolo.py --epochs 100 --batch 16 --imgsz 640

# 3) 在同一 500 例测试集上评估（严格口径 + 定位口径 + 混淆矩阵 + 速度）
.\.venv\Scripts\python.exe eval_yolo.py

# 4) 重跑差分法基线并归档（在 ..\PCB缺陷检测程序 下执行）
cd ..\PCB缺陷检测程序
.venv\Scripts\python.exe main.py --batch --out ..\训练对比\baseline_diff --brief --set eval_iou_thresh=0.33
cd ..\训练对比

# 5) 合成对比表与图
.\.venv\Scripts\python.exe make_comparison.py
```

> 差分法批量运行默认会给每例写 6 个文件（约 1500 个），建议跑完只保留
> `baseline_diff\batch_summary.json` 与运行日志，逐例文件可删（`make_comparison.py` 只用汇总）。

## 4. 评估口径（与差分法完全一致，直接 import 复用 `pcb/evaluate.py`）

| 口径 | 命中条件 | 用途 |
|---|---|---|
| 严格（官方） | IoU > 0.33 **且类别一致** | DeepPCB 官方基准口径，衡量"检测＋分类"整体 |
| 定位 | 检测框中心落入真值框，**不看类别** | 衡量定位能力；差分法在该口径上为 P 0.906 / R 0.859 / F1 0.882 |

另外统计：**类别一致率**（严格命中/定位命中）、逐类 P/R/F1、GT→DET 混淆矩阵、GPU/CPU 单图耗时。

## 5. 产出

| 路径 | 内容 |
|---|---|
| `yolo/data.yaml`、`yolo/meta.json` | 数据集描述与划分统计（含泄漏检查） |
| `runs/yolov8n_deeppcb/` | ultralytics 训练输出（best.pt、results.csv、曲线图） |
| `results/yolo_metrics.json`、`yolo_metrics.md` | YOLO 在两套口径下的完整指标 |
| `results/yolo_conf_sweep.csv` | 验证集置信度扫描（画 P-R/F1 曲线） |
| `results/yolo_test_predictions.json` | 500 例测试集的检测框缓存（复算其它阈值用，不必重跑网络） |
| `baseline_diff/batch_summary.json` | 差分法在 500 例上的汇总（可复现归档） |
| `results/对比表.md`、`对比表.csv` | 两套方法对比表（能力、成本、指标、逐类） |
| `results/fig1_口径对比.png` 等 | 论文插图 |
| `对比实验报告.md` | 可直接改写进论文的中文成文段落（第 2、4 章素材） |

## 6. 本机踩坑记录（复现时要先处理）

1. **清华 PyPI 镜像对 wheel 返回 403**：装依赖要显式加 `--index-url https://pypi.org/simple`。
2. **pip 的 HTTP 缓存在工作区外，被 DSH 文件沙箱拦住 → pip 静默卡死**（表现为"一直下载、磁盘不增长"）。
   解决：`--no-cache-dir`，并把 `TMP`/`TEMP` 指到工作区内（本目录 `tmp\`）。
3. **`download.pytorch.org` 的 2.6 GB wheel 用 pip 单请求会停滞**：改用 `fetch_wheels.py`
   断点续传下载到 `wheels\`，再本地安装。
4. **`--extra-index-url` 会让 pip 选到 PyPI 上的 CPU 版 torch**（126 MB），训练无 GPU 加速。
   必须显式钉版本：`torch==2.14.1+cu126 torchvision==0.29.1+cu126`。
5. README 里写的"本机无独立显卡"已不成立：实测本机有 **RTX 4050 Laptop 6 GB**，本实验在 GPU 上训练。

## 7. 结果（2026-11-24 实测）

**同一批 DeepPCB test 500 例 / 3140 个缺陷，同一份真值：**

| 口径 | 方法 | P | R | F1 | 平均误差 |
|---|---|---|---|---|---|
| 严格（IoU>0.33 且类别一致） | 差分法 | 0.000 | 0.000 | 0.000 | — |
| | **YOLOv8n** | **0.942** | **0.948** | **0.945** | 1.29 px |
| 定位（中心落入真值框） | 差分法 | 0.906 | 0.859 | 0.882 | 2.21 px |
| | **YOLOv8n** | **0.948** | **0.953** | **0.950** | 1.31 px |

- **类别一致率**：差分法 0.0% → YOLOv8n **99.3%**（这是本对照实验最核心的一个数）
- **训练**：900 例、100 epochs、41.4 分钟（RTX 4050 Laptop 6 GB），验证集 mAP@0.5 0.989 / mAP@0.5:0.95 0.673
- **推理**：GPU 10.4 ms/图、CPU 132.6 ms/图；差分法 CPU 780 ms/板（但无需训练、无需 GPU）
- 逐类 F1：YOLO 在断路/鼠咬/毛刺/残铜上更高；**差分法在短路（0.936 vs 0.901）与针孔（0.914 vs 0.902）上反而更好**，
  且两种方法在同一类别上的错误方向相反 → 可做方法融合

结论：**学习型方法强在"数据集标注语义"的类别一致性，规则法强在"免训练、可解释、换板型零成本"**，
两者是分工关系，不是替代关系。完整讨论见 `对比实验报告.md` 第 4.3 节。

## 8. 文件清单

| 路径 | 内容 |
|---|---|
| `对比实验报告.md` | 论文第 2、4 章可直接改写的成文素材（含讨论与边界说明） |
| `results/对比表.md` / `.csv` | 两套方法的对比表（能力/成本/指标/逐类） |
| `results/yolo_metrics.md` / `.json` | YOLO 两套口径完整指标、逐类、混淆矩阵、置信度扫描 |
| `results/fig1~fig4*.png` | 论文插图：口径对比条形图、逐类 F1、类别一致率、YOLO 混淆矩阵 |
| `runs/yolov8n_deeppcb/` | 训练输出（best.pt、results.png 训练曲线、PR/F1 曲线、val 预测示例） |
| `yolo/` | YOLO 格式数据集（`meta.json` 记划分与类别统计） |
| `baseline_diff/batch_summary.json` | 差分法 500 例的汇总归档（可复现） |
