# 二维单位正方形紧致装箱优化（Squares in Squares）

**Kaggle Squares in Squares** 几何组合优化竞赛的独立工程实现。目标是为规模 `n = 1 .. 1000` 的全部旋转单位正方形放置寻找最小外接轴对齐正方形边长 \(L_n\)，以最小化全集合归一化冗余总和：

$$\sum_{n=1}^{1000} \left( \frac{L_n}{\sqrt{n}} - 1 \right)$$

---

## 核心成果

- **最终竞赛成绩**：全 1,000 个算例通过严密非重叠验证，公开榜总分 **22.0901565726**（提交编号 `59008469`）。

---

## 原创求解与数值鲁棒架构

1. **C++ 多阶段模拟退火与盆地跳跃求解器（`src/sa_pack.cpp`）**：
   - 在固定外接框边长下最小化对间穿透惩罚，随后阶梯式收缩包围盒并触发自适应扰动与角度连续微调（自由旋转角 + 结构化晶格扰动）；
   - 通过分离轴定理（SAT）实时维护严格正安全间隙 `gapmin`，支持单算例毫秒级千轮迭代。
2. **`long double` 精度合并、拆分与校验引擎（`src/packtool.cpp`）**：
   - 支持跨候选解集按单算例最优边长归并（`merge`）、高精度浮点评分（`score`）、单题切分/重组（`split` / `join`）以及全连接 Pair-SAT 零漏检碰撞审计。
3. **跨浮点域鲁棒边缘重扩张修复（`src/build_v10.py`、`src/geometry.py`）**：
   - 发现紧接触几何体在接近 `|slack| < 1e-8` 时极易受不同平台 `csv` 解析与高精度区间判定差异影响；设计中心微膨胀安全边界门槛（`min_gap >= 2e-8`），确保每个改进算例跨计算环境 100% 稳健通过认证。
4. **接触结构重组织驱动（`src/sq_struct_lib.py`、`src/sq_struct_workers.py`）**：
   - 面向饱和晶格与局部堵塞团簇识别高应力锚点，执行定向微扰动重松弛与缩盒再修复。

---

## 仓库结构

```text
square-packing/
├── src/
│   ├── sa_pack.cpp          # C++ 盆地跳跃模拟退火收缩求解器
│   ├── packtool.cpp         # long double 精度打分、最优合并与 SAT 审计工具
│   ├── geometry.py          # Python 精确旋转正方形 SAT 碰撞、扩张与认证引擎
│   ├── score_fast.py        # 向量化快速评分与最坏间隙诊断脚本
│   ├── search_job.py        # 多核并行 SA 优化调度器
│   ├── build_v10.py         # 数值安全边界（>= 2e-8）候选重建脚本
│   ├── sq_struct_lib.py     # 结构重组安全路径与配置 I/O 库
│   └── sq_struct_workers.py # 局部堵塞团簇锚点重松弛工作流
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 编译 C++ 高性能求解与合并工具
g++ -O3 -std=c++17 src/sa_pack.cpp -o sa_pack
g++ -O3 -std=c++17 src/packtool.cpp -o packtool

# 2. 对已有提交执行全量高精度打分与最优归并
./packtool score outputs/submission.csv outputs/score_report.csv
./packtool merge outputs/merged.csv outputs/merge_report.csv cand1.csv cand2.csv

# 3. 运行 Python 快速几何校验
python src/score_fast.py outputs/submission.csv --max-gap-report 20
```
