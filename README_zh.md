<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 二维单位正方形紧致装箱优化（Squares in Squares）

**Kaggle Squares in Squares** 几何组合优化竞赛的独立工程实现。目标是为规模 `n = 1 .. 1000` 的全部旋转单位正方形放置寻找最小外接轴对齐正方形边长 $L_n$ ，以最小化全集合归一化冗余总和：

```math
\sum_{n=1}^{1000} \left( \frac{L_n}{\sqrt{n}} - 1 \right)
```

---

## 核心成果（持续刷新）

- **最新公开榜成绩（2026-12-09）**：**22.0771589292**（提交编号 `59596708`，较前期 `22.0901565726` 净下降 `0.01300`）。
- **精度与稳健认证历程**：`22.09016` (`59008469`) → `22.08154` (`59439570`) → `22.08153` (`59498784`) → `22.0771888` (`59578829`) → `22.0771816` (`59582305`) → **`22.0771589292` (`59596708`)**。

---

## 原创求解、接触力学诊断与数值修复架构

1. **C++ 盆地跳跃 SA、平行带与倾斜窗口重构引擎（`src/sa_pack.cpp`、`src/packtool.cpp`、`src/packing_window.cpp`、`src/parallel_packing_lines.cpp`、`src/tilted_strip_frame.cpp`）**：
   - 在固定外接框下消除碰撞并触发多尺度连续角度松弛；利用 C++ `long double` SAT 验证器保证零几何失效；
   - 针对中高规模晶格构造倾斜带状边界与平行线窗局部重组算子。
2. **闭式径向紧缩与零重叠加安全边距修复（`src/repair3.py`、`src/geometry.py`、`src/build_v10.py`）**：
   - 诊断到 `17` 位浮点截断在紧接触处易诱发 `1e-11` 微重叠并被 50 位区间算术判为不可行；
   - 推导出仅调整中心坐标的闭式精确缩放比（安全间隙取 `1e-9`），一步收回微膨胀余量且 1,000 题零失败认证通过：

```math
s = \max_{i,j} \frac{r_i + r_j + \text{GAP}}{\lvert \mathbf{d}_{ij} \cdot \mathbf{w} \rvert}
```

3. **Contact-LP 一阶刚性分析与各向异性收缩校验（`src/contactlp.py`、`src/aniso.py`、`src/squash.py`、`src/rot.py`）**：
   - 对高密构型建立精确物理雅可比与双轴对称约束线性规划（HiGHS / `linprog`），定量诊断承力传递链并校验各向异性压缩及整卷旋转冗余。
4. **Numba L-BFGS / 淬火 / 模拟退火连续优化器（`src/lbfgs.py`、`src/quench.py`、`src/sa.py`、`src/fault_dp.py`）**：
   - 提供纯 Numba JIT 加速能量梯度的连续松弛与断层拓扑对比实验工具。

---

## 仓库结构

```text
square-packing/
├── src/
│   ├── sa_pack.cpp / packtool.cpp       # C++ SA 收缩求解器与 long double SAT 归并审计
│   ├── packing_window.cpp / parallel_packing_lines.cpp / tilted_strip_frame.cpp
│   ├── geometry.py                      # 精确旋转正方形 SAT 碰撞、安全间距与认证封装
│   ├── repair3.py / build_v10.py        # 闭式径向安全收缩与字面量鲁棒重构
│   ├── contactlp.py / aniso.py / squash.py / rot.py / corner.py  # 接触 LP 刚性与旋转/挤压诊断
│   ├── lbfgs.py / quench.py / sa.py / fault_dp.py                # Numba L-BFGS 连续松弛套件
│   ├── score_fast.py / search_job.py / sq_struct_lib.py / sq_struct_workers.py
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 编译 C++ 引擎并校验提交
g++ -O3 -std=c++17 src/sa_pack.cpp -o sa_pack
g++ -O3 -std=c++17 src/packtool.cpp -o packtool
./packtool score outputs/submission.csv outputs/score_report.csv
python src/score_fast.py outputs/submission.csv --max-gap-report 20
```
