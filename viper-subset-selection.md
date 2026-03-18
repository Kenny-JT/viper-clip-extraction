# VIPER Subset Selection — Analysis & Candidate Approaches

## 1. VIPER Dataset Summary (Val Split)

| Property | Value |
|----------|-------|
| Sequences | 47 (val), 77 (train), 60 (test, no labels) |
| Total frames (val) | 49,815 |
| Resolution | 1920x1080, uniform |
| FPS | ~15 fps |
| Sequence length | mean 1,060 frames (~70 s), median 882, range 171–4,816 |
| Categories | 23 evaluated (10 thing + 13 stuff) + 9 non-evaluated |
| Instances/frame | mean ~32, median 28, max 112 |
| Weather | 5 types: day (12), sunset (10), night (10), snow (8), rain (7) |
| Origin | Synthetic (GTA V), perfect ground truth |
| Extra modalities | 3D bounding boxes, camera projection/view matrices per frame |
| Data location | `/u/jtu9/scratch/sgg/datasets/viper/val/extracted/val/` |

### Key Structural Differences from VIPSeg (methodology.pdf reference)

| Dimension | VIPSeg | VIPER |
|-----------|--------|-------|
| Pool size | 3,149 videos | 47 sequences (val) / 124 (train+val) |
| Duration | Very short (~1.6 s, 24 frames avg) | Very long (~70 s, 1,060 frames avg) |
| Quality concerns | Real video — blur, compression, inconsistent annotations | Synthetic — perfect labels, no quality degradation |
| Resolution | Variable (62% 1080p, 27% 720p) | Uniform 1920x1080 |
| Scene diversity | 45 scene types, 9 broad categories | Single domain (urban driving), 5 weather conditions |
| Categories | 124 (58 thing + 66 stuff) | 23 evaluated (10 thing + 13 stuff) |
| 3D data | No | Yes (3D bboxes + camera matrices) |

**Bottom line**: VIPSeg 的筛选问题是"从 3000+ 短片段中选 350 个高质量、有代表性的"。VIPER 的问题完全不同 — 池子小（47 个序列），但每个序列极长。筛选的核心问题变成了：

1. **选哪些序列？** — 天气/复杂度/类别覆盖
2. **每个序列用多长？** — 是否需要截取子片段？
3. **序列内哪些帧最值得分析？** — 事件密集区间 vs 平坦区间

---

## 2. VIPER 数据特征分析

### 2.1 类别分布 (Long-Tail)

**高频 (>90% 帧出现)**:
road (99%), person (99%), building (98%), infrastructure (98%), sky (98%), tree (98%), car (97%), terrain (96%), sidewalk (94%), vegetation (90%)

**中频 (30-90%)**:
billboard (71%), trash (69%), trafficlight (68%), trashcan (68%), truck (56%), trafficsign (50%), fence (50%), mobilebarrier (37%), bus (30%)

**低频 (<30%)**:
firehydrant (28%), chair (24%), van (23%), motorcycle (21%)

**像素占比前 5**: road 25.8%, car 19.5%, building 16.4%, sky 12.0%, sidewalk 7.5%

→ 这意味着某些稀有类（motorcycle, van, chair, firehydrant）只在特定序列出现，**筛选时必须确保这些序列被选中**。

### 2.2 序列长度分层

| Tier | 帧数范围 | 时长 | 大约数量 | 备注 |
|------|----------|------|----------|------|
| Short | <500 | <33s | ~10 | 较短但可能场景紧凑 |
| Medium | 500-1500 | 33-100s | ~25 | 主体 |
| Long | >1500 | >100s | ~12 | 包括极端 outlier (4816 frames ~5.4 min) |

### 2.3 天气分布 (帧级)

| Weather | Sequences | Frames | % Frames |
|---------|-----------|--------|----------|
| day | 12 | 15,144 | 30% |
| sunset | 10 | 10,939 | 22% |
| night | 10 | 10,276 | 21% |
| snow | 8 | 7,149 | 14% |
| rain | 7 | 6,305 | 13% |

→ 天气是 VIPER 独有的天然分层轴。每种天气对图像特征（亮度、对比度、可见性）影响巨大。

### 2.4 Methodology.pdf 方法的适用性分析

| 方法组件 | VIPSeg 用途 | VIPER 适用？ | 原因 |
|----------|------------|-------------|------|
| IQS (Image Quality Score) | 过滤模糊/过暗/压缩差的视频 | **部分适用** | 合成数据无压缩/模糊问题，但 brightness 分量对夜间/雨天有区分度 |
| AQS (Annotation Quality Score) | 过滤标注不完整/不一致的视频 | **不适用** | 合成数据标注完美，coverage/temporal consistency 恒定高分 |
| Duration-aware scoring (Rdur) | 偏好长视频 | **需反转** | VIPER 序列已经很长，可能需要偏好截取合适长度的子片段 |
| Category richness (Rcat) | 偏好类别丰富的视频 | **适用** | 稀有类的覆盖仍然重要 |
| Scene complexity (Rscene) | 偏好实例密集的视频 | **适用** | 实例数变化大 (0-112)，高密度帧更适合 SGG |
| Two-phase greedy selection | 先覆盖稀有类，再填充高分视频 | **思路可借鉴** | 但池子只有 47 个，算法需要简化 |

---

## 3. Candidate Filtering Approaches

### Approach A: Weather-Stratified × Complexity Ranking

**思路**: 以天气为分层轴，每层内按场景复杂度排序选取。

**步骤**:
1. 按 5 种天气分组
2. 每个序列计算 **场景复杂度分数**:
   - `instance_density`: 平均实例数/帧
   - `category_coverage`: 出现的 evaluated 类别数 / 23
   - `rare_category_bonus`: 包含稀有类 (motorcycle, van, chair, firehydrant, bus) 加分
3. 每种天气中选 top-k 序列，保证天气均匀覆盖
4. 最终 k_per_weather × 5 = 目标子集大小

**优点**: 简单直观，保证天气多样性
**缺点**: 不考虑序列内部的时间动态

**适合产出**: 序列级子集（不截取）

---

### Approach B: Instance Dynamics Scoring (时间动态评分)

**思路**: VIPER 的核心优势是长序列 + 实例追踪。应该选"发生了很多事"的序列，而非平淡无奇的。

**步骤**:
1. 遍历每个序列，从 `inst/` masks 或 `bb/` bounding boxes 中提取:
   - `enter_count`: 新出现的实例数（跨帧首次出现）
   - `exit_count`: 消失的实例数
   - `interaction_density`: 同时在场的 thing 实例数的时间均值
   - `instance_turnover_rate`: (enter + exit) / sequence_length — 场景变化频率
2. 用 bounding box 位置计算:
   - `proximity_events`: 两个 thing instance bbox IoU > 0 的帧数（潜在 dynamic edge）
   - `fg_bg_diversity`: thing 在不同 stuff 区域上出现的组合数（潜在 FG-BG edge）
3. 综合打分: `dynamics_score = w1*turnover + w2*interaction_density + w3*proximity_events`
4. 结合天气分层选取

**优点**: 直接面向 SGG pipeline 的需求（关系丰富的序列更有价值）
**缺点**: 计算开销大（需遍历全部帧的 bbox），实现复杂

**适合产出**: 序列级子集，或标记"事件密集区间"

---

### Approach C: Sub-Sequence Extraction (滑动窗口)

**思路**: 47 个序列每个平均 1060 帧，全用太多。用滑动窗口提取最有价值的固定长度子片段。

**步骤**:
1. 定义窗口大小 W（如 150 帧 ≈ 10 秒 ≈ 与 pipeline 采样兼容）
2. 滑动窗口步长 S（如 W/2 = 75 帧）
3. 每个窗口计算:
   - `n_unique_instances`: 窗口内出现的独立实例数
   - `n_categories`: 窗口内出现的 evaluated 类别数
   - `instance_flux`: 窗口内实例进出数
   - `spatial_diversity`: bbox 位置的空间分布熵
4. 每个序列选 top-1 或 top-2 窗口
5. 跨序列去重 + 天气分层

**优点**: 充分利用长序列，精确定位"最有趣"的 10 秒；子集大小灵活可控
**缺点**: 丢失序列级的长时间关系；需要选定窗口大小

**适合产出**: 子片段集合

---

### Approach D: Category-Coverage-First Selection (类别覆盖优先)

**思路**: 借鉴 methodology.pdf 的 rare-first 策略，但适配 VIPER 的小池子。

**步骤**:
1. 列出 23 个 evaluated 类别
2. 按每类出现的序列数排序（稀少优先）: motorcycle < van < chair < firehydrant < bus < ...
3. 贪心: 从最稀有类别开始，选包含该类别的最佳序列（复合评分最高）
4. 直到所有类别至少 k 个序列覆盖
5. 剩余名额按 weather balance + complexity 填充

**优点**: 保证类别覆盖完整性（不遗漏 motorcycle 等稀有类）
**缺点**: 47 个序列池很小，可能类别覆盖本身就需要大部分序列

**适合产出**: 序列级子集

---

### Approach E: 3D Spatial Diversity Scoring (3D 空间多样性)

**思路**: VIPER 独有 3D bbox + camera matrices。利用 3D 信息评估空间关系潜力。

**步骤**:
1. 从 `bb/` CSV 读取 3D bounding boxes（世界坐标）
2. 计算每帧:
   - `3d_proximity_pairs`: 3D 距离 < 阈值的 thing-thing 对数
   - `spatial_layout_entropy`: 3D 空间中 thing 分布的熵
3. 从 `camera/` 读取相机运动:
   - `ego_speed`: 相邻帧位移 → 区分静止/缓行/快速
   - `ego_rotation`: 相邻帧旋转 → 检测转弯/变道
4. 评估序列的 3D 场景复杂度

**优点**: 利用了 VIPER 独有的 3D 数据，其他数据集做不到
**缺点**: 依赖 3D bbox CSV 格式的正确解析；pipeline 本身不用 3D 信息，可能 over-engineer

**适合产出**: 序列级子集或子片段标注

---

### Approach F: Composite Score (Adapted) — 综合评分改版

**思路**: 参考 methodology.pdf 的 CSv3，但针对 VIPER 特点重新设计权重和分量。

**组件**:
```
CS_viper = w1*Rweather + w2*Rcat + w3*Rscene + w4*Rdyn + w5*Rlength
```

| Component | Weight | Definition |
|-----------|--------|------------|
| Rweather | 0.10 | 天气多样性贡献（被选子集整体的天气分布均匀度，非序列级） |
| Rcat | 0.25 | min(100, N_cat / 15 * 100) — 序列内 evaluated 类别数 |
| Rscene | 0.25 | min(100, avg_thing_instances / 20 * 100) — 平均实例密度 |
| Rdyn | 0.25 | min(100, instance_turnover / max_turnover * 100) — 时间动态 |
| Rlength | 0.15 | 偏好中等长度（太短信息少，太长冗余），倒 U 型: peak at ~1000 frames |

**选择流程**:
1. 计算每个序列的 CS_viper
2. Phase A: 稀有类覆盖（确保 motorcycle, van, chair, firehydrant, bus 各 ≥1 序列）
3. Phase B: 天气均衡填充（每种天气 ≥ 目标比例）
4. Phase C: 按 CS_viper 排序补满

**优点**: 综合考虑所有维度
**缺点**: 权重需调参；对 47 个序列的池子可能 over-engineered

---

## 4. Approach Comparison

| Approach | 复杂度 | 利用 VIPER 独有特征 | 适合池子大小 | 产出粒度 | 对 SGG 直接相关性 |
|----------|--------|---------------------|-------------|----------|------------------|
| **A: Weather×Complexity** | 低 | 天气 | 47 刚好 | 序列 | 中 |
| **B: Instance Dynamics** | 高 | 实例追踪 | 47 | 序列 | **高** |
| **C: Sub-Sequence** | 中 | 长序列 | N/A (提取子段) | 子片段 | 高 |
| **D: Category-First** | 低 | 无 | 47 (偏小) | 序列 | 中 |
| **E: 3D Spatial** | 高 | 3D bbox + camera | 47 | 序列/子段 | 中 (pipeline 不用 3D) |
| **F: Composite** | 中 | 综合 | 47 | 序列 | 高 |

---

## 5. Recommendation

考虑到 VIPER 的特殊性（池子小、序列长、合成数据、天气多样），建议组合策略:

1. **先做 D (Category-First)** 确保稀有类覆盖 — 低成本高回报
2. **在此基础上叠加 A (Weather Stratification)** — 确保 5 种天气均有代表
3. **序列内用 C (Sub-Sequence)** — 从长序列中截取最有价值的片段
4. **B (Instance Dynamics) 作为评分依据** — 用 turnover/proximity 给序列和子片段打分

或者更简单的路线:
- **F (Composite) + C (Sub-Sequence)** = 用综合评分选序列 + 从选中序列提取最佳子片段

---

## 6. Open Questions

1. **目标子集大小是多少？** — budget-analysis-v3.md 里 Tier 1 分配 VIPER 47 个 (全 val)，如果目标是从 train+val 124 个中选，策略不同
2. **是否考虑下载 train split？** — 77 个 train 序列会让池子大到更有筛选空间
3. **子片段还是全序列？** — pipeline 是否需要完整序列，还是可以接受截取的子片段
4. **pipeline 的帧采样策略？** — 如果 pipeline 只采样 3-5 帧/视频做 SGG，那长序列内的哪些帧最重要
5. **是否需要和 VIPSeg 的筛选方法保持一致的评分框架？** — 跨数据集可比性
