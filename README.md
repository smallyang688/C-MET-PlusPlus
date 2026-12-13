# C-MET++ · 跨模态说话人脸情绪编辑

[交互演示](https://smallyang688.github.io/C-MET-PlusPlus-Page/) · [网页源码](https://github.com/smallyang688/C-MET-PlusPlus-Page) · [完整评测 JSON](cmet_pp/runs/full1546_benchmark.json) · [原版 C-MET](https://github.com/ChanHyeok-Choi/C-MET)

给定一段说话视频，能否只用一句参考语音改变人物的表情，同时尽量保持身份、头部姿态和口型？这份《多模态学习》课程项目基于 [Cross-Modal Emotion Transfer for Emotion Editing in Talking Face Video](https://arxiv.org/abs/2604.07786)，研究少样本情绪迁移、文本控制和跨角色表情编辑。

## 实验结果

在 CREMA-D 的 1,546 对测试样本上，C-MET++ 使用一条目标情绪参考和一条中性参考时，Emotion-FAN 的五分类准确率为 **50.19%**，比原版 10-shot 高 **5.30 个百分点**。只在原版上增加时序平滑和强度约束时，抖动下降，情绪准确率也下降。完整版加入语音提纯和连接器微调，改善了两项指标。

| 方法 | 情绪准确率 ↑ | FID ↓ | FVD-R3D18 ↓ | 表情抖动 ↓ |
| --- | ---: | ---: | ---: | ---: |
| C-MET 1-shot | 36.55% | 38.21 | 18.45 | 0.3396 |
| C-MET 10-shot | 44.89% | 37.99 | 17.70 | 0.3360 |
| 仅 Track B 后处理，10-shot | 39.39% | 35.25 | 17.12 | 0.2347 |
| C-MET++ 1-shot | 50.19% | 32.34 | 15.52 | 0.2607 |
| C-MET++ 10-shot | 54.01% | 32.17 | 15.48 | 0.2609 |

这些数值来自本项目的 [EDTalk 评测流程](cmet_pp/eval_full1546.py)。同一分类器在真实目标视频上的准确率为 82.92%。不同情绪的收益有差异，例如 10-shot 的恐惧识别率从 34.65% 降至 19.76%。静态页面的角色演示另行渲染，不计入上表。

**数据划分**　ESP 拟合和 B3 微调按片段排除测试样本。同一说话人可能同时出现在训练和测试中。用于约束表情分布的统计量来自测试片段的 EDTalk 缓存，评测参考语音从完整语音池按类抽取。解读结果时应考虑这些条件。开发集的 300 对样本从测试表中抽取，用于探索和消融。

## 代码导览

| 入口 | 作用 |
| --- | --- |
| [track_a/esp.py](cmet_pp/track_a/esp.py) | 提纯语音情绪向量，减少说话人和台词干扰 |
| [track_a/text_bridge.py](cmet_pp/track_a/text_bridge.py) | 把中英文情绪描述映射到语音情绪空间 |
| [track_b/](cmet_pp/track_b/) | 依据韵律调节强度，平滑表情轨迹并约束幅度 |
| [train_cmetpp_b3.py](cmet_pp/train_cmetpp_b3.py) | 用特征监督和教师蒸馏微调表情连接器 |
| [reference_average.py](cmet_pp/reference_average.py) | 逐对累加十个语音差向量，复现原版十对参考的均值计算 |
| [fit_sarcasm.py](cmet_pp/fit_sarcasm.py) | 用七个基本情绪方向拟合讽刺语气，再比较原版连接器的表情预测 |
| [runs/](cmet_pp/runs/) | 全量评测、开发集消融、跨角色测试和扩展情绪分析 |
| [render_story_demos.py](cmet_pp/render_story_demos.py) | 生成展示用的驱动序列 |
| [mascot_rig_engine.py](cmet_pp/mascot_rig_engine.py) | 用规则将表情和韵律信号映射到卡通角色 |

## 运行研究代码

若只需查看实验结果，可以直接打开上面的 JSON 或交互演示。以下步骤面向需要重新运行训练和评测的读者。

### 1. 准备代码和环境

在 Linux 上使用 Python 3.9、FFmpeg 和支持 CUDA 的 PyTorch。实验环境使用 PyTorch 2.3.1、torchvision 0.18.1 和 torchaudio 2.3.1（CUDA 12.1）。[requirements.txt](requirements.txt) 记录核心依赖版本，尚未在全新环境中逐项复现。上游项目的可选演示依赖可能需要独立环境。

```bash
git clone https://github.com/smallyang688/C-MET-PlusPlus.git
cd C-MET-PlusPlus
git clone https://github.com/ChanHyeok-Choi/C-MET.git C-MET
git -C C-MET checkout 44ccf3a88cf46b4db56755ca93f2fad12a660fbb
git -C C-MET apply ../patches/cmet-inference.patch
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

补丁包含本项目对上游推理代码的两项改动，分别是分块提取表情特征和处理视频帧率类型。上游代码的 Apache 2.0 许可证见 [patches/LICENSE-C-MET](patches/LICENSE-C-MET)。

### 2. 准备外部资源

按 [C-MET 的说明](https://github.com/ChanHyeok-Choi/C-MET#-quick-start) 获取权重，按 [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) 的使用条件获取原始数据。确认以下路径可用，保留上游的音频特征和测试清单。

```text
C-MET/
├── audios/{MEAD,gemini}/
├── checkpoints/_epoch_2105_checkpoint_step000200000.pth
├── pretrained_weights/{Audio2Lip.pt,EDTalk.pt}
├── evaluation/Emotion-FAN/checkpoints/Emotion-FAN_CREMA_D.pth
└── dataset/CREMA_D/
    ├── test.csv
    └── raw/{AudioWAV,VideoFlash}/
```

### 3. 提取特征、训练并评测

以下命令从研究仓库根目录执行。首次运行可能下载预训练模型，重新评测会更新仓库里的同名实验文件。

```bash
python cmet_pp/preprocess_cremad.py
python cmet_pp/cache_features.py --part all
python cmet_pp/extract_train_edtalk.py
python cmet_pp/track_a/esp.py
python cmet_pp/train_cmetpp_b3.py
python cmet_pp/eval_full1546.py
```

### 复现三维 UMAP

运行上面的 `python cmet_pp/track_a/esp.py` 会生成两份结果。报告沿用 `umap_esp.json`，网页图 3 使用 `umap_esp_3d.json`。两者来自相同的 341 对 CREMA-D 语音和相同的中性参考。用原始和 ESP 处理后的 1,024 维语音差向量分别拟合三维 UMAP，设置为 `n_components=3, n_neighbors=15, min_dist=0.15, metric="cosine", random_state=42`。

网页保留两组原始三维坐标，显示时先分别居中，再按录音对应关系做正交 Procrustes 对齐。对齐使用坐标，不使用情绪标签，保持每组点内的欧氏距离。切换动画帮助跟踪样本。情绪、说话人轮廓系数在 1,024 维特征空间中用余弦距离计算。仓库保留[网页展示用的坐标](cmet_pp/track_a/artifacts/umap_esp_3d.json)。我们在原实验环境中用 PyTorch 默认的 24 个 CPU 线程复算过，结果与该文件一致。重新拟合 ESP 时，线程数或数值库的变化可能影响投影。

### ESP 处理前后的类内和类间距离

[图 3](https://smallyang688.github.io/C-MET-PlusPlus-Page/#fig-esp) 和[原始统计](cmet_pp/track_a/artifacts/esp_distances.json)使用相同的 341 对 CREMA-D 参考语音。调用上面的 ESP 脚本即可复算。ESP 会校准向量长度，因此先对两组 1,024 维语音差向量分别做 L2 归一化，再比较方向。所有距离都在 UMAP 投影前计算。

- 类内距离取同一情绪中所有不同样本对的平均欧氏距离，再对五种情绪取等权平均。每类的均值都下降，总体从 0.701 降至 0.352，下降 49.8%。
- 类间距离将每种情绪视为一个经验分布，类内每条录音等权。用 [SciPy 的多维 Wasserstein-1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance_nd.html) 计算两个分布之间的最小平均搬运距离，代价为欧氏距离。十个不同情绪对的距离都下降，等权平均从 0.878 降至 0.712，下降 18.9%。
- 类间均值除以类内均值从 1.25 增至 2.02。这个比值描述两种距离的相对大小。类内距离降幅更大，绝对类间距离也在缩小。独立计算的余弦轮廓系数从 0.348 增至 0.512。各项统计使用未舍入数值计算，结论限于这组样本。

### 导出课堂演示的方法动画

在仓库根目录运行。需要先按上文准备 CREMA-D 录音、训练和测试表情缓存、原版连接器权重和拟合好的 ESP 模型。可直接查看[网页的动画数据](https://github.com/smallyang688/C-MET-PlusPlus-Page/blob/main/js/method-data.js)。

```bash
python -m cmet_pp.export_speech > speech.json
python cmet_pp/export_motion.py > motion.json
```

- [语音提纯](cmet_pp/export_speech.py)将 5,373 段训练语音投到六个类别均值的前两个主轴上，显示类内波动。再用图 3 对应的一对愤怒和中性录音展示中性锚点、维纳滤波和软投影。32 × 32 色图按原顺序排列 1,024 个分量，以每个向量的三倍均方根截断、量化。投影和量化只用于显示。
- [动作控制与微调](cmet_pp/export_motion.py)在 CPU 上复算十对参考、无微调的动作控制实验。65 帧样例的第 27 帧由三个窗口覆盖。重叠图取第 9 个系数，限幅和门控图取十维变化的长度。微调另用训练集的一对样本，展示 60 帧中最突出的 21 帧如何确定训练目标。蒸馏的箭头是示意图。
- 网页将前者的 JSON 放到 `speech` 键下，与后者的 `motion` 和 `training` 两个键一起写入 `window.METHOD_DATA`。所有样例用于解释算法，汇总结果见上面的评测表。

### 非人角色复用的信号

[正文图 7a](https://smallyang688.github.io/C-MET-PlusPlus-Page/#fig-mascots)并排展示奶龙、奶蛙和奶蛋。三条演示分别使用 MEAD 的开心、愤怒、悲伤均值减中性均值，调用微调连接器和动作控制，在人脸上计算十维表情改动。每帧只把它的长度传给角色渲染器。角色的情绪预设和五官锚点由人工指定。三条台词不同，实验没有使用单对 ESP。

[角色渲染器](cmet_pp/mascot_rig_engine.py)将台词韵律与归一化后的改动长度按 65% 和 35% 混合，控制动作强弱。比例只描述这条控制曲线。嘴巴开合还使用音频特征，眼泪由悲伤模板触发。该演示说明强度信号可以跨角色复用，未检验陌生角色上的零样本情绪迁移。

如已准备好原始台词录音、脚本清单和 [render_canonical_driving.py](cmet_pp/render_canonical_driving.py) 产生的强度缓存，在项目根目录运行 `python -m cmet_pp.export_mascot_drives > drives.json`。导出脚本会对照渲染器复核每帧融合结果。网页[曲线数据](https://github.com/smallyang688/C-MET-PlusPlus-Page/blob/main/js/mascot-data.js)以每秒 25 帧保存两条输入，保留四位小数。

### 复现原版的十对参考

[原版推理代码](https://github.com/ChanHyeok-Choi/C-MET/blob/44ccf3a88cf46b4db56755ca93f2fad12a660fbb/inference.py#L173-L184)独立抽取 10 条目标语气和 10 条中性语音，分别求均值再相减。[图 2 动画](https://smallyang688.github.io/C-MET-PlusPlus-Page/?present=1&step=average#fig-pipeline)将两组录音按抽样顺序排列，逐行计算 Δaᵢ = E(目标ᵢ) − E(中性ᵢ)，把十个差相加再除以十，结果相同。录音无需同人同句。

我们固定一次抽样，用原版自带的 Gemini 讽刺语音和 MEAD 中性语音的 1,024 维特征作图。用剩下 15 条讽刺和 150 条中性语音的均值差作参照，第一对的方向余弦为 0.895，十对平均为 0.954。曲线只反映这次抽样的方向一致性，可能上下波动。原版模型无需这步对照。请先准备好原版 C-MET/audios 目录，在仓库根目录运行以下命令。

```bash
python cmet_pp/reference_average.py
python cmet_pp/reference_average.py --web > average-data.js
```

### 复现讽刺语气的组合实验

[网页动画](https://smallyang688.github.io/C-MET-PlusPlus-Page/?present=1&step=sarcasm#fig-pipeline)用 25 条合成讽刺语音和 160 条 MEAD 中性语音的均值差作为目标。我们用七个基本情绪相对中性的均值差做最小二乘拟合，各权重非负且总和为 1。所得百分比只描述这组录音在该约束下的拟合。原版连接器接收完整的 1,024 维语音差向量。

[结果](cmet_pp/runs/sarcasm_fit.json)中，拟合向量与目标的余弦为 0.960。[另一项投影实验](cmet_pp/compute_zeroshot_anatomy.py)放宽权重约束，得到 0.9642。我们还保持原版连接器、初始零残差和 40 个中性表情窗口（7 位说话人）相同，分别输入目标、拟合向量和开心方向。逐窗将 5 × 10 的预测残差展平后，与目标输入下的预测比较，拟合的平均余弦为 0.965，仅开心为 0.922。这项检查衡量模型输出的一致性。观众是否听出或看出讽刺仍需单独评测。

准备好上游 C-MET 权重及上面的两份特征缓存 `repo_e2v.pt`、`cremad_edtalk_2069.pt` 后，在仓库根目录使用 CPU 运行下列命令。第二条导出供网页使用的组均值差和汇总分数。

```bash
python cmet_pp/fit_sarcasm.py
python cmet_pp/fit_sarcasm.py --web > sarcasm-data.js
```

### 可选的展示组件

[LivePortrait](https://github.com/KwaiVGI/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) 与 [CosyVoice](https://github.com/FunAudioLLM/CosyVoice/tree/074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc) 分别用于跨角色重定向和语音合成，使用各自的环境。展示脚本约定这两个目录与 `cmet_pp/` 同级，并需要自行准备有权使用的 `assets_custom/` 素材。研究仓库不分发数据集、模型权重、原始录音或课程课件。

如需从本仓库的实验摘要更新网页数据，可将网页仓库克隆到 `cmetpp_keynote/` 后运行 `python cmet_pp/build_keynote_data.py`。发布前检查生成文件，避免包含本地路径或私人脚本。演示中的语音和人像包含合成或编辑内容，不代表相关人物的实际发言或立场。
