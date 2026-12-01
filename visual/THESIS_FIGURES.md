# 论文插图格式

依据 `/home/bigegg/Downloads/附件5 [博硕] 机械工程学院学位论文格式审查表（2026春季版）.pdf` 第15项，内容跨PDF第3、4页。以下区分出图设置与最终论文排版事项。

## 本次已执行的出图设置

| 条目 | 设置 |
| --- | --- |
| 15a、15c 精练清晰与自明性 | 删除图内重复的大标题，保留必要图例和标注；提供中文总图题建议 |
| 15e 分图题 | 中文分图题位于分图下方，编号使用(a)、(b)等英文括号 |
| 15f 统一字号 | 每幅图内的坐标、刻度、图例、标注、色条与分图题统一为五号10.5 pt |
| 15g 单位 | 采用X/m、Y/m、Z/m、距离/m、u/px、v/px格式 |
| 15k、15l 图内文字 | 说明和图例使用中文，保留FPS、SA1、SA2、t-SNE等缩写；标点使用英文标点 |
| 用户要求的白底 | 图纸、二维坐标区域、三维背景面、交互HTML场景均为白色，保留浅色网格线 |
| 用户要求的色条和坐标布局 | 距离色条竖直置于整图右侧；三维展示Z轴及刻度位于左侧，Y轴在底部左侧，X轴在底部右侧 |
| 图幅与导出 | 原生宽度154 mm，PNG为300 dpi；PDF嵌入字体，SVG文字转路径，避免迁移机器后字体丢失 |

154 mm取自A4纸宽210 mm减去左右各28 mm页边距。300 dpi是本次出图设置，审查表第15项没有规定DPI下限。不要通过缩放整幅图来调整字号；按原生宽度插入可保持五号大小。色条在矢量图和四联图中使用相同的距离范围。

三维展示默认使用-135度方位角，HTML初始相机的X和Y分量均为负。实际导出时核验Z轴线投影位于坐标区域左半侧，色条竖直且位于全部数据子图右侧。XYZ数值、物理坐标定义和采集机位不作变换；机位图、SA图及配对图的三维面板使用对应的左侧Z轴展示。

## 字体的实际情况

参考项目 `introduce.md` 第10章指向 `.runtime/paper-preview-smoke-format15-ticks/prepare.py` 和 `render.py`。其字体候选为Times New Roman、Liberation Serif、SimSun、Noto Serif CJK SC，产物manifest实际声明中文使用Noto Serif CJK SC、英文和数字使用Liberation Serif，目标字号约9.1 pt。覆盖图脚本也采用字体回退，设置为9 pt。

本项目沿用该机制，优先选择宋体SimSun和Times New Roman，缺失时选择Noto Serif CJK SC和Liberation Serif。本机当前使用后两者。字体名称仍与15d、15f的严格要求有差异，因此不能把当前预览声称为指定字体的最终合规版。本次统一字号为10.5 pt。

已有合法字体文件时，可放入 `visual/fonts/`，或通过环境变量指定，再执行重绘。脚本会自动注册字体，不必修改系统字体目录。manifest中的`exact_required_fonts`反映是否使用了两种指定字体。

~~~bash
VISUAL_FONT_SIMSUN=/本地字体路径/simsun.ttc \
VISUAL_FONT_TIMES=/本地字体路径/times.ttf \
bash visual/run.sh restyle.py \
    --input-dir visual/outputs/pickcube-v1-preview-20261130
~~~

## 论文中仍需设置的事项

| 条目 | 论文排版时的处理 |
| --- | --- |
| 15a、15b、15c 总图号和图题 | 根据实际章号和顺序编号，如“图 3-1”；图号后空两个半角空格；图题不含标点，名称应说明内容 |
| 15d 总图题与图注 | 总图题在图下居中；硕士只用中文，博士需中英文对照且中文在上；图注在总图题上方；宋体/Times New Roman五号，最小行距18磅 |
| 15h 正文提示 | 在图前使用“如图3-1所示”等明确引用，并随实际编号更新 |
| 15i、15j 跨页 | 图片和图题保持同页；多分图必须跨页时，总图题仅在后一页出现 |
| 15m 间距 | 图前、总图题后与正文各留正文0.5行；图片与图题之间、分图之间不空行；连续图表之间按最小18磅行距空0.5行 |
| 15n 引用图 | 仅引用的图需要在图题右上角标文献号；本次图由自身实验记录生成 |
| 15o 宽图 | 本次图原生宽154 mm；版面仍容不下时，图和图题一起逆时针旋转90度，页眉与页码保持不变 |

不将尚未确定的章号硬编码到图片。每批输出中的 `figure_captions.md` 提供中文总图题建议。修改论文页面设置或插入比例后，应重新核对字号和页边距。

## 已有样例的更新和核验

~~~bash
bash visual/run.sh restyle.py \
    --input-dir visual/outputs/pickcube-v1-preview-20261130
bash visual/run.sh review.py \
    --input-dir visual/outputs/pickcube-v1-preview-20261130
~~~

重绘读取frame.npz和embedding.csv，保留原有数据与t-SNE二维坐标，不重新采集闭环或重新拟合。替换图前完整备份旧目录，备份位置记录在format15_checks.json。核验包括真实绘图对象的字体大小、坐标区域和三维背景面颜色、PNG的物理宽度与DPI，以及数值文件的SHA-256一致性。
