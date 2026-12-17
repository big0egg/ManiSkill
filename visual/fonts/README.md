# 本地论文绘图字体

当前已下载并注册宋体 SimSun 5.16，以及 Times New Roman 2.82 的常规、粗体、斜体和粗斜体。绘图仅在本项目进程注册字体，无需更改系统字体目录。

宋体文件来自公开的 [NEU-Thesis 论文模板](https://github.com/sci-m-wang/NEU-Thesis/blob/main/simsun.ttc)，实际内部family为SimSun；字体系列信息可见 [Microsoft字体说明](https://learn.microsoft.com/en-us/typography/font-list/simsun)。Times来自 [Microsoft corefonts 的 times32.exe](https://sourceforge.net/projects/corefonts/files/the%20fonts/final/times32.exe/download)，安装包SHA-256已核对SourceForge公布值，仅读取并解包字体，未执行Windows程序。

各文件版本、内部family和SHA-256保存在 [manifest.json](manifest.json)。字体版权与许可归原权利人；二进制仅保存在本机，Git忽略这些文件，源码和来源记录保留。

`shared/style.py`自动加载本目录字体。每组图片的manifest记录实际family及字体文件路径；整套检查同时读取PDF的嵌入字体，确认中文使用SimSun，英文数字使用TimesNewRoman。指定字号为10.5 pt，图幅按最终宽度导出。
