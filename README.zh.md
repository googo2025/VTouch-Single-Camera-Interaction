# VTouch · 单相机视触觉交互

[English](README.md) · [中文论文](papers/VTouch_zh.pdf) · [英文论文](papers/VTouch_en.pdf) · [正式发布与下载](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0)

硅胶套内只有一台相机。通过观察模压内纹理随接触怎样变化，VTouch 输出接触位置、相对强度、滑动方向和摇杆反馈。

![手持 VTouch 实时操作，界面显示内视相机、局部热点、接触位置和摇杆输出。](assets/prototype-demo.gif)

*手持画面来自补充视频 S1。以下指标来自打印机标定实验。*

## 实拍与特征

![三组标定按压的内视原图、热点和横纹叠图，以及同步侧视。](figures/figure2_machine.png)

静态与动态热点用于找局部变化，横纹反映不同位置的环形几何变化，整场 DIS 保留了完整的光学运动。交互界面结合顶心与侧壁的独立观测，实现摇杆、上下侧壁按压与轴向滑动反馈。

| 数据和任务 | 结果 |
| --- | --- |
| 12 个角度、431 段留出按压录像 | 热点＋横纹的名义轴向误差由 **2.48 mm 降至 2.12 mm**，P90 **4.03 mm**。 |
| 指令行程、工装角度 | 整场 DIS 平均误差分别为 **0.38 mm** 和 **10.72°**。 |
| 留出轴向滑动 | 热点＋环带特征在 **2,241 / 2,321** 个轴滑窗口检出并判对方向。 |
| 未见横向滑动 | 加入法向加载和长按负例后，横滑误报由 **524 / 524** 降至 **307 / 524**，轴滑正确输出为 **2,178 / 2,321**。 |

![工位和指令行程消融，以及融合相对单一路线的误差与区间。](figures/figure3_station.png)

评价根据打印机名义轴向工位、指令行程和运动方向。真实压痕深度、完整三维表面及跨用户表现仍需独立测量。

## 论文、数据和代码

- [中文 PDF](papers/VTouch_zh.pdf) · [可编辑中文全文](papers/VTouch_zh.md)
- [英文 PDF](papers/VTouch_en.pdf) · [可编辑英文全文](papers/VTouch_en.md)
- [复跑说明与数据字典](docs/reproduction.md) · [历史基线证据](historical/README.md)
- [内纹理仿真图与来源](docs/simulation.md)
- [下载全部复现数据、代码包、双语论文与补充视频](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0)

复现包包括论文实际用到的内视图像、机器名义标签、采集计划划分、逐窗时钟和特征。小包适合快速复算结果。无损图像包可以从图像重算特征。

代码采用 [MIT](LICENSE)。项目自行产生的论文、数据、图表和补充视频采用 [CC BY 4.0](RIGHTS.md)。
