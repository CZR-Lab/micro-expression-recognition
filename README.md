# 微表情识别系统

本项目从单人正面视频中提取面部关键点，用区域光流定位候选区间，输出六类表情分数和五类面部动作线索。动作线索用于逐帧复核。

## 数据集

第一部分使用 CAS(ME)³ 的课程数据。原始数据由使用者单独获取，并按数据集许可和课程要求使用。项目组提供的获取入口是[百度网盘](https://pan.baidu.com/s/1O7VN1C0iN2Muzehtv6_4Gw?pwd=et49)，提取码为 `et49`。

## 运行和结果

Windows 上的本地推理入口是 `start_video.cmd`。运行需按[交付说明](交付说明.md)放好本地运行时、模型和 GUI 资源。GitHub 仓库提供源代码及汇总指标，完整运行材料见课程交付包。

导入页支持选择自己的短视频，也可直接点击三个示例按钮。示例取自本地另备的 `me-cuts.zip`。把其中的 `sub11-4.mp4`、`sub08-2.mp4` 和 `sub09-1.mp4` 放入 `results/final_v3/samples/` 即可使用。

- [历版分类实验汇总](results/classification_method_comparison.csv)
- [第三版定位和分类评估](results/final_v3/comparison.csv)
