# DarkJVAnalyzer PyQt5 v2

用于批量处理 PAIOS 导出的暗态 JV / dark current 数据。

## v2 更新

- 指标名称简化，关键指标放在最前面：
  - `Jrev(-0.5V)`
  - `Jfwd(+0.5V)`
  - `RR(0.5V)`
  - `Rsh0`
  - `Jmin`
  - `V@Jmin`
  - `n`
  - `J0`
  - `fitR2`
- 增加文件目录列表，分析后的文件会显示在左侧。
- 点击文件可以查看单个文件暗 JV 曲线。
- 可按某个指标排序。
- 可按文件名关键词筛选。
- 可复制：
  - 原始数据：`Voltage(V)` + `Current(mA/cm2)`
  - 处理数据：`Voltage(V)` + `AbsCurrent(mA/cm2)` + `log10AbsCurrent`
  - 当前样品指标行

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

## 推荐设置

```text
指标电压：-0.5,-0.3,-0.1,0.1,0.3,0.5
整流比电压：0.5
零偏Rsh窗口：0.05
二极管拟合窗口：0.08 到 0.25
```

## 注意

半对数暗电流图显示的是 `|J|`，Excel 和复制原始数据中仍保留带符号电流。
