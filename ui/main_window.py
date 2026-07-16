from pathlib import Path
from typing import Optional, Dict, List
import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFileDialog,
    QPushButton,
    QLabel,
    QLineEdit,
    QTextEdit,
    QMessageBox,
    QCheckBox,
    QTableWidget,
    QTableWidgetItem,
    QSplitter,
    QGroupBox,
    QFormLayout,
    QDoubleSpinBox,
    QListWidget,
    QListWidgetItem,
    QComboBox,
)

from core.paios_jv_loader import find_candidate_files, load_jv_file
from core.metrics import JVAnalysisConfig, analyze_jv_dataset, compact_metric_columns
from models.dataset import JVDataset
from plotting.plot_widget import PlotWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("DarkJVAnalyzer - PyQt5 v2")
        self.resize(1450, 860)

        self.datasets: List[JVDataset] = []
        self.summary_df: Optional[pd.DataFrame] = None
        self.filtered_df: Optional[pd.DataFrame] = None
        self.dataset_by_sample: Dict[str, JVDataset] = {}

        self.plot_widget = PlotWidget()
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)

        self.file_list = QListWidget()
        self.file_list.itemSelectionChanged.connect(self.on_file_selected)

        self.table = QTableWidget()
        self.table.itemSelectionChanged.connect(self.on_table_selected)

        controls = self._build_controls()

        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.addWidget(controls)
        left_layout.addWidget(QLabel("文件目录 / 分析结果"))
        left_layout.addWidget(self.file_list)
        left_layout.addWidget(QLabel("日志"))
        left_layout.addWidget(self.log_box)
        left_panel.setLayout(left_layout)

        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.addWidget(self.plot_widget)
        right_layout.addWidget(QLabel("关键指标表"))
        right_layout.addWidget(self.table)
        right_panel.setLayout(right_layout)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([480, 970])

        self.setCentralWidget(splitter)

    def _build_controls(self) -> QWidget:
        box = QGroupBox("批量处理设置")
        form = QFormLayout()

        folder_row = QHBoxLayout()
        self.input_dir_edit = QLineEdit()
        self.input_dir_edit.setPlaceholderText("选择包含 JV Basic 文件的文件夹")
        btn_browse_input = QPushButton("选择输入文件夹")
        btn_browse_input.clicked.connect(self.choose_input_dir)
        folder_row.addWidget(self.input_dir_edit)
        folder_row.addWidget(btn_browse_input)
        form.addRow("输入目录", folder_row)

        output_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("可选；默认 input/dark_jv_results")
        btn_browse_output = QPushButton("选择输出文件夹")
        btn_browse_output.clicked.connect(self.choose_output_dir)
        output_row.addWidget(self.output_dir_edit)
        output_row.addWidget(btn_browse_output)
        form.addRow("输出目录", output_row)

        self.recursive_check = QCheckBox("递归读取子文件夹")
        self.recursive_check.setChecked(False)
        form.addRow(self.recursive_check)

        self.dark_only_check = QCheckBox("只处理 Light Intensity = 0 的暗态 JV")
        self.dark_only_check.setChecked(True)
        form.addRow(self.dark_only_check)

        self.voltages_edit = QLineEdit("-0.5,-0.3,-0.1,0.1,0.3,0.5")
        form.addRow("指标电压/V", self.voltages_edit)

        self.rect_voltage_spin = QDoubleSpinBox()
        self.rect_voltage_spin.setRange(0.01, 2.0)
        self.rect_voltage_spin.setDecimals(3)
        self.rect_voltage_spin.setSingleStep(0.05)
        self.rect_voltage_spin.setValue(0.5)
        form.addRow("整流比电压/V", self.rect_voltage_spin)

        self.rsh_window_spin = QDoubleSpinBox()
        self.rsh_window_spin.setRange(0.005, 0.3)
        self.rsh_window_spin.setDecimals(3)
        self.rsh_window_spin.setSingleStep(0.005)
        self.rsh_window_spin.setValue(0.05)
        form.addRow("零偏Rsh窗口/±V", self.rsh_window_spin)

        diode_row = QHBoxLayout()
        self.diode_min_spin = QDoubleSpinBox()
        self.diode_min_spin.setRange(0.0, 2.0)
        self.diode_min_spin.setDecimals(3)
        self.diode_min_spin.setValue(0.08)
        self.diode_max_spin = QDoubleSpinBox()
        self.diode_max_spin.setRange(0.0, 2.0)
        self.diode_max_spin.setDecimals(3)
        self.diode_max_spin.setValue(0.25)
        diode_row.addWidget(self.diode_min_spin)
        diode_row.addWidget(QLabel("到"))
        diode_row.addWidget(self.diode_max_spin)
        form.addRow("二极管拟合窗口/V", diode_row)

        self.btn_run = QPushButton("读取文件夹并分析")
        self.btn_run.clicked.connect(self.run_analysis)
        form.addRow(self.btn_run)

        filter_row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("按样品/文件名筛选")
        self.filter_edit.textChanged.connect(self.apply_filter_sort)
        filter_row.addWidget(self.filter_edit)
        form.addRow("筛选", filter_row)

        sort_row = QHBoxLayout()
        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Sample")
        self.sort_desc_check = QCheckBox("降序")
        self.sort_desc_check.setChecked(False)
        self.sort_combo.currentTextChanged.connect(self.apply_filter_sort)
        self.sort_desc_check.stateChanged.connect(self.apply_filter_sort)
        sort_row.addWidget(self.sort_combo)
        sort_row.addWidget(self.sort_desc_check)
        form.addRow("排序指标", sort_row)

        copy_row1 = QHBoxLayout()
        self.btn_copy_raw = QPushButton("复制原始XY")
        self.btn_copy_raw.clicked.connect(self.copy_raw_xy)
        self.btn_copy_processed = QPushButton("复制处理XY")
        self.btn_copy_processed.clicked.connect(self.copy_processed_xy)
        copy_row1.addWidget(self.btn_copy_raw)
        copy_row1.addWidget(self.btn_copy_processed)
        form.addRow(copy_row1)

        copy_row2 = QHBoxLayout()
        self.btn_copy_row = QPushButton("复制当前指标行")
        self.btn_copy_row.clicked.connect(self.copy_current_summary_row)
        self.btn_export = QPushButton("导出Excel和图")
        self.btn_export.clicked.connect(self.export_results)
        copy_row2.addWidget(self.btn_copy_row)
        copy_row2.addWidget(self.btn_export)
        form.addRow(copy_row2)

        box.setLayout(form)
        return box

    def choose_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输入文件夹")
        if folder:
            self.input_dir_edit.setText(folder)
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(str(Path(folder) / "dark_jv_results"))

    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if folder:
            self.output_dir_edit.setText(folder)

    def _parse_metric_voltages(self) -> List[float]:
        text = self.voltages_edit.text().strip()
        if not text:
            return []
        vals = []
        for item in text.split(","):
            item = item.strip()
            if item:
                vals.append(float(item))
        return vals

    def _config(self) -> JVAnalysisConfig:
        return JVAnalysisConfig(
            metric_voltages=self._parse_metric_voltages(),
            rectification_voltage=float(self.rect_voltage_spin.value()),
            rsh_window=float(self.rsh_window_spin.value()),
            diode_fit_min=float(self.diode_min_spin.value()),
            diode_fit_max=float(self.diode_max_spin.value()),
        )

    def run_analysis(self) -> None:
        input_dir = self.input_dir_edit.text().strip()
        if not input_dir:
            QMessageBox.warning(self, "缺少输入目录", "请先选择输入文件夹。")
            return

        try:
            files = find_candidate_files(input_dir, recursive=self.recursive_check.isChecked())
        except Exception as exc:
            QMessageBox.critical(self, "读取目录失败", str(exc))
            return

        self.log_box.clear()
        self.datasets = []
        self.dataset_by_sample = {}
        records = []

        cfg = self._config()

        for f in files:
            try:
                ds = load_jv_file(f)
            except Exception as exc:
                self.log_box.append(f"跳过：{f.name}；原因：{exc}")
                continue

            title = str(ds.metadata.get("title", ""))
            is_jv = bool(ds.metadata.get("is_jv_basic", False)) or "JV" in title
            is_dark = bool(ds.metadata.get("is_dark", False))

            if not is_jv:
                self.log_box.append(f"跳过：{f.name}；不是 JV Basic")
                continue

            if self.dark_only_check.isChecked() and not is_dark:
                self.log_box.append(f"跳过：{f.name}；不是 Light Intensity = 0 的暗态 JV")
                continue

            try:
                rec = analyze_jv_dataset(ds, cfg)
            except Exception as exc:
                self.log_box.append(f"分析失败：{f.name}；原因：{exc}")
                continue

            self.datasets.append(ds)
            self.dataset_by_sample[ds.name] = ds
            records.append(rec)
            self.log_box.append(f"完成：{f.name}")

        if not records:
            QMessageBox.warning(self, "无有效数据", "没有找到可分析的暗态 JV 文件。")
            return

        self.summary_df = pd.DataFrame(records)
        self._update_sort_combo()
        self.apply_filter_sort()
        self.plot_widget.plot_dark_jv(self.datasets, title="Dark JV / All analyzed files")

        self.log_box.append("")
        self.log_box.append(f"共分析 {len(records)} 个文件。")
        self.log_box.append("说明：图中为 |J|，复制原始XY会保留带符号电流。")

    def _update_sort_combo(self) -> None:
        self.sort_combo.blockSignals(True)
        self.sort_combo.clear()
        if self.summary_df is not None:
            cols = compact_metric_columns(self.summary_df.columns)
            for c in cols:
                self.sort_combo.addItem(c)
        self.sort_combo.blockSignals(False)

    def apply_filter_sort(self) -> None:
        if self.summary_df is None:
            return

        df = self.summary_df.copy()
        keyword = self.filter_edit.text().strip().lower()
        if keyword:
            mask = df["Sample"].astype(str).str.lower().str.contains(keyword, na=False)
            if "File" in df.columns:
                mask |= df["File"].astype(str).str.lower().str.contains(keyword, na=False)
            df = df[mask]

        sort_col = self.sort_combo.currentText()
        if sort_col in df.columns:
            ascending = not self.sort_desc_check.isChecked()
            df = df.sort_values(by=sort_col, ascending=ascending, na_position="last")

        self.filtered_df = df
        self._show_file_list(df)
        self._show_table(df)

    def _short_float(self, val) -> str:
        try:
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                return "nan"
            return f"{float(val):.4g}"
        except Exception:
            return str(val)

    def _show_file_list(self, df: pd.DataFrame) -> None:
        self.file_list.clear()
        for _, row in df.iterrows():
            sample = str(row.get("Sample", ""))
            pieces = [sample]
            for col in ["Jrev(-0.5V)", "RR(0.5V)", "Rsh0", "Jmin"]:
                if col in row:
                    pieces.append(f"{col}={self._short_float(row[col])}")
            item = QListWidgetItem(" | ".join(pieces))
            item.setData(Qt.UserRole, sample)
            self.file_list.addItem(item)

    def _show_table(self, df: pd.DataFrame) -> None:
        cols = compact_metric_columns(df.columns)
        shown = df[cols]

        self.table.clear()
        self.table.setRowCount(len(shown))
        self.table.setColumnCount(len(shown.columns))
        self.table.setHorizontalHeaderLabels(list(shown.columns))

        for r in range(len(shown)):
            for c, col in enumerate(shown.columns):
                val = shown.iloc[r, c]
                if isinstance(val, float):
                    text = f"{val:.6g}"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, str(shown.iloc[r]["Sample"]) if "Sample" in shown.columns else "")
                self.table.setItem(r, c, item)

        self.table.resizeColumnsToContents()

    def get_selected_sample(self) -> Optional[str]:
        items = self.file_list.selectedItems()
        if items:
            return items[0].data(Qt.UserRole)

        selected = self.table.selectedItems()
        if selected:
            row = selected[0].row()
            sample_item = self.table.item(row, 0)
            if sample_item:
                return sample_item.text()
        return None

    def get_selected_dataset(self) -> Optional[JVDataset]:
        sample = self.get_selected_sample()
        if not sample:
            return None
        return self.dataset_by_sample.get(sample)

    def on_file_selected(self) -> None:
        ds = self.get_selected_dataset()
        if ds is not None:
            self.plot_widget.plot_dark_jv([ds], title=ds.name)

    def on_table_selected(self) -> None:
        ds = self.get_selected_dataset()
        if ds is not None:
            self.plot_widget.plot_dark_jv([ds], title=ds.name)

    def copy_to_clipboard(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self.log_box.append("已复制到剪贴板。")

    def copy_raw_xy(self) -> None:
        ds = self.get_selected_dataset()
        if ds is None:
            QMessageBox.warning(self, "未选择文件", "请先在文件列表或表格中选择一个文件。")
            return

        lines = ["Voltage(V)\tCurrent(mA/cm2)"]
        for v, j in zip(ds.voltage, ds.current):
            lines.append(f"{v:.10g}\t{j:.10g}")
        self.copy_to_clipboard("\n".join(lines))

    def copy_processed_xy(self) -> None:
        ds = self.get_selected_dataset()
        if ds is None:
            QMessageBox.warning(self, "未选择文件", "请先在文件列表或表格中选择一个文件。")
            return

        lines = ["Voltage(V)\tAbsCurrent(mA/cm2)\tlog10AbsCurrent"]
        for v, j in zip(ds.voltage, ds.current):
            aj = abs(j)
            logj = np.log10(aj) if aj > 0 else float("nan")
            lines.append(f"{v:.10g}\t{aj:.10g}\t{logj:.10g}")
        self.copy_to_clipboard("\n".join(lines))

    def copy_current_summary_row(self) -> None:
        sample = self.get_selected_sample()
        if not sample or self.summary_df is None:
            QMessageBox.warning(self, "未选择文件", "请先选择一个文件。")
            return

        df = self.summary_df[self.summary_df["Sample"].astype(str) == str(sample)]
        if df.empty:
            return

        cols = compact_metric_columns(df.columns)
        row = df.iloc[0][cols]
        text = "\t".join(cols) + "\n" + "\t".join(str(row[c]) for c in cols)
        self.copy_to_clipboard(text)

    def export_results(self) -> None:
        if self.summary_df is None or not self.datasets:
            QMessageBox.warning(self, "无结果", "请先完成分析。")
            return

        output_dir_text = self.output_dir_edit.text().strip()
        if output_dir_text:
            output_dir = Path(output_dir_text)
        else:
            input_dir = Path(self.input_dir_edit.text().strip())
            output_dir = input_dir / "dark_jv_results"

        output_dir.mkdir(parents=True, exist_ok=True)

        excel_path = output_dir / "dark_jv_summary.xlsx"
        plot_path = output_dir / "dark_jv_overlay.png"

        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                key_cols = compact_metric_columns(self.summary_df.columns)
                self.summary_df[key_cols].to_excel(writer, sheet_name="key_metrics", index=False)
                self.summary_df.to_excel(writer, sheet_name="all_metrics", index=False)

                raw_records = []
                for ds in self.datasets:
                    for v, j in zip(ds.voltage, ds.current):
                        aj = abs(j)
                        raw_records.append({
                            "Sample": ds.name,
                            "Voltage_V": float(v),
                            "Current_mA_cm2": float(j),
                            "AbsCurrent_mA_cm2": float(aj),
                            "log10AbsCurrent": float(np.log10(aj)) if aj > 0 else float("nan"),
                        })
                pd.DataFrame(raw_records).to_excel(writer, sheet_name="raw_long", index=False)

            self.plot_widget.save_dark_jv_plot(self.datasets, str(plot_path))
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        QMessageBox.information(
            self,
            "导出完成",
            f"已导出：\\n{excel_path}\\n{plot_path}",
        )
