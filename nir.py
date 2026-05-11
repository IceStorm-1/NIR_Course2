import os
import re
import shutil
import tempfile
import tkinter as tk
from math import pow
from struct import unpack
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from mpl_toolkits.axes_grid1 import AxesGrid

try:
    import cv2
except ImportError:
    cv2 = None

import yt
from yt.units import Msun, kpc, Myr
from yt.utilities.logger import disable_stream_logging

# Constants from original scripts
CONST_EH = 1.3333333

disable_stream_logging()


class PlotterBase(ttk.Frame):
    def __init__(self, parent, title, input_default, output_default,
                 x_default, y_default, z_default,
                 start_default, end_default):
        super().__init__(parent, padding=10)
        self.title = title

        self.input_folder = tk.StringVar(value=input_default)
        self.output_folder = tk.StringVar(value=output_default)
        self.x_min = tk.DoubleVar(value=x_default[0])
        self.x_max = tk.DoubleVar(value=x_default[1])
        self.y_min = tk.DoubleVar(value=y_default[0])
        self.y_max = tk.DoubleVar(value=y_default[1])
        self.z_min = tk.DoubleVar(value=z_default[0])
        self.z_max = tk.DoubleVar(value=z_default[1])
        self.start_idx = tk.IntVar(value=start_default)
        self.end_idx = tk.IntVar(value=end_default)
        self.step = tk.IntVar(value=1)

        self.progress_var = tk.DoubleVar(value=0)
        self.status_var = tk.StringVar(value="Готово")
        self.action_buttons = []

        self.build_common_ui()
        self.build_extra_ui()

    def build_common_ui(self):
        self.columnconfigure(1, weight=1)

        ttk.Label(self, text=f"{self.title}", font=("Arial", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(self, text="Входная папка:").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(self, textvariable=self.input_folder, width=60).grid(row=1, column=1, sticky="ew", padx=5)
        btn = ttk.Button(self, text="Обзор...", command=self.browse_input)
        btn.grid(row=1, column=2)
        self.action_buttons.append(btn)

        ttk.Label(self, text="Выходная папка:").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Entry(self, textvariable=self.output_folder, width=60).grid(row=2, column=1, sticky="ew", padx=5)
        btn = ttk.Button(self, text="Обзор...", command=self.browse_output)
        btn.grid(row=2, column=2)
        self.action_buttons.append(btn)

        ttk.Separator(self, orient="horizontal").grid(row=3, column=0, columnspan=3, sticky="ew", pady=10)

        range_frame = ttk.LabelFrame(self, text="Пространственный диапазон", padding=8)
        range_frame.grid(row=4, column=0, columnspan=3, sticky="ew", pady=5)

        labels = [
            ("X мин:", self.x_min, 0, 0), ("X макс:", self.x_max, 0, 2),
            ("Y мин:", self.y_min, 1, 0), ("Y макс:", self.y_max, 1, 2),
            ("Z мин:", self.z_min, 2, 0), ("Z макс:", self.z_max, 2, 2),
        ]
        for text, var, row, col in labels:
            ttk.Label(range_frame, text=text).grid(row=row, column=col, sticky="w", padx=5, pady=3)
            ttk.Entry(range_frame, textvariable=var, width=12).grid(row=row, column=col + 1, sticky="w")

        index_frame = ttk.LabelFrame(self, text="Диапазон индексов файлов", padding=8)
        index_frame.grid(row=5, column=0, columnspan=3, sticky="ew", pady=10)

        index_items = [
            ("Начало:", self.start_idx, 0),
            ("Конец:", self.end_idx, 2),
            ("Шаг:", self.step, 4),
        ]
        for text, var, col in index_items:
            ttk.Label(index_frame, text=text).grid(row=0, column=col, sticky="w", padx=5)
            ttk.Entry(index_frame, textvariable=var, width=12).grid(row=0, column=col + 1, sticky="w")

        self.extra_row_start = 6

    def build_extra_ui(self):
        pass

    def add_footer(self, row_index):
        ttk.Progressbar(self, variable=self.progress_var, maximum=100).grid(
            row=row_index, column=0, columnspan=3, sticky="ew", pady=10
        )
        ttk.Label(self, textvariable=self.status_var).grid(row=row_index + 1, column=0, columnspan=3, pady=5)

        button_frame = ttk.Frame(self)
        button_frame.grid(row=row_index + 2, column=0, columnspan=3, pady=10)

        start_btn = ttk.Button(button_frame, text="Запустить обработку", command=self.start_processing)
        start_btn.pack(side=tk.LEFT, padx=5)
        self.action_buttons.append(start_btn)

        reset_btn = ttk.Button(button_frame, text="Сбросить прогресс", command=self.reset_status)
        reset_btn.pack(side=tk.LEFT, padx=5)
        self.action_buttons.append(reset_btn)

    def browse_input(self):
        folder = filedialog.askdirectory(title="Выберите входную папку")
        if folder:
            self.input_folder.set(folder)

    def browse_output(self):
        folder = filedialog.askdirectory(title="Выберите выходную папку")
        if folder:
            self.output_folder.set(folder)

    def reset_status(self):
        self.progress_var.set(0)
        self.status_var.set("Готово")

    def update_progress(self, current, total):
        progress = (current / total) * 100 if total else 0
        self.progress_var.set(progress)
        self.status_var.set(f"Обработка файла {current} из {total}")
        self.update_idletasks()

    def set_buttons_enabled(self, enabled: bool):
        state = tk.NORMAL if enabled else tk.DISABLED
        for btn in self.action_buttons:
            btn.config(state=state)
        self.update_idletasks()

    def validate_common_inputs(self):
        if not os.path.exists(self.input_folder.get()):
            messagebox.showerror("Ошибка", "Входная папка не существует!")
            return False

        output_path = self.output_folder.get().strip()
        if not output_path:
            messagebox.showerror("Ошибка", "Выходная папка не указана!")
            return False

        if not os.path.exists(output_path):
            try:
                os.makedirs(output_path)
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось создать выходную папку: {e}")
                return False

        if self.x_min.get() >= self.x_max.get() or self.y_min.get() >= self.y_max.get() or self.z_min.get() >= self.z_max.get():
            messagebox.showerror("Ошибка", "Некорректные пространственные диапазоны! Минимум должен быть меньше максимума.")
            return False

        if self.start_idx.get() > self.end_idx.get():
            messagebox.showerror("Ошибка", "Начальный индекс должен быть меньше или равен конечному!")
            return False

        if self.step.get() <= 0:
            messagebox.showerror("Ошибка", "Шаг должен быть больше 0!")
            return False

        return True

    def start_processing(self):
        if not self.validate_common_inputs():
            return

        self.set_buttons_enabled(False)
        try:
            processed = self.process_files()
            messagebox.showinfo("Успех", f"Обработка завершена! Сохранено файлов: {processed}.")
            self.status_var.set("Готово")
            self.progress_var.set(0)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.status_var.set(f"Ошибка: {e}")
        finally:
            self.set_buttons_enabled(True)

    def process_files(self):
        raise NotImplementedError


class GasPlotterFrame(PlotterBase):
    def __init__(self, parent):
        super().__init__(
            parent,
            title="Построение газа",
            input_default="F:/RASCHET/bin/",
            output_default="Gas_png/",
            x_default=(-3.0, 3.0),
            y_default=(-3.0, 3.0),
            z_default=(-3.0, 3.0),
            start_default=0,
            end_default=600,
        )

    def build_extra_ui(self):
        plot_frame = ttk.LabelFrame(self, text="Настройки графика газа", padding=8)
        plot_frame.grid(row=self.extra_row_start, column=0, columnspan=3, sticky="ew", pady=5)

        self.width_kpc = tk.DoubleVar(value=54.0)
        self.density_min = tk.DoubleVar(value=1e-1)
        self.density_max = tk.DoubleVar(value=1e2)
        self.cmap = tk.StringVar(value="STD GAMMA-II")

        ttk.Label(plot_frame, text="Ширина (кпк):").grid(row=0, column=0, sticky="w", padx=5, pady=3)
        ttk.Entry(plot_frame, textvariable=self.width_kpc, width=12).grid(row=0, column=1, sticky="w")
        ttk.Label(plot_frame, text="Мин. плотность:").grid(row=0, column=2, sticky="w", padx=5)
        ttk.Entry(plot_frame, textvariable=self.density_min, width=12).grid(row=0, column=3, sticky="w")
        ttk.Label(plot_frame, text="Макс. плотность:").grid(row=0, column=4, sticky="w", padx=5)
        ttk.Entry(plot_frame, textvariable=self.density_max, width=12).grid(row=0, column=5, sticky="w")
        ttk.Label(plot_frame, text="Цветовая карта:").grid(row=1, column=0, sticky="w", padx=5, pady=3)
        ttk.Entry(plot_frame, textvariable=self.cmap, width=20).grid(row=1, column=1, sticky="w")

        self.add_footer(self.extra_row_start + 1)

    def process_files(self):
        input_folder = self.input_folder.get()
        output_folder = self.output_folder.get()

        x_min, x_max = self.x_min.get(), self.x_max.get()
        y_min, y_max = self.y_min.get(), self.y_max.get()
        z_min, z_max = self.z_min.get(), self.z_max.get()

        total_files = ((self.end_idx.get() - self.start_idx.get()) // self.step.get()) + 1
        processed = 0
        current_file = 0

        for idx in range(self.start_idx.get(), self.end_idx.get() + 1, self.step.get()):
            current_file += 1
            self.update_progress(current_file, total_files)

            file_path = os.path.join(input_folder, f"G_{idx:5d}.bin")
            if not os.path.exists(file_path):
                self.status_var.set(f"Предупреждение: файл не найден, пропуск: {file_path}")
                self.update_idletasks()
                continue

            try:
                with open(file_path, "rb") as f:
                    (n_body,) = unpack("<i", f.read(4))
                    (t,) = unpack("<d", f.read(8))

                    x, y, z = [], [], []
                    rho, m, h = [], [], []

                    for _ in range(n_body):
                        data = unpack("<dddddddddid", f.read(84))
                        xc, yc, zc, rhoc, vxc, vyc, vzc, ec, m_p, ind_sph, _tail = data

                        if x_min <= xc <= x_max and y_min <= yc <= y_max and z_min <= zc <= z_max and ind_sph <= 1:
                            x.append(xc)
                            y.append(yc)
                            z.append(zc)
                            rho.append(rhoc)
                            m.append(m_p)
                            h.append(CONST_EH * pow(m_p / rhoc, 1.0 / 3.0))

                if not x:
                    self.status_var.set(f"Нет газовых частиц в диапазоне для файла {idx}, пропуск...")
                    continue

                data = {
                    "particle_position_x": x,
                    "particle_position_y": y,
                    "particle_position_z": z,
                    "particle_mass": m,
                    "density": rho,
                    "smoothing_length": h,
                }
                bbox = np.array([[x_min, x_max], [y_min, y_max], [z_min, z_max]])
                ds = yt.load_particles(
                    data,
                    length_unit=9.0 * kpc,
                    mass_unit=3.72e10 * Msun,
                    velocity_unit=133.7,
                    time_unit=63.2 * Myr,
                    bbox=bbox,
                    sim_time=t,
                )
                ds.add_sph_fields()

                fig = plt.figure()
                grid = AxesGrid(
                    fig,
                    (0.075, 0.075, 1.5, 1.5),
                    nrows_ncols=(1, 3),
                    axes_pad=1.0,
                    label_mode="all",
                    share_all=False,
                    cbar_location="right",
                    cbar_mode="single",
                    cbar_size="5%",
                    cbar_pad="3.0%",
                )

                for i, proj_axis in enumerate(["z", "y", "x"]):
                    p = yt.ProjectionPlot(ds, proj_axis, ("io", "density"))
                    if i == 1:
                        p.swap_axes()
                    if i == 0:
                        p.annotate_timestamp(time_format='t = {time:.3f} {units}')
                    p.set_width(self.width_kpc.get() * kpc)
                    p.set_cmap(field=("io", "density"), cmap=self.cmap.get())
                    p.set_log(("io", "density"), linthresh=(self.density_min.get(), "Msun/pc**2"))
                    p.set_unit(("io", "density"), "Msun/pc**2")
                    p.set_zlim(("io", "density"), self.density_min.get(), self.density_max.get())

                    plot = p.plots[("io", "density")]
                    plot.figure = fig
                    plot.axes = grid[i].axes
                    plot.cax = grid.cbar_axes[i]
                    p._setup_plots()

                output_file = os.path.join(output_folder, f"G_{idx:05d}.png")
                plt.savefig(output_file, bbox_inches="tight")
                plt.close("all")
                processed += 1
            except Exception as e:
                self.status_var.set(f"Ошибка обработки газового файла {idx}: {e}")
                plt.close("all")
                self.update_idletasks()

        return processed


class StarsPlotterFrame(PlotterBase):
    def __init__(self, parent):
        super().__init__(
            parent,
            title="Построение звёзд",
            input_default="bin/",
            output_default="Stars_png/",
            x_default=(-6.0, 6.0),
            y_default=(-6.0, 6.0),
            z_default=(-6.0, 6.0),
            start_default=0,
            end_default=300,
        )

    def build_extra_ui(self):
        plot_frame = ttk.LabelFrame(self, text="Настройки графика звёзд", padding=8)
        plot_frame.grid(row=self.extra_row_start, column=0, columnspan=3, sticky="ew", pady=5)

        self.width_kpc = tk.DoubleVar(value=45.0)
        self.density_min = tk.DoubleVar(value=1)
        self.density_max = tk.DoubleVar(value=1e4)
        self.cmap = tk.StringVar(value="RED-PURPLE")

        ttk.Label(plot_frame, text="Ширина (кпк):").grid(row=0, column=0, sticky="w", padx=5, pady=3)
        ttk.Entry(plot_frame, textvariable=self.width_kpc, width=12).grid(row=0, column=1, sticky="w")
        ttk.Label(plot_frame, text="Мин. плотность:").grid(row=0, column=2, sticky="w", padx=5)
        ttk.Entry(plot_frame, textvariable=self.density_min, width=12).grid(row=0, column=3, sticky="w")
        ttk.Label(plot_frame, text="Макс. плотность:").grid(row=0, column=4, sticky="w", padx=5)
        ttk.Entry(plot_frame, textvariable=self.density_max, width=12).grid(row=0, column=5, sticky="w")
        ttk.Label(plot_frame, text="Цветовая карта:").grid(row=1, column=0, sticky="w", padx=5, pady=3)
        cmap_combo = ttk.Combobox(plot_frame, textvariable=self.cmap, width=18)
        cmap_combo["values"] = ("RED-PURPLE", "viridis", "plasma", "inferno", "magma", "hot", "cool", "Blues")
        cmap_combo.grid(row=1, column=1, sticky="w")

        self.add_footer(self.extra_row_start + 1)

    def process_files(self):
        input_folder = self.input_folder.get()
        output_folder = self.output_folder.get()

        x_min, x_max = self.x_min.get(), self.x_max.get()
        y_min, y_max = self.y_min.get(), self.y_max.get()
        z_min, z_max = self.z_min.get(), self.z_max.get()

        total_files = ((self.end_idx.get() - self.start_idx.get()) // self.step.get()) + 1
        processed = 0
        current_file = 0

        for idx in range(self.start_idx.get(), self.end_idx.get() + 1, self.step.get()):
            current_file += 1
            self.update_progress(current_file, total_files)

            file_path = os.path.join(input_folder, f"S_{idx:5d}.bin")
            if not os.path.exists(file_path):
                self.status_var.set(f"Предупреждение: файл не найден, пропуск: {file_path}")
                self.update_idletasks()
                continue

            try:
                with open(file_path, "rb") as f:
                    (n_body,) = unpack("<i", f.read(4))
                    (t,) = unpack("<d", f.read(8))

                    x, y, z, m = [], [], [], []
                    for _ in range(n_body):
                        xc, yc, zc, vxc, vyc, vzc, m_p = unpack("<ddddddd", f.read(56))
                        if x_min <= xc <= x_max and y_min <= yc <= y_max and z_min <= zc <= z_max:
                            x.append(xc)
                            y.append(yc)
                            z.append(zc)
                            m.append(m_p)

                if not x:
                    self.status_var.set(f"Нет звёздных частиц в диапазоне для файла {idx}, пропуск...")
                    continue

                data = {
                    "particle_position_x": x,
                    "particle_position_y": y,
                    "particle_position_z": z,
                    "particle_mass": m,
                }
                bbox = np.array([[x_min, x_max], [y_min, y_max], [z_min, z_max]])
                ds = yt.load_particles(
                    data,
                    length_unit=9.0 * kpc,
                    mass_unit=3.72e10 * Msun,
                    velocity_unit=133.7,
                    time_unit=63.2 * Myr,
                    bbox=bbox,
                    sim_time=t,
                )
                ds.add_sph_fields()

                fig = plt.figure()
                grid = AxesGrid(
                    fig,
                    (0.075, 0.075, 1.5, 1.5),
                    nrows_ncols=(1, 3),
                    axes_pad=1.0,
                    label_mode="all",
                    share_all=False,
                    cbar_location="right",
                    cbar_mode="single",
                    cbar_size="5%",
                    cbar_pad="3.0%",
                )

                for i, proj_axis in enumerate(["z", "y", "x"]):
                    p = yt.ProjectionPlot(ds, proj_axis, ("io", "density"))
                    if i == 1:
                        p.swap_axes()
                    if i == 0:
                        p.annotate_timestamp(time_format='t = {time:.3f} {units}')
                    p.set_width(self.width_kpc.get() * kpc)
                    p.set_cmap(field=("io", "density"), cmap=self.cmap.get())
                    p.set_log(("io", "density"), linthresh=(1e1, "Msun/pc**2"))
                    p.set_unit(("io", "density"), "Msun/pc**2")
                    p.set_zlim(("io", "density"), self.density_min.get(), self.density_max.get())

                    plot = p.plots[("io", "density")]
                    plot.figure = fig
                    plot.axes = grid[i].axes
                    plot.cax = grid.cbar_axes[i]
                    p._setup_plots()

                output_file = os.path.join(output_folder, f"S_{idx:05d}.png")
                plt.savefig(output_file, bbox_inches="tight")
                plt.close("all")
                processed += 1
            except Exception as e:
                self.status_var.set(f"Ошибка обработки звёздного файла {idx}: {e}")
                plt.close("all")
                self.update_idletasks()

        return processed


class AviConverterFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=10)

        self.input_folder = tk.StringVar(value="")
        self.output_file = tk.StringVar(value="вывод.avi")
        self.fps = tk.IntVar(value=10)
        self.codec = tk.StringVar(value="MJPG")
        self.start_index = tk.IntVar(value=0)
        self.end_index = tk.IntVar(value=600)
        self.step = tk.IntVar(value=1)
        self.file_pattern = tk.StringVar(value="gas")
        self.prefix = tk.StringVar(value="G")
        self.suffix = tk.StringVar(value=".png")
        self.normalize_files = tk.BooleanVar(value=True)
        self.progress_var = tk.DoubleVar(value=0)
        self.status_var = tk.StringVar(value="Готово")
        self.stats_text = tk.StringVar(value="Исходных файлов: 0 | Нормализовано: 0 | В диапазоне: 0 | Разрешение: -")

        self.temp_dir = None
        self.is_processing = False

        self.build_ui()
        self.update_examples()

    def build_ui(self):
        self.columnconfigure(1, weight=1)
        ttk.Label(self, text="Конвертер PNG → AVI", font=("Arial", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(self, text="Входная папка (PNG-файлы):").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(self, textvariable=self.input_folder, width=70).grid(row=1, column=1, sticky="ew", padx=5)
        ttk.Button(self, text="Обзор...", command=self.browse_input).grid(row=1, column=2)

        ttk.Label(self, text="Выходной AVI-файл:").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Entry(self, textvariable=self.output_file, width=70).grid(row=2, column=1, sticky="ew", padx=5)
        ttk.Button(self, text="Сохранить как...", command=self.browse_output).grid(row=2, column=2)

        preset_frame = ttk.LabelFrame(self, text="Шаблон имён файлов", padding=8)
        preset_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Label(preset_frame, text="Шаблон:").grid(row=0, column=0, sticky="w", padx=5)
        preset_combo = ttk.Combobox(preset_frame, textvariable=self.file_pattern, width=12, values=("gas", "stars", "custom"))
        preset_combo.grid(row=0, column=1, sticky="w")
        preset_combo.bind("<<ComboboxSelected>>", self.on_preset_change)
        ttk.Button(preset_frame, text="Сканировать и определить", command=self.scan_folder).grid(row=0, column=2, padx=5)
        ttk.Button(preset_frame, text="Применить шаблон", command=self.apply_preset).grid(row=0, column=3, padx=5)

        name_frame = ttk.LabelFrame(self, text="Шаблон нормализованных файлов", padding=8)
        name_frame.grid(row=4, column=0, columnspan=3, sticky="ew", pady=5)
        ttk.Label(name_frame, text="Префикс:").grid(row=0, column=0, sticky="w", padx=5)
        ttk.Entry(name_frame, textvariable=self.prefix, width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(name_frame, text="Суффикс:").grid(row=0, column=2, sticky="w", padx=5)
        ttk.Entry(name_frame, textvariable=self.suffix, width=10).grid(row=0, column=3, sticky="w")
        ttk.Label(name_frame, text="Пример:").grid(row=0, column=4, sticky="w", padx=5)
        self.example_label = ttk.Label(name_frame, text="", foreground="blue")
        self.example_label.grid(row=0, column=5, sticky="w")

        norm_frame = ttk.LabelFrame(self, text="Нормализация", padding=8)
        norm_frame.grid(row=5, column=0, columnspan=3, sticky="ew", pady=5)
        ttk.Checkbutton(
            norm_frame,
            text="Автоматически нормализовать имена файлов (убрать пробелы)",
            variable=self.normalize_files,
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            norm_frame,
            text="Пример: 'G   0.png' → 'G0.png', 'S 100.png' → 'S100.png'",
            foreground="blue",
        ).grid(row=1, column=0, sticky="w", pady=3)

        index_frame = ttk.LabelFrame(self, text="Диапазон индексов", padding=8)
        index_frame.grid(row=6, column=0, columnspan=3, sticky="ew", pady=10)
        for text, var, col in [
            ("Start:", self.start_index, 0),
            ("Конец:", self.end_index, 2),
            ("Шаг:", self.step, 4),
        ]:
            ttk.Label(index_frame, text=text).grid(row=0, column=col, sticky="w", padx=5)
            ttk.Entry(index_frame, textvariable=var, width=10).grid(row=0, column=col + 1, sticky="w")

        tools_frame = ttk.LabelFrame(self, text="Диагностические инструменты", padding=8)
        tools_frame.grid(row=7, column=0, columnspan=3, sticky="ew", pady=5)
        ttk.Button(tools_frame, text="Проверить файлы", command=self.diagnostic_check).grid(row=0, column=0, padx=5, pady=4)
        ttk.Button(tools_frame, text="Нормализовать файлы", command=self.normalize_files_now).grid(row=0, column=1, padx=5, pady=4)
        ttk.Button(tools_frame, text="Предпросмотр первого", command=self.preview_image).grid(row=1, column=0, padx=5, pady=4)
        ttk.Button(tools_frame, text="Показать все файлы", command=self.list_all_files).grid(row=1, column=1, padx=5, pady=4)

        log_frame = ttk.LabelFrame(self, text="Диагностическая информация", padding=8)
        log_frame.grid(row=8, column=0, columnspan=3, sticky="nsew", pady=5)
        self.rowconfigure(8, weight=1)
        text_frame = ttk.Frame(log_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        self.diagnostic_text_widget = tk.Text(text_frame, height=10, width=100, wrap=tk.WORD)
        self.diagnostic_text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.diagnostic_text_widget.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.diagnostic_text_widget.config(yscrollcommand=scrollbar.set)
        ttk.Button(log_frame, text="Очистить лог", command=self.clear_diagnostic).pack(pady=5)

        video_frame = ttk.LabelFrame(self, text="Настройки видео", padding=8)
        video_frame.grid(row=9, column=0, columnspan=3, sticky="ew", pady=5)
        ttk.Label(video_frame, text="FPS:").grid(row=0, column=0, sticky="w", padx=5)
        ttk.Spinbox(video_frame, from_=1, to=60, textvariable=self.fps, width=10).grid(row=0, column=1, sticky="w")
        ttk.Label(video_frame, text="Кодек:").grid(row=0, column=2, sticky="w", padx=5)
        ttk.Combobox(video_frame, textvariable=self.codec, width=10, values=("MJPG", "XVID", "DIVX", "H264", "mp4v")).grid(row=0, column=3, sticky="w")

        ttk.Progressbar(self, variable=self.progress_var, maximum=100).grid(row=10, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Label(self, textvariable=self.status_var, foreground="green").grid(row=11, column=0, columnspan=3, pady=3)
        ttk.Label(self, textvariable=self.stats_text, font=("Arial", 9, "bold")).grid(row=12, column=0, columnspan=3, pady=5)

        button_frame = ttk.Frame(self)
        button_frame.grid(row=13, column=0, columnspan=3, pady=10)
        self.start_button = tk.Button(button_frame, text="СОЗДАТЬ ВИДЕО", command=self.create_video, bg="green", fg="white", width=24, height=2)
        self.start_button.pack(side=tk.LEFT, padx=10)
        self.cancel_button = tk.Button(button_frame, text="ОТМЕНА", command=self.cancel_processing, bg="red", fg="white", width=14, height=2)
        self.cancel_button.pack(side=tk.LEFT, padx=10)
        ttk.Button(button_frame, text="Удалить временные файлы", command=self.cleanup_temp_dir).pack(side=tk.LEFT, padx=10)

        self.prefix.trace_add("write", lambda *_: self.update_examples())
        self.suffix.trace_add("write", lambda *_: self.update_examples())

    def update_examples(self):
        self.example_label.config(text=f"{self.prefix.get()}0{self.suffix.get()}")

    def log_diagnostic(self, message, is_error=False):
        self.diagnostic_text_widget.insert(tk.END, message + "\n")
        if is_error:
            start = self.diagnostic_text_widget.index("end-2l")
            end = self.diagnostic_text_widget.index("end-1l")
            self.diagnostic_text_widget.tag_add("error", start, end)
            self.diagnostic_text_widget.tag_config("error", foreground="red")
        self.diagnostic_text_widget.see(tk.END)
        self.update_idletasks()

    def clear_diagnostic(self):
        self.diagnostic_text_widget.delete("1.0", tk.END)

    def browse_input(self):
        folder = filedialog.askdirectory(title="Выберите папку с PNG-файлами")
        if folder:
            self.input_folder.set(folder)
            self.cleanup_temp_dir()
            self.clear_diagnostic()
            self.log_diagnostic(f"Выбрана папка: {folder}")
            self.update_stats()

    def browse_output(self):
        file = filedialog.asksaveasfilename(
            title="Сохранить AVI-файл как",
            defaultextension=".avi",
            filetypes=[("AVI-файлы", "*.avi"), ("Все файлы", "*.*")],
        )
        if file:
            self.output_file.set(file)
            self.log_diagnostic(f"Выходной файл: {file}")

    def normalize_filename(self, filename):
        return filename.replace(" ", "")

    def cleanup_temp_dir(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir)
            except Exception:
                pass
        self.temp_dir = None

    def create_temp_normalized_files(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            return None

        self.cleanup_temp_dir()
        self.temp_dir = tempfile.mkdtemp(prefix="normalized_png_")
        self.log_diagnostic(f"Создана временная папка: {self.temp_dir}")

        png_files = [f for f in os.listdir(self.input_folder.get()) if f.lower().endswith(".png")]
        normalized_count = 0
        for filename in png_files:
            normalized_name = self.normalize_filename(filename)
            if normalized_name.startswith(self.prefix.get()) and normalized_name.endswith(self.suffix.get()):
                shutil.copy2(
                    os.path.join(self.input_folder.get(), filename),
                    os.path.join(self.temp_dir, normalized_name),
                )
                normalized_count += 1
                self.log_diagnostic(f"  {filename} → {normalized_name}")

        self.log_diagnostic(f"✓ Нормализовано файлов: {normalized_count}")
        return self.temp_dir

    def normalize_files_now(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            messagebox.showerror("Ошибка", "Сначала выберите входную папку!")
            return
        self.clear_diagnostic()
        self.log_diagnostic("=" * 60)
        self.log_diagnostic("РУЧНАЯ НОРМАЛИЗАЦИЯ ФАЙЛОВ")
        self.log_diagnostic("=" * 60)
        temp_dir = self.create_temp_normalized_files()
        if temp_dir:
            self.log_diagnostic("✓ Нормализация завершена!")
            self.update_stats()
        else:
            self.log_diagnostic("Нет файлов для нормализации", is_error=True)

    def on_preset_change(self, event=None):
        if self.file_pattern.get() == "gas":
            self.prefix.set("G")
            self.suffix.set(".png")
            self.start_index.set(0)
            self.end_index.set(600)
            self.log_diagnostic("✓ Выбран шаблон газа")
        elif self.file_pattern.get() == "stars":
            self.prefix.set("S")
            self.suffix.set(".png")
            self.start_index.set(0)
            self.end_index.set(300)
            self.log_diagnostic("✓ Выбран шаблон звёзд")

    def apply_preset(self):
        self.on_preset_change()
        self.update_examples()
        self.update_stats()
        self.log_diagnostic(f"✓ Шаблон '{self.file_pattern.get()}' применён")

    def scan_folder(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            messagebox.showerror("Ошибка", "Сначала выберите входную папку!")
            return

        self.clear_diagnostic()
        self.log_diagnostic(f"Сканирование папки: {self.input_folder.get()}")
        png_files = [f for f in os.listdir(self.input_folder.get()) if f.lower().endswith(".png")]
        self.log_diagnostic(f"Найдено PNG-файлов: {len(png_files)}")

        if not png_files:
            self.log_diagnostic("PNG-файлы не найдены!", is_error=True)
            messagebox.showinfo("Информация", "В папке не найдено PNG-файлов!")
            return

        gas_pattern = re.compile(r'^G\s+\d+\.png$')
        stars_pattern = re.compile(r'^S\s+\d+\.png$')
        gas_count = sum(1 for f in png_files if gas_pattern.match(f))
        stars_count = sum(1 for f in png_files if stars_pattern.match(f))
        other_count = len(png_files) - gas_count - stars_count

        self.log_diagnostic(f"Шаблон газа: {gas_count} файлов")
        self.log_diagnostic(f"Шаблон звёзд: {stars_count} файлов")
        self.log_diagnostic(f"Другие шаблоны: {other_count} файлов")

        if gas_count > stars_count and gas_count > 0:
            self.file_pattern.set("gas")
            self.on_preset_change()
            messagebox.showinfo("Результат определения", f"Обнаружен шаблон ГАЗ с количеством файлов: {gas_count}")
        elif stars_count > gas_count and stars_count > 0:
            self.file_pattern.set("stars")
            self.on_preset_change()
            messagebox.showinfo("Результат определения", f"Обнаружен шаблон ЗВЁЗД с количеством файлов: {stars_count}")
        else:
            messagebox.showinfo("Результат определения", "Не удалось автоматически определить шаблон. Задайте его вручную.")

        self.update_stats()

    def get_working_directory(self):
        if self.normalize_files.get():
            if not self.temp_dir or not os.path.exists(self.temp_dir):
                self.create_temp_normalized_files()
            return self.temp_dir
        return self.input_folder.get()

    def find_matching_files(self):
        work_dir = self.get_working_directory()
        if not work_dir or not os.path.exists(work_dir):
            return []
        pattern = re.compile(r'^' + re.escape(self.prefix.get()) + r'\d+' + re.escape(self.suffix.get()) + r'$')
        files = [os.path.join(work_dir, f) for f in os.listdir(work_dir) if pattern.match(f)]
        files.sort(key=lambda p: int(re.search(r'\d+', os.path.basename(p)).group()))
        return files

    def update_stats(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            return
        try:
            original_files = [f for f in os.listdir(self.input_folder.get()) if f.lower().endswith('.png')]
            normalized_count = 0
            if self.temp_dir and os.path.exists(self.temp_dir):
                normalized_count = len([f for f in os.listdir(self.temp_dir) if f.lower().endswith('.png')])
            matching_files = self.find_matching_files()
            indices = []
            for filepath in matching_files:
                match = re.search(r'\d+', os.path.basename(filepath))
                if match:
                    indices.append(int(match.group()))
            expected = set(range(self.start_index.get(), self.end_index.get() + 1, self.step.get()))
            actual = set(indices)
            in_range = expected.intersection(actual)
            resolution = "-"
            if matching_files:
                img = Image.open(matching_files[0])
                resolution = f"{img.size[0]}x{img.size[1]}"
            self.stats_text.set(
                f"Исходных файлов: {len(original_files)} | Нормализовано: {normalized_count} | "
                f"В диапазоне {self.start_index.get()}-{self.end_index.get()}: {len(in_range)} | Разрешение: {resolution}"
            )
        except Exception as e:
            self.stats_text.set(f"Ошибка статистики: {e}")

    def diagnostic_check(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            messagebox.showerror("Ошибка", "Сначала выберите входную папку!")
            return
        self.clear_diagnostic()
        self.log_diagnostic("=" * 60)
        self.log_diagnostic("ДИАГНОСТИЧЕСКАЯ ПРОВЕРКА")
        self.log_diagnostic("=" * 60)
        folder = self.input_folder.get()
        self.log_diagnostic(f"Папка: {folder}")
        self.log_diagnostic(f"Существует: {os.path.exists(folder)}")
        png_files = [f for f in os.listdir(folder) if f.lower().endswith('.png')]
        self.log_diagnostic(f"PNG-файлов: {len(png_files)}")
        for f in sorted(png_files)[:10]:
            self.log_diagnostic(f"  {f} -> visible spaces: {f.replace(' ', '·')}")
        self.log_diagnostic(f"Автонормализация: {self.normalize_files.get()}")
        self.log_diagnostic(f"Целевой шаблон: {self.prefix.get()}*{self.suffix.get()}")
        self.update_stats()

    def list_all_files(self):
        if not self.input_folder.get() or not os.path.exists(self.input_folder.get()):
            messagebox.showerror("Ошибка", "Сначала выберите входную папку!")
            return
        self.clear_diagnostic()
        files = sorted(os.listdir(self.input_folder.get()))
        for f in files:
            path = os.path.join(self.input_folder.get(), f)
            self.log_diagnostic(f"{f} | {os.path.getsize(path)} bytes")

    def preview_image(self):
        if not self.input_folder.get():
            messagebox.showerror("Ошибка", "Сначала выберите входную папку!")
            return
        try:
            if self.normalize_files.get() and (not self.temp_dir or not os.path.exists(self.temp_dir)):
                self.create_temp_normalized_files()
            matching_files = self.find_matching_files()
            if not matching_files:
                self.diagnostic_check()
                messagebox.showerror("Ошибка", "Подходящие файлы не найдены! Проверьте диагностическую информацию.")
                return
            filename = f"{self.prefix.get()}{self.start_index.get()}{self.suffix.get()}"
            work_dir = self.get_working_directory()
            filepath = os.path.join(work_dir, filename)
            preview_file = filepath if os.path.exists(filepath) else matching_files[0]
            img = Image.open(preview_file)
            img.show()
            self.status_var.set(f"Предпросмотр: {os.path.basename(preview_file)} ({img.size[0]}x{img.size[1]})")
            self.log_diagnostic(f"Загружен предпросмотр: {os.path.basename(preview_file)}")
        except Exception as e:
            self.log_diagnostic(f"Ошибка предпросмотра: {e}", is_error=True)
            messagebox.showerror("Ошибка", f"Не удалось открыть предпросмотр: {e}")

    def cancel_processing(self):
        if self.is_processing:
            self.is_processing = False
            self.status_var.set("Отмена...")
            self.log_diagnostic("Обработка отменена пользователем")
        else:
            self.cleanup_temp_dir()
            self.status_var.set("Временные файлы удалены")

    def create_video(self):
        if cv2 is None:
            messagebox.showerror("Ошибка", "OpenCV не установлен. Установите: pip install opencv-python")
            return
        if self.is_processing:
            return
        if not self.input_folder.get():
            messagebox.showerror("Ошибка", "Пожалуйста, выберите входную папку!")
            return
        if not self.output_file.get():
            messagebox.showerror("Ошибка", "Пожалуйста, укажите выходной файл!")
            return
        if self.step.get() <= 0:
            messagebox.showerror("Ошибка", "Шаг должен быть больше 0!")
            return

        if self.normalize_files.get() and (not self.temp_dir or not os.path.exists(self.temp_dir)):
            self.create_temp_normalized_files()

        work_dir = self.get_working_directory()
        if not work_dir or not os.path.exists(work_dir):
            messagebox.showerror("Ошибка", "Рабочая папка недоступна!")
            return

        self.clear_diagnostic()
        self.log_diagnostic("=" * 60)
        self.log_diagnostic("ЗАПУСК СОЗДАНИЯ ВИДЕО")
        self.log_diagnostic("=" * 60)
        self.log_diagnostic(f"Рабочая папка: {work_dir}")

        image_files = []
        missing_indices = []
        for idx in range(self.start_index.get(), self.end_index.get() + 1, self.step.get()):
            filename = f"{self.prefix.get()}{idx}{self.suffix.get()}"
            filepath = os.path.join(work_dir, filename)
            if os.path.exists(filepath):
                image_files.append(filepath)
            else:
                missing_indices.append(idx)

        if not image_files:
            self.diagnostic_check()
            messagebox.showerror("Ошибка", "Подходящие файлы не найдены! Подробности смотрите в окне диагностики.")
            return

        if missing_indices:
            self.log_diagnostic(f"Отсутствующие индексы: {missing_indices[:20]}")

        try:
            first_image = Image.open(image_files[0])
            if first_image.mode == 'RGBA':
                first_image = first_image.convert('RGB')
            width, height = first_image.size
            self.log_diagnostic(f"Используется разрешение: {width}x{height}")
            self.log_diagnostic(f"Всего кадров: {len(image_files)}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось прочитать первое изображение: {e}")
            return

        self.is_processing = True
        self.start_button.config(state=tk.DISABLED, bg="gray", text="ОБРАБОТКА...")
        self.cancel_button.config(state=tk.NORMAL)

        try:
            fourcc = cv2.VideoWriter_fourcc(*self.codec.get())
            out = cv2.VideoWriter(self.output_file.get(), fourcc, self.fps.get(), (width, height))
            if not out.isOpened():
                raise RuntimeError("Не удалось открыть модуль записи видео")

            total_files = len(image_files)
            for i, filepath in enumerate(image_files):
                if not self.is_processing:
                    self.log_diagnostic("Обработка отменена")
                    break
                self.progress_var.set((i + 1) / total_files * 100)
                self.status_var.set(f"Обработка: {os.path.basename(filepath)} ({i + 1}/{total_files})")
                self.update_idletasks()

                img = Image.open(filepath)
                if img.mode == 'RGBA':
                    img = img.convert('RGB')
                frame = np.array(img)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out.write(frame)

            out.release()

            if self.is_processing:
                self.status_var.set(f"Видео создано: {os.path.basename(self.output_file.get())}")
                self.log_diagnostic(f"Выходной файл: {self.output_file.get()}")
                self.log_diagnostic(f"Кадров: {total_files}")
                self.log_diagnostic(f"FPS: {self.fps.get()}")
                self.log_diagnostic(f"Разрешение: {width}x{height}")
                messagebox.showinfo(
                    "Успех",
                    f"Видео успешно создано!\nКадров: {total_files}\nFPS: {self.fps.get()}\nРазрешение: {width}x{height}\nВыходной файл: {self.output_file.get()}"
                )
        except Exception as e:
            self.log_diagnostic(f"Ошибка: {e}", is_error=True)
            messagebox.showerror("Ошибка", f"Ошибка создания видео: {e}")
        finally:
            self.is_processing = False
            self.start_button.config(state=tk.NORMAL, bg="green", text="СОЗДАТЬ ВИДЕО")
            self.cancel_button.config(state=tk.NORMAL)
            self.progress_var.set(0)
            self.update_stats()


class UnifiedTaffyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Универсальный инструмент Taffy: газ, звёзды, AVI")
        self.root.geometry("1100x900")

        notebook = ttk.Notebook(root)
        notebook.pack(fill=tk.BOTH, expand=True)

        notebook.add(GasPlotterFrame(notebook), text="Газ → PNG")
        notebook.add(StarsPlotterFrame(notebook), text="Звёзды → PNG")
        notebook.add(AviConverterFrame(notebook), text="PNG → AVI")


def main():
    root = tk.Tk()
    UnifiedTaffyApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
