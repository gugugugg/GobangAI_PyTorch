# -*- coding: utf-8 -*-
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()

import os, sys, time, ctypes, pygame, tkinter as tk
from tkinter import filedialog
import torch
from config import *
from ui import (
    ModernButton,
    InputBox,
    ProgressBar,
    BoardWidget,
    draw_smooth_rect,
    DynamicChart,
)
from stats import TrainingStats
from worker import WorkerThread

try:
    myappid = "genshin.studio.gobang.v14"
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    ctypes.windll.user32.SetProcessDPIAware()
except:
    pass


class StudioApp:
    def __init__(self):
        pygame.init()
        self._set_app_icon()
        self.lang = "CN"
        self.screen = pygame.display.set_mode(
            (DESIGN_WIDTH, DESIGN_HEIGHT), pygame.RESIZABLE
        )
        self.virtual_surface = pygame.Surface((DESIGN_WIDTH, DESIGN_HEIGHT))
        pygame.display.set_caption("Genshin AI Gobang Studio")

        self.stats = TrainingStats()
        self.clock = pygame.time.Clock()
        self.worker = None
        self.current_scene = "DISTILL"
        self.distill_targets_state = {"S": True, "M": True, "L": True}
        self.last_filters, self.last_loops, self.bg_image = "", "", None

        self._init_resources()
        self._init_ui_elements()
        self.update_layout("DISTILL")

    def _set_app_icon(self):
        if os.path.exists("logo.ico"):
            try:
                pygame.display.set_icon(pygame.image.load("logo.ico"))
            except:
                pass

    def _init_resources(self):
        self.bg_list = [
            f
            for f in os.listdir(".")
            if f.lower().endswith((".jpg", ".png")) and "bg" in f.lower()
        ]
        self.bg_idx = 0
        self._load_bg()

    def _load_bg(self):
        self.bg_image = None
        try:
            if self.bg_list:
                img = pygame.image.load(
                    self.bg_list[self.bg_idx % len(self.bg_list)]
                ).convert()
                self.bg_image = pygame.transform.smoothscale(
                    img, (DESIGN_WIDTH, DESIGN_HEIGHT)
                )
        except:
            pass

    def _init_ui_elements(self):
        self.font_btn = pygame.font.SysFont(FONT_MAIN, 18)
        self.font_log = pygame.font.SysFont(FONT_MAIN, 14)
        self.font_status = pygame.font.SysFont("Consolas", 14)
        self.font_title = pygame.font.SysFont(FONT_MAIN, 22, bold=True)

        self.nav_buttons = [
            ModernButton(
                20, 80, 160, 42, "nav_distill", lambda: self.switch_scene("DISTILL")
            ),
            ModernButton(
                20, 130, 160, 42, "nav_train", lambda: self.switch_scene("TRAIN")
            ),
            ModernButton(
                20, 180, 160, 42, "nav_monitor", lambda: self.switch_scene("MONITOR")
            ),
            ModernButton(
                20, 230, 160, 42, "nav_eval", lambda: self.switch_scene("EVAL")
            ),
            ModernButton(20, 280, 160, 42, "nav_hva", lambda: self.switch_scene("HVA")),
            ModernButton(20, 330, 160, 42, "nav_ava", lambda: self.switch_scene("AVA")),
        ]

        W_INPUT, W_PATH = 240, 400
        self.inputs = {
            "filters": InputBox(0, 0, 100, 38, "64", "lbl_filters"),
            "loops": InputBox(0, 0, W_INPUT, 38, "20000", "lbl_loops"),
            "save_name": InputBox(0, 0, W_INPUT, 38, "M_20k", "lbl_save"),
            "save_dir": InputBox(0, 0, W_PATH, 38, os.getcwd(), "btn_path"),
            "distill_games": InputBox(0, 0, W_INPUT, 38, "100", "lbl_distill_games"),
            "distill_cycles": InputBox(0, 0, W_INPUT, 38, "10", "lbl_distill_cycles"),
            "model_common": InputBox(0, 0, W_PATH, 38, "", "lbl_path_common"),
            "model_black": InputBox(0, 0, W_PATH, 38, "", "lbl_path_black"),
            "model_white": InputBox(0, 0, W_PATH, 38, "", "lbl_path_white"),
        }
        self.btn_browse_dir = ModernButton(
            0, 0, 80, 38, "btn_browse", self.pick_dir, color=(60, 60, 60)
        )
        self.btn_browse_m1 = ModernButton(
            0,
            0,
            80,
            38,
            "btn_browse",
            lambda: self.pick_file("model_common"),
            color=(60, 60, 60),
        )
        self.btn_browse_m2 = ModernButton(
            0,
            0,
            80,
            38,
            "btn_browse",
            lambda: self.pick_file("model_black"),
            color=(60, 60, 60),
        )
        self.btn_browse_m3 = ModernButton(
            0,
            0,
            80,
            38,
            "btn_browse",
            lambda: self.pick_file("model_white"),
            color=(60, 60, 60),
        )
        self.btn_pre_s = ModernButton(
            0,
            0,
            35,
            35,
            "S",
            lambda: self.apply_preset("16", "20000"),
            color=(80, 80, 80),
        )
        self.btn_pre_m = ModernButton(
            0,
            0,
            35,
            35,
            "M",
            lambda: self.apply_preset("64", "20000"),
            color=(80, 80, 80),
        )
        self.btn_pre_l = ModernButton(
            0,
            0,
            35,
            35,
            "L",
            lambda: self.apply_preset("128", "20000"),
            color=(80, 80, 80),
        )
        self.btn_export = ModernButton(
            CONTENT_START_X + 20,
            545,
            170,
            45,
            "btn_export",
            lambda: self.stats.add_log("📊 数据已导出"),
            COLOR_WARNING,
        )
        self.btn_stop = ModernButton(
            CONTENT_START_X + 210,
            545,
            170,
            45,
            "btn_stop",
            lambda: self.worker.stop() if self.worker else None,
            COLOR_DANGER,
        )
        self.btn_start = ModernButton(
            CONTENT_START_X + 400,
            545,
            170,
            45,
            "btn_start_distill",
            self.start_task,
            COLOR_SUCCESS,
        )
        self.lang_btns = [
            ModernButton(
                20 + i * 50,
                20,
                45,
                30,
                l,
                lambda x=l: setattr(self, "lang", x),
                color=(50, 50, 50),
            )
            for i, l in enumerate(["CN", "EN", "JP"])
        ]
        self.btn_bg_toggle = ModernButton(
            20,
            740,
            160,
            40,
            "nav_bg",
            lambda: [setattr(self, "bg_idx", self.bg_idx + 1), self._load_bg()],
            color=(70, 70, 70),
        )
        self.target_btns = {
            k: ModernButton(
                0,
                0,
                40,
                35,
                k,
                lambda x=k: self.distill_targets_state.__setitem__(
                    x, not self.distill_targets_state[x]
                ),
            )
            for k in ["S", "M", "L"]
        }
        self.chart_loss = DynamicChart(CONTENT_START_X + 20, 80, 450, 340, "Loss")
        self.chart_wr = DynamicChart(CONTENT_START_X + 490, 80, 450, 340, "WinRate")
        self.board_widget = BoardWidget(CONTENT_START_X + 20, 80, 450)
        self.progress_bar = ProgressBar(CONTENT_START_X, 745, 950, 25)

    def pick_dir(self):
        root = tk.Tk()
        root.withdraw()
        d = filedialog.askdirectory()
        if d:
            self.inputs["save_dir"].text = d

    def pick_file(self, key):
        root = tk.Tk()
        root.withdraw()
        f = filedialog.askopenfilename(filetypes=[("Weights", "*.pth")])
        if f:
            self.inputs[key].text = f
            if key == "model_common":
                self._auto_detect_model_config(f)

    def _auto_detect_model_config(self, file_path):
        try:
            ckpt = torch.load(file_path, map_location="cpu")
            if isinstance(ckpt, dict) and "model_config" in ckpt:
                self.inputs["filters"].text = str(ckpt["model_config"]["num_filters"])
                self.stats.add_log(f"🤖 已识别规模: {self.inputs['filters'].text}")
                self.check_input_changes()
        except:
            pass

    def apply_preset(self, f, l):
        self.inputs["filters"].text, self.inputs["loops"].text = f, l
        self.check_input_changes()

    def check_input_changes(self):
        cf, cl = self.inputs["filters"].text, self.inputs["loops"].text
        if cf != self.last_filters or cl != self.last_loops:
            p = {"16": "S", "64": "M", "128": "L"}.get(cf, "C")
            try:
                v = int(cl)
                s = (
                    f"{v//1000}k"
                    if v >= 1000 and v % 1000 == 0
                    else (f"{v/1000:.1f}k" if v >= 1000 else str(v))
                )
            except:
                s = "0"
            self.inputs["save_name"].text = f"{p}_{s}"
            self.last_filters, self.last_loops = cf, cl

    def switch_scene(self, name):
        self.current_scene = name
        self.update_layout(name)

    def update_layout(self, scene):
        for k in self.inputs:
            self.inputs[k].rect.y = -3000
        for b in [
            self.btn_browse_dir,
            self.btn_browse_m1,
            self.btn_browse_m2,
            self.btn_browse_m3,
            self.btn_pre_s,
            self.btn_pre_m,
            self.btn_pre_l,
        ]:
            b.rect.y = -3000
        for k in self.target_btns:
            self.target_btns[k].rect.y = -3000
        SX, YS, YSTEP = CONTENT_START_X + 60, 80, 75
        if scene == "DISTILL":
            (
                self.inputs["distill_games"].rect.topleft,
                self.inputs["distill_cycles"].rect.topleft,
            ) = (SX, YS), (SX, YS + YSTEP)
            for i, k in enumerate(["S", "M", "L"]):
                self.target_btns[k].rect.topleft = (SX + i * 50, YS + YSTEP * 2)
            self.inputs["save_dir"].rect.topleft, self.btn_browse_dir.rect.topleft = (
                SX,
                YS + YSTEP * 3,
            ), (SX + 420, YS + YSTEP * 3)
            self.btn_start.text_key = "btn_start_distill"
        elif scene == "TRAIN":
            (
                self.btn_pre_s.rect.topleft,
                self.btn_pre_m.rect.topleft,
                self.btn_pre_l.rect.topleft,
            ) = ((SX, YS), (SX + 40, YS), (SX + 80, YS))
            (
                self.inputs["filters"].rect.topleft,
                self.inputs["save_name"].rect.topleft,
            ) = (SX + 130, YS), (SX, YS + YSTEP)
            (
                self.inputs["loops"].rect.topleft,
                self.inputs["distill_games"].rect.topleft,
            ) = (SX, YS + YSTEP * 2), (SX, YS + YSTEP * 3)
            (
                self.inputs["model_common"].rect.topleft,
                self.btn_browse_m1.rect.topleft,
            ) = (SX, YS + YSTEP * 4), (SX + 420, YS + YSTEP * 4)
            self.inputs["save_dir"].rect.topleft, self.btn_browse_dir.rect.topleft = (
                SX,
                YS + YSTEP * 5,
            ), (SX + 420, YS + YSTEP * 5)
            self.btn_start.text_key = "btn_start_train"
        elif scene in ["EVAL", "HVA"]:
            (
                self.inputs["model_common"].rect.topleft,
                self.btn_browse_m1.rect.topleft,
            ) = (SX + 420, 460), (SX + 840, 460)
            self.btn_start.text_key = (
                "btn_start_eval" if scene == "EVAL" else "btn_start_hva"
            )
        elif scene == "AVA":
            self.inputs["model_black"].rect.topleft, self.btn_browse_m2.rect.topleft = (
                SX + 420,
                440,
            ), (SX + 840, 440)
            self.inputs["model_white"].rect.topleft, self.btn_browse_m3.rect.topleft = (
                SX + 420,
                500,
            ), (SX + 840, 500)
            self.btn_start.text_key = "btn_start_ava"

    def start_task(self):
        if self.worker and self.worker.is_alive():
            return
        cfg = {k: v.get_value() for k, v in self.inputs.items()}
        cfg["targets"], cfg["init_model_path"] = (
            self.distill_targets_state.copy(),
            cfg.get("model_common", ""),
        )
        self.worker = WorkerThread(self.current_scene, self.stats, cfg)
        self.worker.start()
        if self.current_scene == "DISTILL":
            self.switch_scene("MONITOR")

    def draw_virtual(self, m_pos):
        if self.bg_image:
            self.virtual_surface.blit(self.bg_image, (0, 0))
        else:
            self.virtual_surface.fill(COLOR_BG_DARK)
        draw_smooth_rect(
            self.virtual_surface,
            COLOR_SIDEBAR_BG,
            pygame.Rect(0, 0, SIDEBAR_WIDTH, DESIGN_HEIGHT),
        )
        for b in self.nav_buttons + self.lang_btns + [self.btn_bg_toggle]:
            b.update(m_pos)
            b.draw(
                self.virtual_surface,
                self.font_btn if b not in self.lang_btns else self.font_status,
                self.lang,
            )

        with self.stats.lock:
            if self.stats.board_state is not None:
                self.board_widget.update(self.stats.board_state)
            self.chart_loss.set_data(list(self.stats.losses))
            self.chart_wr.set_data(
                list(
                    self.stats.train_win_rates
                    if self.current_scene != "EVAL"
                    else self.stats.eval_scores
                )
            )

        if self.current_scene in ["EVAL", "HVA", "AVA"]:
            self.board_widget.draw(self.virtual_surface)
            self.chart_wr.rect.x = CONTENT_START_X + 490
            self.chart_wr.draw(
                self.virtual_surface, self.font_title, self.font_status, m_pos
            )
        elif self.current_scene == "MONITOR":
            self.chart_loss.draw(
                self.virtual_surface, self.font_title, self.font_status, m_pos
            )
            self.chart_wr.rect.x = CONTENT_START_X + 490
            self.chart_wr.draw(
                self.virtual_surface, self.font_title, self.font_status, m_pos
            )

        for k, inp in self.inputs.items():
            if inp.rect.y > 0:
                inp.draw(self.virtual_surface, self.font_btn, self.lang)
        for b in [
            self.btn_browse_dir,
            self.btn_browse_m1,
            self.btn_browse_m2,
            self.btn_browse_m3,
            self.btn_pre_s,
            self.btn_pre_m,
            self.btn_pre_l,
        ]:
            if b.rect.y > 0:
                b.update(m_pos)
                b.draw(self.virtual_surface, self.font_status, self.lang)

        if self.current_scene == "DISTILL":
            self.virtual_surface.blit(
                self.font_btn.render(
                    LANGS[self.lang].get("lbl_distill_targets", "Targets"),
                    True,
                    COLOR_TEXT_DIM,
                ),
                (CONTENT_START_X + 60, 205),
            )
            for btn in self.target_btns.values():
                btn.base_color = (
                    COLOR_SUCCESS
                    if self.distill_targets_state[btn.text_key]
                    else (80, 80, 80)
                )
                btn.update(m_pos)
                btn.draw(self.virtual_surface, self.font_status, self.lang)

        for b in [self.btn_start, self.btn_stop, self.btn_export]:
            b.update(m_pos)
            b.draw(self.virtual_surface, self.font_btn, self.lang)

        log_box = pygame.Rect(CONTENT_START_X, 610, 950, 125)
        draw_smooth_rect(self.virtual_surface, (20, 20, 20, 180), log_box, radius=10)
        with self.stats.lock:
            logs = list(self.stats.gui_logs)
            self.progress_bar.set_target(self.stats.progress)
            eta, dev = self.stats.eta, self.stats.device_info
        for i, msg in enumerate(logs[-6:]):
            self.virtual_surface.blit(
                self.font_log.render(msg, True, COLOR_TEXT_MAIN),
                (log_box.x + 15, log_box.y + 10 + i * 18),
            )
        self.progress_bar.update_animation()
        self.progress_bar.draw(self.virtual_surface, eta, self.font_status)
        self.virtual_surface.blit(
            self.font_status.render(
                f"FPS: {int(self.clock.get_fps())} | {dev}", True, COLOR_TEXT_DIM
            ),
            (DESIGN_WIDTH - 250, 10),
        )

    def run(self):
        while True:
            rw, rh = self.screen.get_size()
            m_pos = pygame.mouse.get_pos()
            v_m_pos = (m_pos[0] * DESIGN_WIDTH / rw, m_pos[1] * DESIGN_HEIGHT / rh)
            self.check_input_changes()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                for b in (
                    self.nav_buttons
                    + self.lang_btns
                    + [
                        self.btn_bg_toggle,
                        self.btn_start,
                        self.btn_stop,
                        self.btn_export,
                    ]
                    + list(self.target_btns.values())
                    + [
                        self.btn_browse_dir,
                        self.btn_browse_m1,
                        self.btn_browse_m2,
                        self.btn_browse_m3,
                        self.btn_pre_s,
                        self.btn_pre_m,
                        self.btn_pre_l,
                    ]
                ):
                    b.handle_event(e, v_m_pos)
                for k in self.inputs:
                    self.inputs[k].handle_event(e, v_m_pos)
                if self.current_scene == "HVA" and e.type == pygame.MOUSEBUTTONDOWN:
                    grid = self.board_widget.get_grid_pos(v_m_pos)
                    if grid and self.worker:
                        self.worker.human_move = grid[0] * BOARD_SIZE + grid[1]
            self.draw_virtual(v_m_pos)
            self.screen.blit(
                pygame.transform.smoothscale(self.virtual_surface, (rw, rh)), (0, 0)
            )
            pygame.display.flip()
            self.clock.tick(60)


if __name__ == "__main__":
    StudioApp().run()