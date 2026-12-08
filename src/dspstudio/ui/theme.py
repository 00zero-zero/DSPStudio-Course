"""统一的界面颜色、字体和控件样式。"""
import os
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

ACCENT = "#249cb1"
SECOND = "#ce8b49"
AMBER = "#c69a55"
SPECTRUM_LEVELS = (-80, 0)

DARK = {
    "background": "#10151e", "panel": "#18212d", "field": "#101823",
    "border": "#2b3948", "text": "#e8eff7", "muted": "#9aabbe",
    "accent": "#60d2ca", "accent_bg": "#193b41", "primary": "#176e75",
    "primary_hover": "#20868b", "hover": "#253645", "disabled": "#607185",
    "plot": "#111923", "selection": "#276b79", "scroll": "#415368",
    "record": "#b14e55", "record_hover": "#c76168", "progress": "#176e75",
}
LIGHT = {
    "background": "#edf2f6", "panel": "#ffffff", "field": "#f6f8fb",
    "border": "#d1dbe4", "text": "#233548", "muted": "#63788a",
    "accent": "#087b80", "accent_bg": "#def1ef", "primary": "#167780",
    "primary_hover": "#12626c", "hover": "#e5eff3", "disabled": "#9caab7",
    "plot": "#f9fbfc", "selection": "#276b79", "scroll": "#adbfcc",
    "record": "#b14e55", "record_hover": "#973d45", "progress": "#a4d9d5",
}
# 保留图表与课程模块使用的主题常量。
BACKGROUND, PANEL, FIELD, BORDER, TEXT, MUTED = (
    DARK[key] for key in ("background", "panel", "field", "border", "text", "muted")
)


def theme_colors(light=False):
    return LIGHT if light else DARK


def configure(app, light=False):
    c = theme_colors(light)
    if app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        "Window": "background", "WindowText": "text", "Base": "field",
        "AlternateBase": "panel", "Text": "text", "Button": "panel",
        "ButtonText": "text", "Highlight": "selection", "PlaceholderText": "muted",
    }
    for role, key in roles.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(c[key]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    family = "Microsoft YaHei"
    if family not in QFontDatabase.families():
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
        if font.is_file():
            families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(font)))
            if families:
                family = families[0]
    app.setFont(QFont(family, 10))
    app.setStyleSheet(f"""
        QWidget {{ color: {c['text']}; }}
        QMainWindow, QWidget#shell {{ background: {c['background']}; }}
        QFrame#panel, QFrame#stat, QFrame#commandbar {{
            background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 9px;
        }}
        QLabel#brand {{ font-size: 27px; font-weight: 700; color: {c['text']}; }}
        QLabel#subtitle {{ font-size: 12px; color: {c['muted']}; }}
        QLabel#eyebrow {{ font-size: 10px; color: {c['accent']}; font-weight: 600; }}
        QLabel#heading {{ font-weight: 600; font-size: 13px; color: {c['text']}; padding: 0 0 3px; }}
        QLabel#muted, QLabel#statTitle {{ color: {c['muted']}; }}
        QLabel#statTitle {{ font-size: 11px; }}
        QLabel#statValue {{ font-size: 20px; font-weight: 650; color: {c['text']}; }}
        QLabel#state {{ color: {c['accent']}; font-weight: 600; padding: 5px 10px;
                        background: {c['accent_bg']}; border-radius: 6px; }}
        QPushButton {{
            background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 6px;
            padding: 6px 12px; font-weight: 500;
        }}
        QPushButton:hover {{ background: {c['hover']}; border-color: {c['accent']}; }}
        QPushButton:pressed {{ background: {c['accent_bg']}; }}
        QPushButton:disabled {{ color: {c['disabled']}; background: {c['field']}; border-color: {c['border']}; }}
        QPushButton#primary {{
            background: {c['primary']}; color: white; font-weight: 600;
            border: 1px solid {c['primary']}; padding: 8px 12px;
        }}
        QPushButton#primary:hover {{ background: {c['primary_hover']}; }}
        QPushButton#primary:disabled {{ background: {c['field']}; color: {c['disabled']}; border-color: {c['border']}; }}
        QPushButton#recordAction {{ color: {c['text']}; font-weight: 600; }}
        QPushButton#recordAction[recording="true"] {{ color: white; background: {c['record']}; border-color: {c['record']}; }}
        QPushButton#recordAction[recording="true"]:hover {{ background: {c['record_hover']}; }}
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
            background: {c['field']}; border: 1px solid {c['border']}; border-radius: 5px;
            padding: 4px 7px; min-height: 19px; selection-background-color: {c['selection']};
        }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {c['accent']}; }}
        QComboBox QAbstractItemView {{ background: {c['panel']}; selection-background-color: {c['selection']}; }}
        QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 8px; background: {c['field']}; }}
        QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 8px 11px; border-bottom: 2px solid transparent; }}
        QTabBar::tab:selected {{ color: {c['text']}; background: {c['panel']}; border-bottom: 2px solid {c['accent']}; }}
        QTabBar::tab:hover {{ color: {c['text']}; background: {c['hover']}; }}
        QTabWidget#channels::tab-bar {{ alignment: center; }}
        QTabWidget#channels::pane {{ border: 0; background: {c['background']}; }}
        QTabWidget#channels QTabBar#channelBar::tab {{
            padding: 8px 24px; font-weight: 600; font-size: 13px; margin-right: 5px;
            border-radius: 6px; border: 1px solid transparent;
        }}
        QTabWidget#channels QTabBar#channelBar::tab:selected {{
            color: {c['accent']}; background: {c['accent_bg']}; border: 1px solid {c['border']};
        }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: 5px; text-align: center;
                         background: {c['field']}; min-height: 15px; }}
        QProgressBar::chunk {{ background: {c['progress']}; border-radius: 4px; }}
        QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {c['border']}; }}
        QSlider::sub-page:horizontal {{ background: {c['primary']}; border-radius: 2px; }}
        QSlider::handle:horizontal {{ background: {c['accent']}; width: 12px; margin: -4px 0; border-radius: 6px; }}
        QScrollArea {{ border: 0; background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 7px; margin: 0; }}
        QScrollBar::handle:vertical {{ background: {c['scroll']}; border-radius: 3px; min-height: 24px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 7px; }}
        QScrollBar::handle:horizontal {{ background: {c['scroll']}; border-radius: 3px; min-width: 24px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QSplitter::handle {{ background: transparent; }}
        QSplitter::handle:hover {{ background: {c['border']}; }}
        QStatusBar {{ color: {c['muted']}; }}
        QToolTip {{ background: {c['panel']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 5px; }}
        QHeaderView::section {{ background: {c['panel']}; color: {c['muted']}; border: 0;
                               border-bottom: 1px solid {c['border']}; padding: 6px; font-weight: 600; }}
        QTableWidget {{ background: {c['field']}; alternate-background-color: {c['panel']}; border: 1px solid {c['border']}; gridline-color: {c['border']}; }}
    """)
    pg.setConfigOptions(background=c["plot"], foreground=c["text"], antialias=True,
                        imageAxisOrder="row-major")
    return app
