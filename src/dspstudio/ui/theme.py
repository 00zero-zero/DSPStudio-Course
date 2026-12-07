"""Visual tokens and Qt theme for the scientific desktop workbench."""
import os
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

BACKGROUND = "#101620"
PANEL = "#18222e"
FIELD = "#111b26"
BORDER = "#2a3b4b"
TEXT = "#e1eaf2"
MUTED = "#91a5b6"
ACCENT = "#68c9df"
SECOND = "#8bd2ac"
AMBER = "#e7b987"
SPECTRUM_LEVELS = (-80, 0)


def configure(app,light=False):
    app.setStyle("Fusion")
    palette = QPalette()
    colors = {
        QPalette.ColorRole.Window: BACKGROUND,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: FIELD,
        QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: PANEL,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.Highlight: "#297c92",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.PlaceholderText: MUTED,
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    family = "Microsoft YaHei"
    if family not in QFontDatabase.families():
        # Offscreen Windows sessions may not discover the system font database.
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
        if font.is_file():
            index = QFontDatabase.addApplicationFont(str(font))
            families = QFontDatabase.applicationFontFamilies(index)
            if families:
                family = families[0]
    app.setFont(QFont(family, 10))
    app.setStyleSheet(f"""
        QWidget {{ color: {TEXT}; }}
        QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}
        QFrame#stat {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
        QLabel#brand {{ font-size: 26px; font-weight: 700; color: #f0f6ff; }}
        QLabel#heading {{ color: {ACCENT}; font-weight: 600; padding: 1px; }}
        QLabel#muted, QLabel#statTitle {{ color: {MUTED}; }}
        QLabel#statTitle {{ font-size: 11px; }}
        QLabel#statValue {{ font-size: 18px; font-weight: 600; color: {TEXT}; }}
        QLabel#state {{ color: {ACCENT}; font-weight: 600; padding: 4px 8px;
                         background: #192d39; border: 1px solid #315064; border-radius: 5px; }}
        QPushButton {{ background: #22313e; border: 1px solid #354a5a; border-radius: 5px;
                       padding: 6px 11px; }}
        QPushButton:hover {{ background: #304a5d; border-color: #4d8ca0; }}
        QPushButton:pressed {{ background: #1a3748; }}
        QPushButton:disabled {{ color: #627687; background: #1b2530; border-color: {BORDER}; }}
        QPushButton#primary {{ background: #23778d; border: 1px solid #3e9db0;
                              font-weight: 600; color: #ffffff; padding: 8px 12px; }}
        QPushButton#primary:disabled {{ background: #1b2530; color: #627687; border-color: {BORDER}; }}
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
            background: {FIELD}; border: 1px solid #354858; border-radius: 4px; padding: 4px;
            min-height: 18px; selection-background-color: #297c92;
        }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
        QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 5px; background: {FIELD}; }}
        QTabBar::tab {{ background: #17212c; color: {MUTED}; padding: 7px 12px; border-bottom: 2px solid transparent; }}
        QTabBar::tab:selected {{ color: {TEXT}; background: #21303d; border-bottom: 2px solid {ACCENT}; }}
        QTabBar::tab:hover {{ color: {TEXT}; background: #243442; }}
        QProgressBar {{ border: 1px solid {BORDER}; border-radius: 4px; text-align: center;
                         background: {FIELD}; min-height: 15px; }}
        QProgressBar::chunk {{ background: #318b9f; border-radius: 3px; }}
        QScrollBar:vertical {{ background: {BACKGROUND}; width: 9px; margin: 0; }}
        QScrollBar::handle:vertical {{ background: #405564; border-radius: 4px; min-height: 24px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QSplitter::handle {{ background: {BACKGROUND}; }}
        QStatusBar {{ color: {MUTED}; }}
        QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
    """)
    pg.setConfigOptions(background=BACKGROUND, foreground=TEXT, antialias=True,
                        imageAxisOrder="row-major")
    if light:
        import re
        colors={"#101620":"#f0f4f7","#18222e":"#ffffff","#111b26":"#f8fafc",
                "#2a3b4b":"#c8d3dc","#e1eaf2":"#263543","#91a5b6":"#546b7b",
                "#68c9df":"#126d85","#f0f6ff":"#172b3b","#192d39":"#e0f2f6",
                "#315064":"#b5dbe3","#22313e":"#e8eef3","#354a5a":"#c4d3de",
                "#304a5d":"#d3e7ed","#4d8ca0":"#4d8ca0","#1a3748":"#d3e7ed",
                "#627687":"#a2afba","#1b2530":"#e9edf1","#354858":"#b8c8d4",
                "#17212c":"#e9eff4","#21303d":"#ffffff","#243442":"#e0edf2",
                "#405564":"#aabdc9"}
        stylesheet=app.styleSheet()
        app.setStyleSheet(re.sub(r"#[0-9a-fA-F]{6}",lambda m:colors.get(m[0].lower(),m[0]),stylesheet))
        for role in (QPalette.ColorRole.Window,QPalette.ColorRole.WindowText,QPalette.ColorRole.Base,
                     QPalette.ColorRole.AlternateBase,QPalette.ColorRole.Text,QPalette.ColorRole.Button,
                     QPalette.ColorRole.ButtonText,QPalette.ColorRole.PlaceholderText):
            color=palette.color(role).name()
            palette.setColor(role,QColor(colors.get(color,color)))
        app.setPalette(palette)
        pg.setConfigOptions(background="#f5f8fa",foreground="#263543")
    return app
