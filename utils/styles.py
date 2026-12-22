"""The app's look: colours, icons and the one stylesheet.

A painted scene (assets/anvil.webp) runs across the top of every screen; everything
below it is flat night blue. Peach marks what is chosen or live, teal shows amounts,
and red is kept for the one main action on a screen (#btn_start).
"""
import os

_ASSETS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"
).replace("\\", "/")

DEEP = "#10233a"     # window
PANEL = "#16304d"    # cards, fields, lists
RAISED = "#1a3453"   # hover rows, disabled buttons
BUTTON = "#28496f"
BUTTON_HOVER = "#355b87"
LINE = "#2c4b6e"
FIELD_LINE = "#4b6b91"
INK = "#0b1b2e"      # text on the painting's sky
CREAM = "#fff3e2"
QUIET = "#c3cedb"
OFF = "#8ba0b8"      # disabled text, empty states
PEACH = "#ffb27a"    # chosen, live, needs a look
RED = "#c9321f"
RED_HOVER = "#d63c28"
ROSE = "#ffab9c"     # error text
ERROR_BG = "#5a2320"
TEAL = "#46b0b8"     # amounts, finished


def asset_url(name: str) -> str:
    return f"{_ASSETS}/{name}"


def icon(name: str):
    """A line icon from assets/icons, for buttons."""
    from PySide6.QtGui import QIcon
    return QIcon(asset_url(f"icons/{name}.svg"))


# QSS has no variables, so the resolved family stacks go in at build time. These
# apply until main.py has registered the bundled fonts (and in tests).
_FALLBACK_FAMILIES = {
    "display": '"Averia Serif Libre", "Segoe UI", "Segoe UI Symbol", "Malgun Gothic", serif',
    "body": '"Figtree", "Segoe UI", "Segoe UI Symbol", "Malgun Gothic", sans-serif',
}


def build_stylesheet(families: dict | None = None) -> str:
    """Assemble the global QSS, injecting the resolved font families.

    Pass the map returned by ``utils.fonts.load_app_fonts()`` once fonts are
    registered; omit it (fallbacks used) for import-time construction and tests.
    """
    fam = dict(_FALLBACK_FAMILIES)
    if families:
        fam.update(families)
    TITLE = fam["display"]
    BODY = fam["body"]

    return f"""
QWidget {{ background-color: transparent; color: {CREAM}; font-family: {BODY}; font-size: 15px; }}
QMainWindow, QDialog, QMessageBox, #app_bg {{ background-color: {DEEP}; }}

/* ---- sidebar ---- */
#af_sidebar {{ background-color: {INK}; }}
#af_wordmark {{ font-family: {TITLE}; font-size: 26px; font-weight: 700; }}
#af_nav {{ background-color: transparent; color: {QUIET}; border: 2px solid transparent;
    border-radius: 8px; padding: 0 12px; text-align: left; font-size: 16px; }}
#af_nav:hover {{ background-color: {PANEL}; color: {CREAM}; }}
#af_nav[selected="true"] {{ background-color: {BUTTON}; color: {PEACH}; font-weight: 700; }}
#af_nav:focus {{ border-color: {PEACH}; }}
#af_ver {{ color: {OFF}; font-size: 14px; }}

/* ---- painted header: ink on the open sky ---- */
#af_screen_title {{ font-family: {TITLE}; font-weight: 700; color: {INK}; }}
#af_screen_lead {{ color: {INK}; font-size: 16px; }}

/* ---- buttons ---- */
QPushButton {{ background-color: {BUTTON}; color: {CREAM}; border: 2px solid transparent;
    border-radius: 8px; padding: 6px 14px; font-weight: 700; min-height: 22px; }}
QPushButton:hover {{ background-color: {BUTTON_HOVER}; }}
QPushButton:focus {{ border-color: {PEACH}; }}
QPushButton:disabled {{ background-color: {RAISED}; color: {OFF}; }}
QPushButton::menu-indicator {{ image: url({_ASSETS}/icons/chevron.svg); width: 14px; height: 14px;
    subcontrol-origin: padding; subcontrol-position: center right; right: 8px; }}

/* the one main action on a screen */
#btn_start {{ background-color: {RED}; color: #ffffff; padding: 8px 22px; font-size: 16px; }}
#btn_start:hover {{ background-color: {RED_HOVER}; }}
#btn_start:disabled {{ background-color: {RAISED}; color: {OFF}; }}

/* stops or removes something */
#btn_stop, #btn_danger {{ background-color: {ERROR_BG}; }}
#btn_stop:hover, #btn_danger:hover {{ background-color: #72302b; }}
#btn_stop:disabled, #btn_danger:disabled {{ background-color: {RAISED}; color: {OFF}; }}

/* padding:0 because square icon buttons are ~26px wide; QPushButton's side
   padding would leave no content rect and Qt clips the glyph away entirely. */
#af_collapse_btn, #af_icon_btn, #af_modal_close {{ padding: 0px; border-radius: 6px; min-height: 0px; }}
#af_collapse_btn, #af_modal_close {{ background-color: transparent; }}
#af_collapse_btn:hover, #af_modal_close:hover {{ background-color: {BUTTON}; }}

/* over a thumbnail */
#btn_cast_pill, #thumb_delete {{ background-color: {INK}; border-radius: 6px; padding: 2px 8px;
    font-size: 14px; min-height: 18px; }}
#thumb_delete {{ padding: 0px; }}
#btn_cast_pill:hover {{ background-color: {BUTTON_HOVER}; }}
#thumb_delete:hover {{ background-color: {RED}; }}

#af_segment {{ background-color: {PANEL}; color: {QUIET}; border-radius: 0px; }}
#af_segment:hover {{ background-color: {RAISED}; color: {CREAM}; }}
#af_segment:checked {{ background-color: {BUTTON}; color: {PEACH}; }}

#preview_prompt_link {{ background-color: transparent; color: {QUIET}; font-size: 14px;
    font-weight: 400; text-decoration: underline; padding: 0px; }}
#preview_prompt_link:hover {{ color: {PEACH}; }}

/* ---- fields ---- */
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QTextEdit, QPlainTextEdit {{
    background-color: {PANEL}; color: {CREAM}; border: 1px solid {FIELD_LINE}; border-radius: 6px;
    selection-background-color: {TEAL}; selection-color: {INK}; }}
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {{ padding: 4px 10px; min-height: 26px; }}
QTextEdit, QPlainTextEdit {{ padding: 6px; }}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus, QTextEdit:focus,
QPlainTextEdit:focus {{ border-color: {PEACH}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
    background-color: {DEEP}; color: {OFF}; border-color: {LINE}; }}
QLineEdit[missing="true"] {{ border: 2px solid {ROSE}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background-color: transparent; border: none; width: 22px; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background-color: {BUTTON}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({_ASSETS}/icons/chevron-up.svg); width: 12px; height: 12px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({_ASSETS}/icons/chevron.svg); width: 12px; height: 12px; }}
QComboBox::drop-down {{ border: none; width: 30px; }}
QComboBox::down-arrow {{ image: url({_ASSETS}/icons/chevron.svg); width: 16px; height: 16px; }}

QCheckBox, QRadioButton {{ spacing: 8px; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {OFF}; }}
QCheckBox::indicator, QRadioButton::indicator, QAbstractItemView::indicator {{ width: 16px; height: 16px;
    border: 2px solid {FIELD_LINE}; border-radius: 5px; background-color: {PANEL}; }}
QRadioButton::indicator {{ border-radius: 10px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover,
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border-color: {PEACH}; }}
QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{ background-color: {PEACH};
    border-color: {PEACH}; image: url({_ASSETS}/icons/check.svg); }}
QRadioButton::indicator:checked {{ background-color: {PEACH}; border: 5px solid {PANEL};
    width: 10px; height: 10px; }}
QCheckBox::indicator:checked:disabled {{ background-color: {OFF}; border-color: {OFF}; }}

QSlider::groove:horizontal {{ height: 6px; background-color: {BUTTON}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background-color: {TEAL}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background-color: {CREAM}; width: 18px; margin: -6px 0; border-radius: 9px; }}
QSlider::handle:horizontal:focus {{ background-color: {PEACH}; }}

QProgressBar {{ background-color: {BUTTON}; border: none; border-radius: 5px; }}
QProgressBar::chunk {{ background-color: {TEAL}; border-radius: 5px; }}
QProgressBar[state="error"]::chunk {{ background-color: {ROSE}; }}

/* ---- text ---- */
#label_section, #af_modal_title, #af_display_gold, #af_display_gold_xl {{
    font-family: {TITLE}; font-weight: 700; }}
#label_section, #af_display_gold {{ font-size: 22px; }}
#af_modal_title {{ font-size: 28px; }}
#af_display_gold_xl {{ font-size: 32px; }}
#label_heading {{ font-size: 17px; font-weight: 700; }}
#label_field, #af_eyebrow_mute, #af_marker, #af_chip_name, #step_desc, #step_status, #image_filename,
#image_caption_preview {{ color: {QUIET}; font-size: 14px; }}
#af_marker {{ font-size: 15px; }}
#af_stat_value, #af_chip_count {{ font-size: 20px; font-weight: 700; }}
#label_image_count, #step_title {{ font-weight: 700; }}
#image_caption_preview[empty="true"] {{ color: {OFF}; }}
#label_step_calc {{ background-color: {RAISED}; border-radius: 6px; padding: 10px; }}
#label_step_calc[level="warn"] {{ color: {PEACH}; }}
#label_step_calc[level="over"] {{ background-color: {ERROR_BG}; }}
#label_note {{ background-color: {RAISED}; color: {PEACH}; border-radius: 6px; padding: 8px 10px; }}
#label_good {{ color: {TEAL}; font-weight: 700; }}
#label_bad, #ready_row_err {{ color: {ROSE}; font-weight: 700; }}
#ready_row_ok {{ color: {CREAM}; }}
#ready_row_idle {{ color: {OFF}; }}
#label_status_ok, #label_status_err, #label_status_unknown {{ font-size: 18px; }}
#label_status_ok {{ color: {TEAL}; }}
#label_status_err {{ color: {ROSE}; }}
#label_status_unknown {{ color: {OFF}; }}
#train_readiness {{ background-color: {PANEL}; border-radius: 6px; padding: 10px 12px; color: {QUIET}; }}
#train_readiness[level="ok"] {{ color: {CREAM}; }}
#train_readiness[level="warn"] {{ color: {PEACH}; }}
#log_view, #log_output, #label_config_summary {{ font-family: Consolas, "Malgun Gothic", monospace;
    font-size: 14px; color: {QUIET}; background-color: {INK}; border: none; border-radius: 8px; padding: 8px; }}

/* ---- surfaces ---- */
#af_card, #image_card, #step_card, #af_past_runs, #caption_panel {{
    background-color: {PANEL}; border: none; border-radius: 10px; }}
#af_well, #af_stage_chip {{ background-color: {RAISED}; border: 2px solid transparent; border-radius: 8px; }}
#af_well:hover {{ background-color: {BUTTON}; }}
#af_stage_chip_live {{ background-color: {RAISED}; border: 2px solid {PEACH}; border-radius: 8px; }}
#af_lever {{ background-color: {BUTTON}; border-radius: 10px; }}
#af_lever QPushButton {{ background-color: {BUTTON_HOVER}; }}
#af_lever QPushButton:hover {{ background-color: {FIELD_LINE}; }}
#af_lever #btn_start {{ background-color: {RED}; }}
#af_lever #btn_start:hover {{ background-color: {RED_HOVER}; }}
#image_card:hover {{ background-color: {RAISED}; }}
#image_card[processing="true"] {{ border: 2px solid {PEACH}; }}
#image_thumb {{ background-color: {DEEP}; border-radius: 6px; color: {OFF}; }}
#recovery_banner {{ background-color: {BUTTON}; border-radius: 8px; }}
#drop_area {{ background-color: {PANEL}; border: 2px dashed {FIELD_LINE}; border-radius: 10px; color: {QUIET}; }}
#drop_area:focus {{ border-color: {PEACH}; }}

QGroupBox {{ background-color: {PANEL}; border: none; border-radius: 10px;
    margin-top: 34px; padding: 10px 8px 8px 8px; font-size: 17px; font-weight: 700; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 4px 2px; }}

QToolButton {{ background-color: {RAISED}; border: 2px solid transparent; border-radius: 8px;
    padding: 6px 10px; font-weight: 700; }}
QToolButton:hover {{ background-color: {BUTTON}; }}
QToolButton:focus {{ border-color: {PEACH}; }}

/* ---- lists, tables, menus ---- */
QListWidget, QTableView, QTableWidget, QTreeView {{ background-color: {PANEL}; border: none;
    border-radius: 8px; outline: 0; gridline-color: {LINE};
    selection-background-color: {BUTTON}; selection-color: {PEACH}; }}
QListWidget::item:selected {{ background-color: {BUTTON}; border-radius: 6px; }}
QHeaderView, QHeaderView::section, QTableCornerButton::section {{ background-color: {RAISED};
    color: {QUIET}; border: none; }}
QHeaderView::section {{ padding: 8px 10px; font-weight: 700; }}
QComboBox QAbstractItemView, QMenu {{ background-color: {RAISED}; border: 1px solid {FIELD_LINE};
    selection-background-color: {BUTTON}; selection-color: {PEACH}; }}
QMenu {{ padding: 6px; }}
QMenu::item {{ padding: 8px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background-color: {BUTTON}; }}
QMenu::item:disabled {{ color: {OFF}; }}
QMenu::separator {{ height: 1px; background-color: {FIELD_LINE}; margin: 6px 10px; }}

QScrollArea {{ background-color: transparent; border: none; }}
QScrollBar:vertical {{ background-color: transparent; width: 12px; margin: 2px; }}
QScrollBar:horizontal {{ background-color: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle {{ background-color: {FIELD_LINE}; border-radius: 4px; }}
QScrollBar::handle:vertical {{ min-height: 40px; }}
QScrollBar::handle:horizontal {{ min-width: 40px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background-color: transparent; }}

/* ---- pop-ups and the rest ---- */
#af_modal_scrim {{ background-color: rgba(11, 27, 46, 0.78); }}
#af_modal_card {{ background-color: {DEEP}; border-radius: 10px; }}
QSplitter::handle {{ background-color: {LINE}; width: 1px; }}
QStatusBar {{ background-color: {INK}; color: {QUIET}; font-size: 14px; }}
QStatusBar::item {{ border: none; }}
QFrame[frameShape="4"], QFrame[frameShape="5"] {{ color: {LINE}; }}
QToolTip {{ background-color: {CREAM}; color: {INK}; border: none; padding: 6px 8px; font-size: 14px; }}
"""


# Built at import with fallback families so existing imports/tests keep working;
# main.py rebuilds it with the registered fonts once the QApplication exists.
DARK_STYLESHEET = build_stylesheet()
