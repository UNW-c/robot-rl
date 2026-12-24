import ctypes
import ctypes.wintypes as wt
import logging
import queue
import tkinter as tk
import tkinter.font as tkfont

log = logging.getLogger(__name__)

TRANSPARENT = '#ff00ff'
DARK = '#111820'
BORDER = '#2d3946'
WHITE = '#edf2f7'
MUTED = '#a9b6c4'
COLORS = ('#ffb45c', '#6cc4ff', '#72d68b')
TITLES = ('探索（带噪声）', '当前（确定性）', '最佳（历史最佳）')

user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.GetParent.argtypes = [wt.HWND]
user32.GetParent.restype = wt.HWND
user32.IsWindow.argtypes = [wt.HWND]
user32.IsWindow.restype = wt.BOOL
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = wt.BOOL
user32.IsIconic.argtypes = [wt.HWND]
user32.IsIconic.restype = wt.BOOL
user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetClientRect.restype = wt.BOOL
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.ClientToScreen.restype = wt.BOOL
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_long]
user32.SetWindowLongW.restype = ctypes.c_long
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_uint]
user32.SetWindowPos.restype = wt.BOOL


def _choose_font(root):
    families = set(tkfont.families(root))
    for name in ('Microsoft YaHei UI', 'Microsoft YaHei', 'SimHei', 'SimSun'):
        if name in families:
            return name
    return 'TkDefaultFont'


def _find_viewer():
    found = []

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value
        if 'V8_Bird_R2' in title or 'MuJoCo' in title:
            found.append((hwnd, title))
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    for hwnd, title in found:
        if 'V8_Bird_R2' in title:
            return hwnd
    return found[0][0] if found else 0


def _client_rect(hwnd):
    rect = wt.RECT()
    point = wt.POINT(0, 0)
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width < 50 or height < 50:
        return None
    return point.x, point.y, width, height


def _click_through(root):
    root.update_idletasks()
    hwnd = root.winfo_id()
    parent = user32.GetParent(hwnd)
    if parent:
        hwnd = parent
    style = user32.GetWindowLongW(hwnd, -20)
    style |= 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000
    user32.SetWindowLongW(hwnd, -20, style)
    return hwnd


def _place_window(hwnd, rect):
    x, y, width, height = rect
    user32.SetWindowPos(hwnd, -1, x, y, width, height, 0x0010 | 0x0040)


def supervisor_panel_main(inbox, stop_event):
    try:
        root = tk.Tk()
    except Exception:
        log.exception('Chinese HUD overlay could not start')
        return
    root.overrideredirect(True)
    root.attributes('-topmost', True)
    try:
        root.attributes('-transparentcolor', TRANSPARENT)
    except Exception:
        log.exception('Transparent color is unavailable; HUD will be opaque')
    root.configure(bg=TRANSPARENT)
    family = _choose_font(root)
    font_title = tkfont.Font(root=root, family=family, size=11, weight='bold')
    font_status = tkfont.Font(root=root, family=family, size=9)
    font_head = tkfont.Font(root=root, family=family, size=9, weight='bold')
    font_body = tkfont.Font(root=root, family=family, size=8)
    overlay_hwnd = _click_through(root)

    top = tk.Frame(root, bg=DARK, highlightbackground=BORDER, highlightthickness=1)
    title_label = tk.Label(top, text='V8_Bird_R2', bg=DARK, fg=WHITE,
                           font=font_title, anchor='w')
    title_label.pack(fill='x', padx=10, pady=(6, 0))
    status_label = tk.Label(top, text='等待训练数据…', bg=DARK, fg=MUTED, font=font_status,
                            justify='left', anchor='w')
    status_label.pack(fill='x', padx=10, pady=(1, 6))

    panels = []
    for index in range(3):
        box = tk.Frame(root, bg=DARK, highlightbackground=BORDER, highlightthickness=1)
        head = tk.Label(box, text=TITLES[index], bg=DARK, fg=COLORS[index],
                        font=font_head, anchor='w')
        head.pack(fill='x', padx=8, pady=(5, 0))
        body = tk.Label(box, text='等待回合画面…', bg=DARK, fg=WHITE, font=font_body,
                        justify='left', anchor='nw')
        body.pack(fill='both', expand=True, padx=8, pady=(1, 4))
        panels.append((box, body))

    state = {'viewer': 0, 'rect': None, 'count': 0}

    def layout(rect, count):
        if rect is None:
            root.geometry('1x1+0+0')
            return
        x, y, width, height = rect
        root.geometry(f'{width}x{height}+{x}+{y}')
        _place_window(overlay_hwnd, rect)
        margin = 10
        gap = 8
        top_h = 62
        panel_h = 152
        count = max(1, min(3, count or 3))
        top.place(x=margin, y=8, width=width - 2 * margin, height=top_h)
        avail = width - 2 * margin - gap * (count - 1)
        col_w = max(180, avail / count)
        for index, (box, _) in enumerate(panels):
            if index < count:
                px = margin + index * (col_w + gap)
                box.place(x=int(px), y=height - panel_h - 10, width=int(col_w), height=panel_h)
                box.lift()
            else:
                box.place_forget()

    def sync_window(force=False):
        hwnd = state['viewer']
        if not hwnd or not user32.IsWindow(hwnd):
            hwnd = _find_viewer()
            state['viewer'] = hwnd
        if not hwnd or user32.IsIconic(hwnd):
            if state['rect'] is not None or force:
                state['rect'] = None
                layout(None, state['count'])
            return
        rect = _client_rect(hwnd)
        if rect != state['rect'] or force:
            state['rect'] = rect
            layout(rect, state['count'])

    def poll():
        if stop_event.is_set():
            root.destroy()
            return
        latest = None
        try:
            while True:
                latest = inbox.get_nowait()
                if latest is None:
                    root.destroy()
                    return
        except queue.Empty:
            pass
        if latest is not None:
            title_label.config(text=latest.get('title', 'V8_Bird_R2'))
            status_label.config(text=latest.get('status', ''))
            count = int(latest.get('count', len(latest.get('panels', []))) or 1)
            texts = latest.get('panels', [])
            for index, (_, body) in enumerate(panels):
                body.config(text=texts[index] if index < len(texts) else '等待回合画面…')
            state['count'] = count
            layout(state['rect'], count)
        sync_window()
        root.after(100, poll)

    sync_window(force=True)
    root.after(100, poll)
    try:
        root.mainloop()
    except Exception:
        log.exception('Chinese HUD overlay loop failed')
