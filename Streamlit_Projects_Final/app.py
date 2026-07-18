import streamlit as st
import json
import os
import random
import string
import math
from datetime import datetime, timedelta
import hashlib
import requests

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────────────────────────
# Config & Shared Setup
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

def load_json(name, default):
    path = os.path.join(DATA_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default

def save_json(name, data):
    path = os.path.join(DATA_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

# ─────────────────────────────────────────────────────────────────────────────
# Shared CSS
# ─────────────────────────────────────────────────────────────────────────────
SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --purple: #7c3aed;
    --purple-light: #a78bfa;
    --purple-dark: #5b21b6;
    --green: #10b981;
    --amber: #f59e0b;
    --blue: #3b82f6;
    --red: #ef4444;
    --bg: #FFF8F0;
    --card: #ffffff;
    --border: #e5e7eb;
    --text: #1f2937;
    --text-muted: #6b7280;
}

.stApp {
    background: linear-gradient(135deg, #FFF8F0 0%, #fdf2f8 50%, #f0f9ff 100%);
    font-family: 'Inter', sans-serif;
    color: var(--text);
}

/* Hide Streamlit chrome */
#MainMenu, header, footer, .stDeployButton {display: none !important;}
.block-container {padding-top: 1rem !important; padding-bottom: 1rem !important;}
div[data-testid="stSidebar"] {background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); color: white;}
div[data-testid="stSidebar"] .stMarkdown {color: white;}

/* Sidebar title gradient */
.sidebar-title {
    font-size: 28px;
    font-weight: 800;
    background: linear-gradient(135deg, #c4b5fd 0%, #f9a8d4 50%, #fde68a 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 12px;
    text-align: center;
}

/* Big tabs */
.stTabs [data-baseweb="tab-list"] {gap: 4px; padding: 4px;}
.stTabs [data-baseweb="tab"] {
    font-size: 16px; font-weight: 600; padding: 10px 24px; border-radius: 10px;
    background: transparent; color: var(--text-muted); border: 2px solid transparent;
    transition: all 0.3s ease;
}
.stTabs [aria-selected="true"] {
    background: var(--purple) !important; color: white !important;
    border-color: var(--purple) !important; box-shadow: 0 4px 15px rgba(124,58,237,0.3);
}
.stTabs [data-baseweb="tab-highlight"] {display: none;}
.stTabs [data-baseweb="tab-border"] {display: none;}

/* Stat cards */
.stat-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px; margin-bottom: 20px;}
.stat-card {
    background: white; border-radius: 14px; padding: 20px; border: 1px solid var(--border);
    box-shadow: 0 2px 8px rgba(0,0,0,0.04); text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stat-card:hover {transform: translateY(-3px); box-shadow: 0 8px 25px rgba(0,0,0,0.08);}
.stat-label {font-size: 12px; text-transform: uppercase; letter-spacing: 1px; color: var(--text-muted); margin-bottom: 6px;}
.stat-value {font-size: 28px; font-weight: 700;}
.stat-value.purple {color: var(--purple);}
.stat-value.green {color: var(--green);}
.stat-value.amber {color: var(--amber);}
.stat-value.blue {color: var(--blue);}
.stat-value.red {color: var(--red);}

/* Glass cards */
.glass-card {
    background: white; border: 1px solid var(--border); border-radius: 14px; padding: 18px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04); margin-bottom: 12px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.glass-card:hover {transform: translateY(-2px); box-shadow: 0 8px 25px rgba(0,0,0,0.08);}

/* Buttons */
.stButton > button {
    background: white !important; color: var(--purple) !important; border: 2px solid var(--purple) !important;
    border-radius: 10px !important; font-weight: 600 !important; padding: 8px 24px !important;
    transition: all 0.3s ease !important; font-family: 'Inter', sans-serif !important;
}
.stButton > button:hover {
    background: var(--purple) !important; color: white !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}
.stButton > button:active, .stButton > button:focus {
    background: var(--purple-dark) !important; color: white !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}

/* Primary button variant */
div[data-testid="stForm"] .stButton > button,
button[kind="primary"],
.stDownloadButton > button {
    background: linear-gradient(135deg, var(--purple) 0%, var(--purple-dark) 100%) !important;
    color: white !important; border: none !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}
div[data-testid="stForm"] .stButton > button:hover,
button[kind="primary"]:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, var(--purple-dark) 0%, #4c1d95 100%) !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.4) !important;
}

/* Inputs */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stNumberInput > div > div > input,
.stSelectbox > div > div,
.stDateInput > div > div > div {
    border-radius: 10px !important; border: 1.5px solid var(--border) !important;
    font-family: 'Inter', sans-serif !important; transition: border-color 0.3s ease !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus,
.stNumberInput > div > div > input:focus {
    border-color: var(--purple) !important; box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
}

/* Slider */
.stSlider > div > div > div > div {background: var(--purple) !important;}

/* Section labels */
.section-label {
    font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600;
    color: var(--text-muted); padding-bottom: 8px; border-bottom: 2px solid var(--border);
    margin: 20px 0 16px 0; display: block;
}

/* Badges */
.badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 600;
}
.badge-red {background: #fef2f2; color: #dc2626; border: 1px solid #fecaca;}
.badge-amber {background: #fffbeb; color: #d97706; border: 1px solid #fed7aa;}
.badge-green {background: #f0fdf4; color: #16a34a; border: 1px solid #bbf7d0;}
.badge-blue {background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe;}
.badge-purple {background: #faf5ff; color: #7c3aed; border: 1px solid #ddd6fe;}

/* Category tags */
.category-tag {
    display: inline-block; background: #eff6ff; color: #2563eb; padding: 3px 10px;
    border-radius: 8px; font-size: 11px; font-weight: 500; border: 1px solid #bfdbfe;
}

/* Progress bar */
.progress-bar-bg {
    background: #e5e7eb; border-radius: 10px; height: 10px; overflow: hidden; margin-top: 8px;
}
.progress-bar-fill {
    height: 100%; border-radius: 10px;
    background: linear-gradient(90deg, var(--purple) 0%, var(--purple-light) 100%);
    transition: width 0.5s ease;
}

/* Forms */
.form-card {
    background: white; border: 1px solid var(--border); border-radius: 12px; padding: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

/* Empty state */
.empty-state {
    text-align: center; padding: 50px 20px; color: var(--text-muted);
}
.empty-state-icon {
    font-size: 48px; margin-bottom: 12px; animation: bounce 1s ease infinite;
}

/* Divider */
.sidebar-divider {
    border: none; border-top: 1px solid rgba(255,255,255,0.2); margin: 12px 0;
}

/* Animations */
@keyframes fadeSlideDown {
    from {opacity: 0; transform: translateY(-10px);}
    to {opacity: 1; transform: translateY(0);}
}
@keyframes bounce {
    0%, 100% {transform: translateY(0);}
    50% {transform: translateY(-8px);}
}

.fade-in {animation: fadeSlideDown 0.4s ease;}

/* Task row */
.task-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 16px; background: white; border: 1px solid var(--border);
    border-radius: 10px; margin-bottom: 8px; transition: transform 0.2s, box-shadow 0.2s;
}
.task-row:hover {transform: translateX(4px); box-shadow: 0 2px 8px rgba(0,0,0,0.05);}
.task-text {font-size: 15px; font-weight: 500;}
.task-text.done {text-decoration: line-through; color: var(--text-muted);}
.task-meta {display: flex; gap: 8px; align-items: center;}

/* Weather card */
.weather-card {
    background: white; border: 1px solid var(--border); border-radius: 14px; padding: 24px;
    text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.06);
    transition: transform 0.2s ease;
}
.weather-card:hover {transform: translateY(-4px);}

/* Big number */
.big-number {
    font-size: 42px; font-weight: 800; color: var(--purple);
    text-shadow: 0 2px 10px rgba(124,58,237,0.15);
}

/* File card */
.file-card {
    background: white; border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between;
    transition: transform 0.2s, box-shadow 0.2s;
}
.file-card:hover {transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.06);}

/* Password box */
.password-box {
    background: #1e1b4b; color: #c4b5fd; padding: 16px 20px; border-radius: 12px;
    font-family: 'Courier New', monospace; font-size: 18px; letter-spacing: 2px;
    word-break: break-all; border: 1px solid #312e81; text-align: center;
}

/* Strength bar */
.strength-bar-bg {background: #e5e7eb; border-radius: 10px; height: 12px; overflow: hidden;}
.strength-bar-fill {height: 100%; border-radius: 10px; transition: width 0.5s ease;}

/* Chart styling */
.stPlotlyChart, .st pyplot {border-radius: 12px; overflow: hidden;}
</style>
"""

st.set_page_config(page_title="DayFlow Suite", page_icon="✦", layout="wide")
st.markdown(SHARED_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">✦ DayFlow Suite</div>', unsafe_allow_html=True)
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    app_choice = st.radio(
        "Navigate to",
        ["DayFlow", "Weather Dashboard", "Expense Tracker", "Password Generator", "House Price Predictor"],
        label_visibility="collapsed"
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align:center;color:rgba(255,255,255,0.5);font-size:12px;">Built with Streamlit</p>',
        unsafe_allow_html=True
    )


# ═════════════════════════════════════════════════════════════════════════════
# APP 1 — DayFlow (Productivity)
# ═════════════════════════════════════════════════════════════════════════════
if app_choice == "DayFlow":
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("# ✦ DayFlow")
    st.markdown('*<span style="color:#6b7280;">Your all-in-one productivity hub</span>*', unsafe_allow_html=True)

    tasks = load_json("dayflow_tasks", [])
    notes = load_json("dayflow_notes", [])
    certs = load_json("dayflow_certs", [])

    tab1, tab2, tab3, tab4 = st.tabs(["To-Do List", "Notes & PDFs", "Certificates", "Break Time"])

    # ── To-Do List ──────────────────────────────────────────────────────────
    with tab1:
        total = len(tasks)
        done = sum(1 for t in tasks if t["done"])
        pending = total - done
        progress = (done / total * 100) if total > 0 else 0

        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-card"><div class="stat-label">Total</div><div class="stat-value purple">{total}</div></div>
            <div class="stat-card"><div class="stat-label">Done</div><div class="stat-value green">{done}</div></div>
            <div class="stat-card"><div class="stat-label">Pending</div><div class="stat-value amber">{pending}</div></div>
            <div class="stat-card"><div class="stat-label">Progress</div><div class="stat-value blue">{progress:.0f}%</div></div>
        </div>
        <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:{progress}%"></div></div>
        """, unsafe_allow_html=True)

        st.markdown('<span class="section-label">Add a task</span>', unsafe_allow_html=True)
        with st.form("add_task", clear_on_submit=True):
            cols = st.columns([3, 1, 1, 1])
            with cols[0]:
                task_text = st.text_input("Task", placeholder="What needs to be done?")
            with cols[1]:
                task_priority = st.selectbox("Priority", ["High", "Medium", "Low"], index=1)
            with cols[2]:
                task_category = st.selectbox("Category", ["Work", "Personal", "Health", "Learning", "Other"], index=0)
            with cols[3]:
                st.markdown("<br>", unsafe_allow_html=True)
                submitted = st.form_submit_button("Add Task", use_container_width=True, type="primary")
            if submitted and task_text.strip():
                tasks.append({
                    "id": hashlib.md5(f"{task_text}{datetime.now()}".encode()).hexdigest()[:8],
                    "text": task_text.strip(),
                    "priority": task_priority,
                    "category": task_category,
                    "done": False,
                    "created": datetime.now().isoformat()
                })
                save_json("dayflow_tasks", tasks)
                st.rerun()

        if not tasks:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">📋</div><p>No tasks yet. Add one above!</p></div>', unsafe_allow_html=True)
        else:
            pending_tasks = [t for t in tasks if not t["done"]]
            done_tasks = [t for t in tasks if t["done"]]

            if pending_tasks:
                st.markdown('<span class="section-label">Pending Tasks</span>', unsafe_allow_html=True)
                for t in pending_tasks:
                    p_color = {"High": "red", "Medium": "amber", "Low": "green"}.get(t["priority"], "blue")
                    c1, c2 = st.columns([6, 1])
                    with c1:
                        st.markdown(f"""
                        <div class="task-row">
                            <div><span class="task-text">{t['text']}</span></div>
                            <div class="task-meta">
                                <span class="category-tag">{t['category']}</span>
                                <span class="badge badge-{p_color}">{t['priority']}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        bc1, bc2 = st.columns(2)
                        with bc1:
                            if st.button("Done", key=f"done_{t['id']}", type="primary"):
                                t["done"] = True
                                save_json("dayflow_tasks", tasks)
                                st.rerun()
                        with bc2:
                            if st.button("Del", key=f"del_{t['id']}"):
                                tasks = [x for x in tasks if x["id"] != t["id"]]
                                save_json("dayflow_tasks", tasks)
                                st.rerun()

            if done_tasks:
                st.markdown('<span class="section-label">Completed</span>', unsafe_allow_html=True)
                for t in done_tasks:
                    c1, c2 = st.columns([6, 1])
                    with c1:
                        st.markdown(f"""
                        <div class="task-row" style="opacity:0.7;">
                            <div><span class="task-text done">{t['text']}</span></div>
                            <div class="task-meta"><span class="badge badge-green">Done</span></div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        bc1, bc2 = st.columns(2)
                        with bc1:
                            if st.button("Undo", key=f"undo_{t['id']}"):
                                t["done"] = False
                                save_json("dayflow_tasks", tasks)
                                st.rerun()
                        with bc2:
                            if st.button("Del", key=f"deldone_{t['id']}"):
                                tasks = [x for x in tasks if x["id"] != t["id"]]
                                save_json("dayflow_tasks", tasks)
                                st.rerun()

    # ── Notes & PDFs ────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<span class="section-label">Upload a Note</span>', unsafe_allow_html=True)
        with st.form("add_note", clear_on_submit=True):
            n1, n2 = st.columns([2, 1])
            with n1:
                note_title = st.text_input("Title", placeholder="Note title...")
            with n2:
                note_tag = st.text_input("Tag", placeholder="e.g. python, project")
            note_desc = st.text_area("Description", placeholder="Write something...", height=120)
            note_file = st.file_uploader("Attach PDF (optional)", type=["pdf"])
            note_submit = st.form_submit_button("Save Note", type="primary", use_container_width=True)
            if note_submit and note_title.strip():
                note_entry = {
                    "id": hashlib.md5(f"{note_title}{datetime.now()}".encode()).hexdigest()[:8],
                    "title": note_title.strip(),
                    "tag": note_tag.strip() if note_tag else "",
                    "description": note_desc,
                    "has_file": note_file is not None,
                    "file_name": note_file.name if note_file else None,
                    "created": datetime.now().isoformat()
                }
                if note_file:
                    file_path = os.path.join(DATA_DIR, f"note_{note_entry['id']}_{note_file.name}")
                    with open(file_path, "wb") as f:
                        f.write(note_file.getbuffer())
                    note_entry["file_path"] = file_path
                notes.append(note_entry)
                save_json("dayflow_notes", notes)
                st.rerun()

        search = st.text_input("Search notes...", placeholder="Search by title or tag", key="note_search")
        filtered_notes = notes
        if search:
            filtered_notes = [n for n in notes if search.lower() in n["title"].lower() or search.lower() in n.get("tag", "").lower()]

        if not filtered_notes:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">📝</div><p>No notes yet. Create one above!</p></div>', unsafe_allow_html=True)
        else:
            cols = st.columns(2)
            for idx, n in enumerate(filtered_notes):
                with cols[idx % 2]:
                    tag_badge = f'<span class="category-tag">{n["tag"]}</span> ' if n.get("tag") else ""
                    st.markdown(f"""
                    <div class="glass-card">
                        <div style="display:flex;justify-content:space-between;align-items:start;">
                            <div>
                                <div style="font-weight:600;font-size:16px;margin-bottom:4px;">{n['title']}</div>
                                {tag_badge}<span style="color:#9ca3af;font-size:12px;">{n['created'][:10]}</span>
                                <p style="margin-top:8px;color:#6b7280;font-size:14px;">{n.get('description','')[:120]}{'...' if len(n.get('description',''))>120 else ''}</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        if n.get("has_file") and n.get("file_path") and os.path.exists(n["file_path"]):
                            with open(n["file_path"], "rb") as f:
                                st.download_button("Download PDF", f, file_name=n["file_name"], key=f"dl_{n['id']}")
                        else:
                            st.caption("No file attached")
                    with bc2:
                        if st.button("Delete", key=f"delnote_{n['id']}"):
                            if n.get("file_path") and os.path.exists(n["file_path"]):
                                os.remove(n["file_path"])
                            notes = [x for x in notes if x["id"] != n["id"]]
                            save_json("dayflow_notes", notes)
                            st.rerun()

    # ── Certificates ────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<span class="section-label">Upload a Certificate</span>', unsafe_allow_html=True)
        with st.form("add_cert", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                cert_title = st.text_input("Certificate Title", placeholder="e.g. Python Bootcamp")
            with c2:
                cert_org = st.text_input("Organization", placeholder="e.g. Coursera")
            cert_date = st.date_input("Date Issued", value=datetime.now())
            cert_file = st.file_uploader("Upload Certificate", type=["pdf", "png", "jpg", "jpeg"])
            cert_submit = st.form_submit_button("Save Certificate", type="primary", use_container_width=True)
            if cert_submit and cert_title.strip():
                cert_entry = {
                    "id": hashlib.md5(f"{cert_title}{datetime.now()}".encode()).hexdigest()[:8],
                    "title": cert_title.strip(),
                    "org": cert_org.strip(),
                    "date": str(cert_date),
                    "has_file": cert_file is not None,
                    "file_name": cert_file.name if cert_file else None,
                    "file_type": cert_file.type if cert_file else None,
                    "created": datetime.now().isoformat()
                }
                if cert_file:
                    file_path = os.path.join(DATA_DIR, f"cert_{cert_entry['id']}_{cert_file.name}")
                    with open(file_path, "wb") as f:
                        f.write(cert_file.getbuffer())
                    cert_entry["file_path"] = file_path
                certs.append(cert_entry)
                save_json("dayflow_certs", certs)
                st.rerun()

        if not certs:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">🏆</div><p>No certificates yet. Upload one!</p></div>', unsafe_allow_html=True)
        else:
            cols = st.columns(2)
            for idx, cert in enumerate(certs):
                with cols[idx % 2]:
                    st.markdown(f"""
                    <div class="glass-card">
                        <div style="font-weight:600;font-size:16px;">🏆 {cert['title']}</div>
                        <div style="color:#6b7280;font-size:13px;margin-top:4px;">{cert['org']} &middot; {cert['date']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        if cert.get("has_file") and cert.get("file_path") and os.path.exists(cert["file_path"]):
                            with open(cert["file_path"], "rb") as f:
                                st.download_button("Download", f, file_name=cert["file_name"], key=f"dlcert_{cert['id']}")
                        else:
                            st.caption("No file")
                    with bc2:
                        if st.button("Delete", key=f"delcert_{cert['id']}"):
                            if cert.get("file_path") and os.path.exists(cert["file_path"]):
                                os.remove(cert["file_path"])
                            certs = [x for x in certs if x["id"] != cert["id"]]
                            save_json("dayflow_certs", certs)
                            st.rerun()

    # ── Break Time (Dino Game) ──────────────────────────────────────────────
    with tab4:
        st.markdown('<span class="section-label">Dino Runner</span>', unsafe_allow_html=True)
        st.markdown('<span style="color:#6b7280;">Press SPACE or tap to jump. Avoid the obstacles!</span>', unsafe_allow_html=True)

        dino_game_html = """
        <div id="game-container" style="width:100%;max-width:700px;margin:20px auto;">
            <canvas id="dinoCanvas" width="700" height="250" style="border:2px solid #e5e7eb;border-radius:12px;display:block;width:100%;background:#f9fafb;"></canvas>
            <div id="scoreDisplay" style="text-align:center;font-family:Inter,sans-serif;font-size:18px;font-weight:600;color:#7c3aed;margin-top:8px;">Score: 0</div>
        </div>
        <script>
        (function(){
            const canvas = document.getElementById('dinoCanvas');
            const ctx = canvas.getContext('2d');
            const W = 700, H = 250;
            const GROUND = H - 40;
            let dino = {x:60, y:GROUND, w:30, h:40, vy:0, jumping:false};
            let obstacles = [];
            let score = 0;
            let frame = 0;
            let gameOver = false;
            let speed = 3;

            function jump(){
                if(!dino.jumping && !gameOver){
                    dino.vy = -12;
                    dino.jumping = true;
                }
            }

            document.addEventListener('keydown', function(e){
                if(e.code==='Space'||e.code==='ArrowUp'){e.preventDefault();jump();}
            });
            canvas.addEventListener('click', jump);
            canvas.addEventListener('touchstart', function(e){e.preventDefault();jump();});

            function spawnObstacle(){
                let h = 25 + Math.random()*30;
                obstacles.push({x:W+10, y:GROUND+10-h, w:15+h*0.4, h:h});
            }

            function drawDino(){
                ctx.fillStyle = '#7c3aed';
                ctx.fillRect(dino.x, dino.y, dino.w, dino.h);
                // Eye
                ctx.fillStyle = 'white';
                ctx.fillRect(dino.x+20, dino.y+8, 6, 6);
                // Legs
                ctx.fillStyle = '#5b21b6';
                let legOffset = (frame % 20 < 10) ? 0 : 4;
                ctx.fillRect(dino.x+4, dino.y+dino.h, 8, 6+legOffset);
                ctx.fillRect(dino.x+18, dino.y+dino.h, 8, 6+6-legOffset);
            }

            function drawObstacle(o){
                ctx.fillStyle = '#ef4444';
                ctx.fillRect(o.x, o.y, o.w, o.h);
            }

            function update(){
                ctx.clearRect(0,0,W,H);
                // Ground
                ctx.fillStyle = '#e5e7eb';
                ctx.fillRect(0, GROUND+16, W, 4);
                // Dino
                dino.vy += 0.6;
                dino.y += dino.vy;
                if(dino.y >= GROUND){dino.y = GROUND; dino.vy = 0; dino.jumping = false;}
                drawDino();
                // Obstacles
                if(frame % 70 === 0) spawnObstacle();
                for(let i=obstacles.length-1;i>=0;i--){
                    obstacles[i].x -= speed;
                    drawObstacle(obstacles[i]);
                    if(obstacles[i].x + obstacles[i].w < 0){obstacles.splice(i,1);score++;}
                    // Collision
                    if(dino.x < obstacles[i].x+obstacles[i].w &&
                       dino.x+dino.w > obstacles[i].x &&
                       dino.y < obstacles[i].y+obstacles[i].h &&
                       dino.y+dino.h > obstacles[i].y){
                        gameOver = true;
                    }
                }
                document.getElementById('scoreDisplay').textContent = 'Score: ' + score;
                if(gameOver){
                    ctx.fillStyle = 'rgba(0,0,0,0.5)';
                    ctx.fillRect(0,0,W,H);
                    ctx.fillStyle = 'white';
                    ctx.font = 'bold 36px Inter, sans-serif';
                    ctx.textAlign = 'center';
                    ctx.fillText('Game Over!', W/2, H/2-10);
                    ctx.font = '18px Inter, sans-serif';
                    ctx.fillText('Score: '+score+'  |  Press SPACE to restart', W/2, H/2+25);
                    return;
                }
                frame++;
                if(frame%200===0) speed += 0.3;
                requestAnimationFrame(update);
            }

            document.addEventListener('keydown', function(e){
                if((e.code==='Space'||e.code==='ArrowUp') && gameOver){
                    e.preventDefault();
                    dino.y=GROUND; dino.vy=0; dino.jumping=false;
                    obstacles=[]; score=0; frame=0; gameOver=false; speed=3;
                    update();
                }
            });
            canvas.addEventListener('click', function(){
                if(gameOver){
                    dino.y=GROUND; dino.vy=0; dino.jumping=false;
                    obstacles=[]; score=0; frame=0; gameOver=false; speed=3;
                    update();
                }
            });
            update();
        })();
        </script>
        """
        st.components.v1.html(dino_game_html, height=330, scrolling=False)

    st.markdown('</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# APP 2 — Weather Dashboard
# ═════════════════════════════════════════════════════════════════════════════
elif app_choice == "Weather Dashboard":
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("# Weather Dashboard")
    st.markdown('*<span style="color:#6b7280;">Real-time weather data from OpenWeatherMap</span>*', unsafe_allow_html=True)

    saved_locations = load_json("weather_saved", [])

    WEATHER_API_KEY = "a086f79d5a8413ed4a79d869fbbc9b33"
    BASE_URL = "https://api.openweathermap.org/data/2.5"

    def get_weather_icon(code):
        if code >= 200 and code < 300: return "⛈️"
        if code >= 300 and code < 400: return "🌧️"
        if code >= 500 and code < 600: return "🌧️"
        if code >= 600 and code < 700: return "❄️"
        if code >= 700 and code < 800: return "🌫️"
        if code == 800: return "☀️"
        if code == 801: return "🌤️"
        if code == 802: return "⛅"
        return "☁️"

    def get_weather(city):
        try:
            resp = requests.get(
                f"{BASE_URL}/weather",
                params={"q": city, "appid": WEATHER_API_KEY, "units": "metric"},
                timeout=10
            )
            if resp.status_code == 200:
                d = resp.json()
                return {
                    "temp": round(d["main"]["temp"]),
                    "condition": d["weather"][0]["description"].title(),
                    "humidity": d["main"]["humidity"],
                    "wind": round(d["wind"]["speed"] * 3.6),
                    "feels_like": round(d["main"]["feels_like"]),
                    "pressure": d["main"]["pressure"],
                    "emoji": get_weather_icon(d["weather"][0]["id"]),
                    "city": d["name"],
                    "country": d["sys"]["country"],
                    "error": None,
                }
            elif resp.status_code == 404:
                return {"error": f"City '{city}' not found. Check the spelling and try again."}
            else:
                return {"error": f"API error ({resp.status_code}). Try again later."}
        except requests.RequestException:
            return {"error": "Network error. Check your internet connection."}

    def get_forecast(city):
        try:
            resp = requests.get(
                f"{BASE_URL}/forecast",
                params={"q": city, "appid": WEATHER_API_KEY, "units": "metric"},
                timeout=10
            )
            if resp.status_code == 200:
                data = resp.json()
                daily = {}
                for item in data["list"]:
                    date = item["dt_txt"].split(" ")[0]
                    if date not in daily:
                        daily[date] = {"temps": [], "icons": [], "conditions": [], "humidity": [], "wind": []}
                    daily[date]["temps"].append(item["main"]["temp"])
                    daily[date]["icons"].append(get_weather_icon(item["weather"][0]["id"]))
                    daily[date]["conditions"].append(item["weather"][0]["description"].title())
                    daily[date]["humidity"].append(item["main"]["humidity"])
                    daily[date]["wind"].append(round(item["wind"]["speed"] * 3.6))

                forecast = []
                today = datetime.now().date()
                day_names = {0: "Today", 1: "Tomorrow"}
                for i, (date_str, vals) in enumerate(list(daily.items())[:5]):
                    d = datetime.strptime(date_str, "%Y-%m-%d").date()
                    delta = (d - today).days
                    name = day_names.get(delta, d.strftime("%A"))
                    forecast.append({
                        "day": name,
                        "high": round(max(vals["temps"])),
                        "low": round(min(vals["temps"])),
                        "emoji": max(set(vals["icons"]), key=vals["icons"].count),
                        "condition": max(set(vals["conditions"]), key=vals["conditions"].count),
                        "humidity": round(sum(vals["humidity"]) / len(vals["humidity"])),
                        "wind": round(sum(vals["wind"]) / len(vals["wind"])),
                    })
                return {"data": forecast, "error": None}
            elif resp.status_code == 404:
                return {"data": [], "error": f"City '{city}' not found."}
            else:
                return {"data": [], "error": f"API error ({resp.status_code})."}
        except requests.RequestException:
            return {"data": [], "error": "Network error. Check your internet."}

    tab1, tab2, tab3 = st.tabs(["Current Weather", "5-Day Forecast", "Saved Locations"])

    with tab1:
        st.markdown('<span class="section-label">Current Weather</span>', unsafe_allow_html=True)
        w1, w2 = st.columns([3, 1])
        with w1:
            city = st.text_input("Enter city", placeholder="e.g. London, Tokyo, New York", key="weather_city")
        with w2:
            st.markdown("<br>", unsafe_allow_html=True)
            get_weather_btn = st.button("Get Weather", type="primary", use_container_width=True)

        if get_weather_btn and city.strip():
            w = get_weather(city)
            if w.get("error"):
                st.error(w["error"])
            else:
                st.markdown(f"""
                <div class="stat-grid">
                    <div class="stat-card"><div class="stat-label">Temperature</div><div class="stat-value purple">{w['temp']}°C</div></div>
                    <div class="stat-card"><div class="stat-label">Condition</div><div class="stat-value blue">{w['emoji']} {w['condition']}</div></div>
                    <div class="stat-card"><div class="stat-label">Humidity</div><div class="stat-value green">{w['humidity']}%</div></div>
                    <div class="stat-card"><div class="stat-label">Wind</div><div class="stat-value amber">{w['wind']} km/h</div></div>
                    <div class="stat-card"><div class="stat-label">Feels Like</div><div class="stat-value purple">{w['feels_like']}°C</div></div>
                    <div class="stat-card"><div class="stat-label">Pressure</div><div class="stat-value blue">{w['pressure']} hPa</div></div>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.markdown('<span class="section-label">5-Day Forecast</span>', unsafe_allow_html=True)
        fc_city = st.text_input("City for forecast", placeholder="e.g. London", key="fc_city")
        if st.button("Get Forecast", key="fc_btn", type="primary"):
            if fc_city.strip():
                result = get_forecast(fc_city)
                if result.get("error"):
                    st.error(result["error"])
                elif result["data"]:
                    cols = st.columns(5)
                    for i, f in enumerate(result["data"]):
                        with cols[i]:
                            st.markdown(f"""
                            <div class="weather-card">
                                <div style="font-size:12px;color:#9ca3af;text-transform:uppercase;font-weight:600;">{f['day']}</div>
                                <div style="font-size:40px;margin:8px 0;">{f['emoji']}</div>
                                <div style="font-size:11px;color:#6b7280;margin-bottom:8px;">{f['condition']}</div>
                                <div style="font-weight:700;font-size:18px;color:#7c3aed;">{f['high']}°</div>
                                <div style="font-weight:500;font-size:14px;color:#9ca3af;">{f['low']}°</div>
                                <div style="margin-top:8px;font-size:11px;color:#6b7280;">
                                    💧 {f['humidity']}% · 💨 {f['wind']} km/h
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

    with tab3:
        st.markdown('<span class="section-label">Saved Locations</span>', unsafe_allow_html=True)
        s1, s2 = st.columns([3, 1])
        with s1:
            save_city = st.text_input("Save a location", placeholder="e.g. Tokyo", key="save_city")
        with s2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Save Location", key="save_loc_btn", type="primary"):
                if save_city.strip() and save_city.lower() not in [l.lower() for l in saved_locations]:
                    saved_locations.append(save_city.strip())
                    save_json("weather_saved", saved_locations)
                    st.rerun()

        if not saved_locations:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">🌍</div><p>No saved locations yet</p></div>', unsafe_allow_html=True)
        else:
            for loc in saved_locations:
                w = get_weather(loc)
                if w.get("error"):
                    c1, c2 = st.columns([5, 1])
                    with c1:
                        st.warning(f"{loc}: {w['error']}")
                    with c2:
                        if st.button("Delete", key=f"delloca_{loc}"):
                            saved_locations = [l for l in saved_locations if l != loc]
                            save_json("weather_saved", saved_locations)
                            st.rerun()
                else:
                    c1, c2 = st.columns([5, 1])
                    with c1:
                        st.markdown(f"""
                        <div class="glass-card" style="display:flex;justify-content:space-between;align-items:center;">
                            <div>
                                <span style="font-size:20px;margin-right:8px;">{w['emoji']}</span>
                                <strong style="font-size:16px;">{w['city']}, {w['country']}</strong>
                                <span style="color:#6b7280;margin-left:8px;">{w['temp']}°C &middot; {w['condition']}</span>
                            </div>
                            <div style="display:flex;gap:16px;color:#6b7280;font-size:13px;">
                                <span>💧 {w['humidity']}%</span>
                                <span>💨 {w['wind']} km/h</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        if st.button("Delete", key=f"delloca_{loc}"):
                            saved_locations = [l for l in saved_locations if l != loc]
                            save_json("weather_saved", saved_locations)
                            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# APP 3 — Expense Tracker
# ═════════════════════════════════════════════════════════════════════════════
elif app_choice == "Expense Tracker":
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("# Expense Tracker")
    st.markdown('*<span style="color:#6b7280;">Track every penny with ease</span>*', unsafe_allow_html=True)

    expenses = load_json("expenses", [])
    CATEGORIES = ["Food", "Transport", "Entertainment", "Shopping", "Bills", "Health", "Education", "Other"]
    CAT_COLORS = {
        "Food": "🟢", "Transport": "🔵", "Entertainment": "🟣", "Shopping": "🟡",
        "Bills": "🔴", "Health": "💗", "Education": "📘", "Other": "⚪"
    }

    tab1, tab2, tab3 = st.tabs(["Add Expense", "Dashboard", "History"])

    with tab1:
        st.markdown('<span class="section-label">New Expense</span>', unsafe_allow_html=True)
        with st.form("add_expense", clear_on_submit=True):
            e1, e2 = st.columns(2)
            with e1:
                exp_amount = st.number_input("Amount", min_value=0.0, step=0.01, format="%.2f", placeholder="0.00")
            with e2:
                exp_category = st.selectbox("Category", CATEGORIES)
            exp_desc = st.text_input("Description", placeholder="What was this expense for?")
            exp_date = st.date_input("Date", value=datetime.now())
            exp_submit = st.form_submit_button("Add Expense", type="primary", use_container_width=True)
            if exp_submit and exp_amount > 0:
                expenses.append({
                    "id": hashlib.md5(f"{exp_amount}{datetime.now()}".encode()).hexdigest()[:8],
                    "amount": exp_amount,
                    "category": exp_category,
                    "description": exp_desc.strip(),
                    "date": str(exp_date),
                    "created": datetime.now().isoformat()
                })
                save_json("expenses", expenses)
                st.rerun()

    with tab2:
        st.markdown('<span class="section-label">Expense Overview</span>', unsafe_allow_html=True)
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        week_start = (now - timedelta(days=now.weekday())).strftime("%Y-%m-%d")
        month_str = now.strftime("%Y-%m")

        total_amount = sum(e["amount"] for e in expenses)
        today_amount = sum(e["amount"] for e in expenses if e["date"] == today_str)
        week_amount = sum(e["amount"] for e in expenses if e["date"] >= week_start)
        month_amount = sum(e["amount"] for e in expenses if e["date"].startswith(month_str))

        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-card"><div class="stat-label">Total Spent</div><div class="stat-value purple">${total_amount:,.2f}</div></div>
            <div class="stat-card"><div class="stat-label">Today</div><div class="stat-value green">${today_amount:,.2f}</div></div>
            <div class="stat-card"><div class="stat-label">This Week</div><div class="stat-value amber">${week_amount:,.2f}</div></div>
            <div class="stat-card"><div class="stat-label">This Month</div><div class="stat-value blue">${month_amount:,.2f}</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<span class="section-label">By Category</span>', unsafe_allow_html=True)
        if expenses:
            cat_totals = {}
            for e in expenses:
                cat_totals[e["category"]] = cat_totals.get(e["category"], 0) + e["amount"]
            sorted_cats = sorted(cat_totals.items(), key=lambda x: -x[1])
            max_val = max(cat_totals.values()) if cat_totals else 1
            for cat, amt in sorted_cats:
                pct = amt / max_val * 100
                st.markdown(f"""
                <div style="margin-bottom:12px;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                        <span style="font-weight:600;font-size:14px;">{CAT_COLORS.get(cat,'')} {cat}</span>
                        <span style="color:#6b7280;font-size:14px;">${amt:,.2f}</span>
                    </div>
                    <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:{pct}%"></div></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">💸</div><p>No expenses yet. Start tracking!</p></div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<span class="section-label">Expense History</span>', unsafe_allow_html=True)
        cat_filter = st.selectbox("Filter by category", ["All"] + CATEGORIES, key="hist_filter")
        filtered = expenses
        if cat_filter != "All":
            filtered = [e for e in expenses if e["category"] == cat_filter]

        if not filtered:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">📋</div><p>No expenses to show</p></div>', unsafe_allow_html=True)
        else:
            for e in reversed(filtered):
                c1, c2 = st.columns([5, 1])
                with c1:
                    badge_class = {
                        "Food": "badge-green", "Transport": "badge-blue", "Entertainment": "badge-purple",
                        "Shopping": "badge-amber", "Bills": "badge-red", "Health": "badge-blue",
                        "Education": "badge-purple", "Other": "badge-blue"
                    }.get(e["category"], "badge-blue")
                    st.markdown(f"""
                    <div class="glass-card" style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <div style="font-weight:700;font-size:18px;color:#7c3aed;">${e['amount']:,.2f}</div>
                            <div style="color:#6b7280;font-size:13px;">{e.get('description','No description')}</div>
                        </div>
                        <div style="text-align:right;">
                            <span class="badge {badge_class}">{e['category']}</span>
                            <div style="color:#9ca3af;font-size:11px;margin-top:4px;">{e['date']}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    if st.button("Delete", key=f"delexp_{e['id']}"):
                        expenses = [x for x in expenses if x["id"] != e["id"]]
                        save_json("expenses", expenses)
                        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# APP 4 — Password Generator
# ═════════════════════════════════════════════════════════════════════════════
elif app_choice == "Password Generator":
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("# Password Generator")
    st.markdown('*<span style="color:#6b7280;">Generate & store secure passwords</span>*', unsafe_allow_html=True)

    saved_passwords = load_json("passwords", [])

    def calc_strength(password):
        score = 0
        if len(password) >= 8: score += 1
        if len(password) >= 16: score += 1
        if len(password) >= 24: score += 1
        if any(c.isupper() for c in password): score += 1
        if any(c.islower() for c in password): score += 1
        if any(c.isdigit() for c in password): score += 1
        if any(c in string.punctuation for c in password): score += 1
        if len(password) >= 12 and score >= 4: score += 1
        if score <= 2: return ("Weak", "#ef4444", score/8*100)
        if score <= 4: return ("Fair", "#f59e0b", score/8*100)
        if score <= 6: return ("Strong", "#10b981", score/8*100)
        return ("Very Strong", "#7c3aed", min(score/8*100, 100))

    def calc_entropy(password):
        charset = 0
        if any(c.islower() for c in password): charset += 26
        if any(c.isupper() for c in password): charset += 26
        if any(c.isdigit() for c in password): charset += 10
        if any(c in string.punctuation for c in password): charset += 32
        if charset == 0: return 0
        return len(password) * math.log2(charset)

    tab1, tab2, tab3 = st.tabs(["Generate", "Strength Analyzer", "Saved"])

    with tab1:
        st.markdown('<span class="section-label">Generate a Password</span>', unsafe_allow_html=True)
        with st.form("gen_form"):
            g1, g2 = st.columns(2)
            with g1:
                pw_length = st.slider("Password Length", 8, 64, 20)
            with g2:
                st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                use_upper = st.checkbox("Uppercase (A-Z)", value=True)
            with c2:
                use_lower = st.checkbox("Lowercase (a-z)", value=True)
            with c3:
                use_digits = st.checkbox("Digits (0-9)", value=True)
            with c4:
                use_special = st.checkbox("Symbols (!@#$)", value=True)
            gen_btn = st.form_submit_button("Generate Password", type="primary", use_container_width=True)

        if gen_btn:
            pool = ""
            if use_lower: pool += string.ascii_lowercase
            if use_upper: pool += string.ascii_uppercase
            if use_digits: pool += string.digits
            if use_special: pool += string.punctuation
            if not pool:
                st.warning("Select at least one character type.")
            else:
                generated = "".join(random.choice(pool) for _ in range(pw_length))
                strength_label, strength_color, strength_pct = calc_strength(generated)
                entropy = calc_entropy(generated)
                st.markdown(f'<div class="password-box">{generated}</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div style="margin-top:12px;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                        <span style="font-weight:600;">Strength: <span style="color:{strength_color};">{strength_label}</span></span>
                        <span style="color:#6b7280;">Entropy: {entropy:.1f} bits</span>
                    </div>
                    <div class="strength-bar-bg"><div class="strength-bar-fill" style="width:{strength_pct}%;background:{strength_color};"></div></div>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.markdown('<span class="section-label">Analyze Password Strength</span>', unsafe_allow_html=True)
        analyze_pw = st.text_input("Paste a password", type="password", key="analyze_pw")
        if st.button("Analyze", type="primary", key="analyze_btn"):
            if analyze_pw:
                strength_label, strength_color, strength_pct = calc_strength(analyze_pw)
                entropy = calc_entropy(analyze_pw)
                upper_count = sum(1 for c in analyze_pw if c.isupper())
                lower_count = sum(1 for c in analyze_pw if c.islower())
                digit_count = sum(1 for c in analyze_pw if c.isdigit())
                special_count = sum(1 for c in analyze_pw if c in string.punctuation)

                st.markdown(f"""
                <div class="password-box">{analyze_pw}</div>
                <div style="margin-top:16px;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                        <span style="font-weight:600;">Strength: <span style="color:{strength_color};">{strength_label}</span></span>
                        <span style="color:#6b7280;">Entropy: {entropy:.1f} bits</span>
                    </div>
                    <div class="strength-bar-bg"><div class="strength-bar-fill" style="width:{strength_pct}%;background:{strength_color};"></div></div>
                </div>
                <div class="stat-grid" style="margin-top:16px;">
                    <div class="stat-card"><div class="stat-label">Length</div><div class="stat-value purple">{len(analyze_pw)}</div></div>
                    <div class="stat-card"><div class="stat-label">Uppercase</div><div class="stat-value green">{upper_count}</div></div>
                    <div class="stat-card"><div class="stat-label">Lowercase</div><div class="stat-value blue">{lower_count}</div></div>
                    <div class="stat-card"><div class="stat-label">Digits</div><div class="stat-value amber">{digit_count}</div></div>
                    <div class="stat-card"><div class="stat-label">Symbols</div><div class="stat-value red">{special_count}</div></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("Enter a password to analyze.")

    with tab3:
        st.markdown('<span class="section-label">Saved Passwords</span>', unsafe_allow_html=True)
        with st.form("save_pw_form", clear_on_submit=True):
            sp1, sp2 = st.columns([2, 1])
            with sp1:
                pw_to_save = st.text_input("Password", type="password", key="pw_save")
            with sp2:
                pw_label = st.text_input("Label", placeholder="e.g. Gmail", key="pw_label")
            pw_save_btn = st.form_submit_button("Save", type="primary", use_container_width=True)
            if pw_save_btn and pw_to_save and pw_label.strip():
                saved_passwords.append({
                    "id": hashlib.md5(f"{pw_label}{datetime.now()}".encode()).hexdigest()[:8],
                    "label": pw_label.strip(),
                    "password": pw_to_save,
                    "created": datetime.now().isoformat()
                })
                save_json("passwords", saved_passwords)
                st.rerun()

        if not saved_passwords:
            st.markdown('<div class="empty-state"><div class="empty-state-icon">🔐</div><p>No saved passwords yet</p></div>', unsafe_allow_html=True)
        else:
            for pw in saved_passwords:
                strength_label, strength_color, _ = calc_strength(pw["password"])
                masked = "•" * min(len(pw["password"]), 16)
                c1, c2 = st.columns([5, 1])
                with c1:
                    st.markdown(f"""
                    <div class="glass-card" style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <div style="font-weight:600;font-size:15px;">{pw['label']}</div>
                            <div style="color:#9ca3af;font-family:monospace;font-size:13px;">{masked}</div>
                        </div>
                        <span class="badge" style="background:{strength_color}22;color:{strength_color};border:1px solid {strength_color}44;">{strength_label}</span>
                    </div>
                    """, unsafe_allow_html=True)
                bc1, bc2 = st.columns(2)
                with bc1:
                    st.code(pw["password"], language=None)
                with bc2:
                    if st.button("Delete", key=f"delpw_{pw['id']}"):
                        saved_passwords = [p for p in saved_passwords if p["id"] != pw["id"]]
                        save_json("passwords", saved_passwords)
                        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# APP 5 — House Price Predictor
# ═════════════════════════════════════════════════════════════════════════════
elif app_choice == "House Price Predictor":
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("# House Price Predictor")
    st.markdown('*<span style="color:#6b7280;">ML-powered property valuation</span>*', unsafe_allow_html=True)

    @st.cache_resource
    def train_model():
        np.random.seed(42)
        n = 500
        locations = {"Downtown": 0, "Suburb": 1, "Rural": 2, "Urban": 3, "Coastal": 4}
        conditions = {"Excellent": 0, "Good": 1, "Fair": 2, "Poor": 3}

        sqft = np.random.randint(600, 4500, n).astype(float)
        bedrooms = np.random.randint(1, 7, n).astype(float)
        bathrooms = np.random.randint(1, 5, n).astype(float)
        age = np.random.randint(0, 80, n).astype(float)
        loc_idx = np.random.randint(0, len(locations), n).astype(float)
        cond_idx = np.random.randint(0, len(conditions), n).astype(float)

        price = (
            150 * sqft
            + 25000 * bedrooms
            + 35000 * bathrooms
            - 800 * age
            + 40000 * loc_idx
            - 20000 * cond_idx
            + np.random.normal(0, 25000, n)
        )
        price = np.maximum(price, 50000)

        X = np.column_stack([sqft, bedrooms, bathrooms, age, loc_idx, cond_idx])
        y = price

        model = LinearRegression()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        df = pd.DataFrame({
            "Sqft": sqft.astype(int),
            "Bedrooms": bedrooms.astype(int),
            "Bathrooms": bathrooms.astype(int),
            "Age": age.astype(int),
            "Location": [list(locations.keys())[int(i)] for i in loc_idx],
            "Condition": [list(conditions.keys())[int(i)] for i in cond_idx],
            "Price": price.astype(int),
        })

        return model, r2, mae, rmse, df, locations, conditions

    model, r2, mae, rmse, df, locations, conditions = train_model()
    feature_names = ["Sqft", "Bedrooms", "Bathrooms", "Age", "Location", "Condition"]

    tab1, tab2, tab3 = st.tabs(["Predict", "Model Info", "Data Explorer"])

    with tab1:
        st.markdown('<span class="section-label">Enter Property Details</span>', unsafe_allow_html=True)
        with st.form("predict_form"):
            p1, p2 = st.columns(2)
            with p1:
                sqft_input = st.number_input("Square Footage", min_value=500, max_value=10000, value=1800, step=50)
                bedrooms_input = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
                bathrooms_input = st.number_input("Bathrooms", min_value=1, max_value=8, value=2)
            with p2:
                age_input = st.number_input("Property Age (years)", min_value=0, max_value=100, value=10)
                location_input = st.selectbox("Location", list(locations.keys()))
                condition_input = st.selectbox("Condition", list(conditions.keys()))
            predict_btn = st.form_submit_button("Predict Price", type="primary", use_container_width=True)

        if predict_btn:
            X_new = np.array([[
                sqft_input, bedrooms_input, bathrooms_input, age_input,
                locations[location_input], conditions[condition_input]
            ]])
            predicted_price = model.predict(X_new)[0]

            st.markdown(f"""
            <div class="stat-grid">
                <div class="stat-card" style="background:linear-gradient(135deg,#faf5ff,#f0f9ff);border:2px solid #ddd6fe;">
                    <div class="stat-label">Estimated Price</div>
                    <div class="big-number">${predicted_price:,.0f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            coeffs = model.coef_
            feature_labels = ["Sqft", "Bedrooms", "Bathrooms", "Age", "Location", "Condition"]
            st.markdown('<span class="section-label">Feature Importance (Coefficients)</span>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ['#7c3aed', '#10b981', '#3b82f6', '#f59e0b', '#ef4444', '#6366f1']
            bars = ax.barh(feature_labels, coeffs, color=colors, edgecolor='white', linewidth=0.5)
            ax.set_xlabel("Coefficient Value", fontsize=12)
            ax.set_title("Feature Contribution", fontsize=14, fontweight='bold', color='#1f2937')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(colors='#6b7280')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    with tab2:
        st.markdown('<span class="section-label">Model Performance</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-card"><div class="stat-label">R² Score</div><div class="stat-value purple">{r2:.4f}</div></div>
            <div class="stat-card"><div class="stat-label">MAE</div><div class="stat-value green">${mae:,.0f}</div></div>
            <div class="stat-card"><div class="stat-label">RMSE</div><div class="stat-value amber">${rmse:,.0f}</div></div>
            <div class="stat-card"><div class="stat-label">Training Size</div><div class="stat-value blue">400</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<span class="section-label">Coefficient Analysis</span>', unsafe_allow_html=True)
        coeff_df = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": model.coef_
        }).sort_values("Coefficient", ascending=False)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.barh(coeff_df["Feature"], coeff_df["Coefficient"], color=['#10b981' if v > 0 else '#ef4444' for v in coeff_df["Coefficient"]], edgecolor='white')
        ax2.set_xlabel("Coefficient", fontsize=12)
        ax2.set_title("Linear Regression Coefficients", fontsize=14, fontweight='bold', color='#1f2937')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.tick_params(colors='#6b7280')
        ax2.axvline(x=0, color='#d1d5db', linestyle='--')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        st.markdown('<span class="section-label">How It Works</span>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <p>This model uses <strong>Linear Regression</strong> trained on <strong>500 synthetic property records</strong>.</p>
            <p style="margin-top:8px;"><strong>Key findings:</strong></p>
            <ul style="color:#6b7280;line-height:1.8;">
                <li><strong>Square footage</strong> is the strongest positive predictor</li>
                <li><strong>Location</strong> adds significant value (Downtown > Suburb > Rural)</li>
                <li><strong>Property age</strong> has a negative effect (older = less value)</li>
                <li><strong>Condition</strong> matters but less than size and location</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        st.markdown('<span class="section-label">Dataset Explorer</span>', unsafe_allow_html=True)
        st.markdown(f"*Showing {len(df)} synthetic records*")

        with st.expander("View Sample Data", expanded=False):
            st.dataframe(df.head(50), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Price by Location**", unsafe_allow_html=True)
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            loc_prices = df.groupby("Location")["Price"].mean().sort_values(ascending=True)
            colors_loc = ['#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#7c3aed']
            ax3.barh(loc_prices.index, loc_prices.values, color=colors_loc[:len(loc_prices)], edgecolor='white')
            ax3.set_xlabel("Avg Price ($)", fontsize=11)
            ax3.set_title("Average Price by Location", fontsize=13, fontweight='bold', color='#1f2937')
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
            ax3.tick_params(colors='#6b7280')
            ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close()

        with c2:
            st.markdown("**Sqft vs Price**", unsafe_allow_html=True)
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            loc_colors = {'Downtown': '#7c3aed', 'Suburb': '#10b981', 'Rural': '#f59e0b', 'Urban': '#3b82f6', 'Coastal': '#ef4444'}
            for loc in df["Location"].unique():
                subset = df[df["Location"] == loc]
                ax4.scatter(subset["Sqft"], subset["Price"], alpha=0.5, s=30, label=loc, color=loc_colors.get(loc, '#6b7280'))
            ax4.set_xlabel("Square Footage", fontsize=11)
            ax4.set_ylabel("Price ($)", fontsize=11)
            ax4.set_title("Square Footage vs Price", fontsize=13, fontweight='bold', color='#1f2937')
            ax4.spines['top'].set_visible(False)
            ax4.spines['right'].set_visible(False)
            ax4.tick_params(colors='#6b7280')
            ax4.legend(fontsize=9, framealpha=0.5)
            ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

    st.markdown('</div>', unsafe_allow_html=True)
