
import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vision.video_detector import VideoDetector
from src.analysis.risk_assessor import RiskAssessor
from src.analysis.report_writer import ReportWriter

MODEL_PATH = ROOT / "models" / "best.pt"
OUTPUT_DIR = ROOT / "outputs" / "video_predictions"
REPORT_DIR = ROOT / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Sentinel AI | Exam Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "assessment": None,
    "annotated_video_path": None,
    "report_paths": None,
    "video_name": None,
    "incidents": None,
    "analysis_complete": False,
    "page": "Overview"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #090d18;
    color: #e8edf7;
}

[data-testid="stHeader"] {
    background: rgba(9,13,24,0.95);
}

[data-testid="stSidebar"] {
    background: #0d1423;
    border-right: 1px solid #202b40;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f1f5ff !important;
    letter-spacing: -0.5px;
}

p, label, span {
    color: #b8c3d8;
}

.hero {
    background: linear-gradient(120deg, #141f37, #10182a 65%, #172441);
    border: 1px solid #293958;
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 31px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 7px;
}

.hero-subtitle {
    font-size: 14px;
    color: #9eacc6;
}

.eyebrow {
    color: #8da9ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.section-label {
    font-size: 19px;
    font-weight: 700;
    color: #edf2ff;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #151f32, #111a2b);
    border: 1px solid #263650;
    padding: 19px;
    border-radius: 15px;
    min-height: 125px;
}

.metric-label {
    font-size: 12px;
    color: #91a1bc;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: #ffffff;
    margin-top: 9px;
}

.metric-caption {
    font-size: 11px;
    color: #8293af;
    margin-top: 5px;
}

.panel {
    background: #111a2b;
    border: 1px solid #263650;
    border-radius: 16px;
    padding: 20px;
}

.panel-title {
    font-size: 16px;
    color: #edf2ff;
    font-weight: 700;
    margin-bottom: 12px;
}

.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #32d6a0;
    margin-right: 8px;
}

.sidebar-brand {
    font-size: 23px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
}

.sidebar-tag {
    color: #8293af;
    font-size: 11px;
    letter-spacing: 1.5px;
}

div.stButton > button {
    background: linear-gradient(100deg, #536dfe, #795cf6);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 700;
}

div.stButton > button:hover {
    border: 1px solid #9a9cff;
    color: white;
    background: #5b6df6;
}

div[data-testid="stFileUploader"] {
    background: #111a2b;
    border: 1px dashed #435477;
    border-radius: 14px;
    padding: 14px;
}

div[data-testid="stMetric"] {
    background: #151f32;
    border: 1px solid #263650;
    border-radius: 13px;
    padding: 16px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263650;
    border-radius: 12px;
}

hr {
    border-color: #263650;
}

.small-note {
    color: #8293af;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_duration(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if fps <= 0:
        raise ValueError("Invalid video FPS.")

    return round(frames / fps, 2)


def clear_results():
    for key in [
        "assessment",
        "annotated_video_path",
        "report_paths",
        "video_name",
        "incidents"
    ]:
        st.session_state[key] = None

    st.session_state.analysis_complete = False


def metric_card(label, value, caption):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def risk_color(level):
    return {
        "Low": "#27d6a0",
        "Medium": "#ffbd59",
        "High": "#ff6177"
    }.get(level, "#8da9ff")


def risk_gauge(score, level):
    color = risk_color(level)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={
            "suffix": " / 100",
            "font": {"size": 32, "color": "#ffffff"}
        },
        title={
            "text": f"<b>{level.upper()} RISK</b>",
            "font": {"size": 16, "color": color}
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#8795af",
                "tickfont": {"color": "#8795af"}
            },
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#111a2b",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 20], "color": "#173a39"},
                {"range": [20, 50], "color": "#42351f"},
                {"range": [50, 100], "color": "#48252e"}
            ]
        }
    ))

    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="#111a2b",
        font_color="#ffffff"
    )

    return fig


def chart_layout(fig, height=300):
    fig.update_layout(
        height=height,
        paper_bgcolor="#111a2b",
        plot_bgcolor="#111a2b",
        font_color="#dce5f5",
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(font=dict(color="#dce5f5")),
        xaxis=dict(gridcolor="#263650"),
        yaxis=dict(gridcolor="#263650")
    )
    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">◈ SENTINEL AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-tag">EXAM INTELLIGENCE PLATFORM</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("##### WORKSPACE")

    pages = [
        "Overview",
        "Video Analysis",
        "Detection Insights",
        "Reports"
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        index=pages.index(st.session_state.page)
        if st.session_state.page in pages else 0
    )

    st.session_state.page = selected_page

    st.markdown("---")

    st.markdown("##### SYSTEM STATUS")

    st.markdown(
        '<span class="status-dot"></span>Detection engine ready',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<p class="small-note">Model: YOLO11n<br>'
        f'Classes: 5<br>'
        f'Framework: Streamlit</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption("SENTINEL AI  •  HUMAN-ASSISTED REVIEW")


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-POWERED EXAM MONITORING</div>
    <div class="hero-title">Examination Intelligence</div>
    <div class="hero-subtitle">
        Detect suspicious behavioral patterns, analyze examination
        recordings and generate evidence-based review reports.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if selected_page == "Overview":

    st.markdown("### Overview")
    st.caption("Your examination monitoring workspace.")

    assessment = st.session_state.assessment

    if assessment:

        incidents = st.session_state.incidents or []

        total_detections = sum(
            int(i.get("detections", 0)) for i in incidents
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "RISK SCORE",
                f"{assessment['risk_score']}",
                "Out of 100"
            )

        with c2:
            metric_card(
                "RISK LEVEL",
                assessment["risk_level"].upper(),
                "Automated screening"
            )

        with c3:
            metric_card(
                "INCIDENTS",
                assessment["total_incidents"],
                "Temporal incidents"
            )

        with c4:
            metric_card(
                "FRAME DETECTIONS",
                f"{total_detections:,}",
                "YOLO detections"
            )

        st.markdown('<div class="section-label">Risk overview</div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.plotly_chart(
                risk_gauge(
                    assessment["risk_score"],
                    assessment["risk_level"]
                ),
                use_container_width=True
            )

        with col2:
            st.markdown(
                '<div class="panel"><div class="panel-title">'
                'Analysis summary</div></div>',
                unsafe_allow_html=True
            )

            st.write(f"**Video:** {st.session_state.video_name}")
            st.write(
                f"**Duration:** "
                f"{assessment['video_duration']} seconds"
            )
            st.write(
                f"**Incidents:** {assessment['total_incidents']}"
            )
            st.write(
                f"**Combination bonus:** "
                f"{assessment.get('combination_bonus', 0)} points"
            )

            st.markdown("**System interpretation**")
            st.write(assessment["interpretation"])

        st.markdown('<div class="section-label">Detected behaviors</div>',
                    unsafe_allow_html=True)

        breakdown = assessment["behavior_breakdown"]

        if breakdown:
            df = pd.DataFrame(
                list(breakdown.items()),
                columns=["Behavior", "Score"]
            )

            fig = px.bar(
                df,
                x="Behavior",
                y="Score",
                text="Score"
            )

            fig.update_traces(
                marker_color="#7185ff",
                texttemplate="%{text:.2f}",
                textposition="outside"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )
        else:
            st.info("No behavior detections recorded.")

    else:

        st.markdown("""
        <div class="panel">
            <h3>Welcome to Sentinel AI</h3>
            <p>
                No examination video has been analyzed yet.
                Navigate to Video Analysis to upload a recording
                and begin monitoring.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        if st.button("Go to Video Analysis", use_container_width=True):
            st.session_state.page = "Video Analysis"
            st.rerun()


# ============================================================
# VIDEO ANALYSIS PAGE
# ============================================================

elif selected_page == "Video Analysis":

    st.markdown("### Video Analysis")
    st.caption("Upload, process and inspect examination recordings.")

    uploaded_file = st.file_uploader(
        "Upload examination recording",
        type=["mp4", "mov", "avi", "mkv"],
        key="exam_video"
    )

    if uploaded_file:

        st.markdown("#### Uploaded recording")

        st.video(uploaded_file)

        st.caption(
            f"File: {uploaded_file.name}  |  "
            f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button(
            "▶  Run AI Analysis",
            type="primary",
            use_container_width=True
        ):

            clear_results()

            temp_path = None

            try:

                if not MODEL_PATH.exists():
                    raise FileNotFoundError(
                        f"YOLO model not found: {MODEL_PATH}"
                    )

                suffix = Path(uploaded_file.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = Path(temp_file.name)

                progress = st.progress(0)
                status = st.empty()

                status.info("Reading video...")
                duration = get_duration(temp_path)
                progress.progress(10)

                status.info("Loading YOLO behavior detector...")

                detector = VideoDetector(
                    model_path=str(MODEL_PATH),
                    confidence=0.25
                )

                progress.progress(20)

                status.info(
                    "Detecting behavior and creating annotated video..."
                )

                incidents = detector.detect_video(
                    str(temp_path),
                    show_window=False
                )

                annotated_path = Path(detector.last_output_path)

                if not annotated_path.exists():
                    raise RuntimeError(
                        "Annotated video was not generated."
                    )

                progress.progress(70)

                status.info("Calculating examination risk...")

                assessor = RiskAssessor()

                assessment = assessor.assess(
                    incidents,
                    video_duration=duration
                )

                progress.progress(85)

                status.info("Generating examination reports...")

                writer = ReportWriter()

                report_paths = writer.write_report(
                    assessment,
                    video_name=uploaded_file.name
                )

                st.session_state.assessment = assessment
                st.session_state.incidents = incidents
                st.session_state.video_name = uploaded_file.name
                st.session_state.annotated_video_path = str(
                    annotated_path
                )
                st.session_state.report_paths = report_paths
                st.session_state.analysis_complete = True

                progress.progress(100)
                status.success("Analysis completed successfully.")

                st.success(
                    "Your annotated video and reports are ready."
                )

            except Exception as error:

                st.error(f"Analysis failed: {error}")
                st.exception(error)

            finally:

                if temp_path and temp_path.exists():
                    temp_path.unlink()

    if st.session_state.analysis_complete:

        st.markdown("---")
        st.markdown("#### Annotated video output")

        video_path = Path(
            st.session_state.annotated_video_path
        )

        if video_path.exists():

            st.video(str(video_path))

            with open(video_path, "rb") as file:
                video_bytes = file.read()

            st.download_button(
                "⬇ Download Annotated Examination Video",
                data=video_bytes,
                file_name=(
                    Path(st.session_state.video_name).stem
                    + "_annotated.mp4"
                ),
                mime="video/mp4",
                use_container_width=True
            )

        st.markdown("---")
        st.markdown("#### Analysis result")

        a, b, c = st.columns(3)

        with a:
            st.metric(
                "Risk score",
                f"{st.session_state.assessment['risk_score']} / 100"
            )

        with b:
            st.metric(
                "Risk level",
                st.session_state.assessment["risk_level"]
            )

        with c:
            st.metric(
                "Incidents",
                st.session_state.assessment["total_incidents"]
            )


# ============================================================
# DETECTION INSIGHTS PAGE
# ============================================================

elif selected_page == "Detection Insights":

    st.markdown("### Detection Insights")
    st.caption("Explore individual behavior detections and their timing.")

    if not st.session_state.analysis_complete:

        st.info("Analyze a video first to see detection insights.")

    else:

        incidents = st.session_state.incidents or []

        if incidents:

            df = pd.DataFrame(incidents)

            df["start_time"] = pd.to_numeric(df["start_time"])
            df["end_time"] = pd.to_numeric(df["end_time"])

            st.markdown("#### Behavior frequency")

            frequency = (
                df.groupby("behavior")["detections"]
                .sum()
                .reset_index()
            )

            fig = px.pie(
                frequency,
                names="behavior",
                values="detections",
                hole=0.55
            )

            fig.update_layout(
                paper_bgcolor="#111a2b",
                plot_bgcolor="#111a2b",
                font_color="#e8edf7",
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown("#### Incident timeline")

            timeline = df.copy()

            timeline["incident"] = (
                timeline["behavior"]
                + " #"
                + (timeline.index + 1).astype(str)
            )

            fig = px.timeline(
                timeline,
                x_start="start_time",
                x_end="end_time",
                y="incident",
                color="behavior"
            )

            fig.update_layout(
                paper_bgcolor="#111a2b",
                plot_bgcolor="#111a2b",
                font_color="#e8edf7",
                height=max(300, len(timeline) * 55)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown("#### Detailed incident records")

            display_df = df.rename(
                columns={
                    "behavior": "Behavior",
                    "start_time": "Start (sec)",
                    "end_time": "End (sec)",
                    "duration": "Duration (sec)",
                    "detections": "Frame detections",
                    "average_confidence": "Confidence"
                }
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No incidents detected in the analyzed video.")


# ============================================================
# REPORTS PAGE
# ============================================================

elif selected_page == "Reports":

    st.markdown("### Examination Reports")
    st.caption("Download the generated analysis and evidence.")

    if not st.session_state.analysis_complete:

        st.info("No reports available. Analyze an examination video first.")

    else:

        assessment = st.session_state.assessment
        report_paths = st.session_state.report_paths

        st.markdown("#### Report summary")

        st.write(f"**Video:** {st.session_state.video_name}")
        st.write(f"**Risk score:** {assessment['risk_score']} / 100")
        st.write(f"**Risk level:** {assessment['risk_level']}")
        st.write(f"**Incidents:** {assessment['total_incidents']}")

        st.markdown("---")

        json_path = Path(report_paths["json_report"])
        txt_path = Path(report_paths["text_report"])

        col1, col2 = st.columns(2)

        with col1:

            if json_path.exists():

                with open(json_path, "rb") as file:
                    st.download_button(
                        "⬇ Download JSON Report",
                        data=file.read(),
                        file_name=json_path.name,
                        mime="application/json",
                        use_container_width=True
                    )

        with col2:

            if txt_path.exists():

                with open(txt_path, "rb") as file:
                    st.download_button(
                        "⬇ Download TXT Report",
                        data=file.read(),
                        file_name=txt_path.name,
                        mime="text/plain",
                        use_container_width=True
                    )

        video_path = Path(
            st.session_state.annotated_video_path
        )

        if video_path.exists():

            with open(video_path, "rb") as file:
                st.download_button(
                    "⬇ Download Annotated Video",
                    data=file.read(),
                    file_name=video_path.name,
                    mime="video/mp4",
                    use_container_width=True
                )

        st.markdown("---")

        st.markdown("#### Recommendations")

        for recommendation in assessment["recommendations"]:
            st.write(f"• {recommendation}")

        st.info(assessment["interpretation"])


# ============================================================
# GLOBAL FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#65738e; font-size:11px;">
        SENTINEL AI · EXAMINATION INTELLIGENCE PLATFORM<br>
        Automated screening indicators are not proof of malpractice.
        Human review is required.
    </div>
    """,
    unsafe_allow_html=True
)
