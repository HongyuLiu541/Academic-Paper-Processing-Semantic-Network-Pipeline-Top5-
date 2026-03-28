import streamlit as st
import sqlite3
import pandas as pd
import time
import sys
from pathlib import Path

# 将当前目录加入 path 确保能 import 旁边的脚本
BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# 导入各阶段核心函数
try:
    from analyze_papers_db import process_single_article, ThreadSafeCycle, load_api_keys as load_keys_1
    from tagging_papers_batch import process_single_paper, load_api_keys as load_keys_2
    from build_vector_network import get_embedding, cosine_similarity, init_db as init_vector_db
except ImportError as e:
    st.error(f"无法导入核心处理脚本: {e}")

# ================= 1. 配置与初始化 =================
st.set_page_config(
    page_title="Academic Paper Pipeline Dashboard",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(r"F:\Tutorial_Top5\Top5")
DB_PATH = BASE_DIR / "articles.db"
OUTPUT_DIR = BASE_DIR / "Analysis_Output"

# 自定义 CSS 提升美感
st.markdown("""
    <style>
    /* 适配深色/浅色主题的卡片样式 */
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.05);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.1);
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
    .status-card {
        background-color: rgba(128, 128, 128, 0.05);
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        border: 1px solid rgba(128, 128, 128, 0.1);
    }
    /* 进度条美化 */
    div[data-testid="stProgress"] > div > div > div > div {
        background-image: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
    }
    </style>
    """, unsafe_allow_html=True)

# ================= 2. 数据库工具函数 =================
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    return conn

@st.cache_data(ttl=10)
def get_pipeline_stats():
    conn = get_db_connection()
    stats = {}
    
    # 总篇数
    stats['total'] = pd.read_sql("SELECT COUNT(*) FROM articles", conn).iloc[0, 0]
    
    # 阶段 0: OCR 完成 (理论上，如果已经有分析结果，则肯定已经过 OCR)
    stats['ocr_done'] = pd.read_sql("SELECT COUNT(*) FROM articles WHERE is_processed=1 OR analysis_result IS NOT NULL", conn).iloc[0, 0]
    
    # 阶段 1: 深度分析完成 (包括 Non-empirical 判定结果)
    stats['analysis_done'] = pd.read_sql("SELECT COUNT(*) FROM articles WHERE analysis_result IS NOT NULL", conn).iloc[0, 0]
    
    # 阶段 2: 标签完成 (检查 article_tags 表)
    try:
        stats['tags_done'] = pd.read_sql("SELECT COUNT(DISTINCT Paperid) FROM article_tags", conn).iloc[0, 0]
    except:
        stats['tags_done'] = 0
        
    # 阶段 3: 向量完成 (检查 article_similarities 表)
    try:
        stats['sim_done'] = pd.read_sql("SELECT COUNT(*) FROM article_similarities", conn).iloc[0, 0]
    except:
        stats['sim_done'] = 0
        
    conn.close()
    return stats

# ================= 3. 侧边栏 =================
st.sidebar.title("🚀 后台管线监控")
st.sidebar.info("本仪表盘用于监控 2700 篇文章的 OCR、分析、打标及向量计算全流程状态。")

stats = get_pipeline_stats()

st.sidebar.markdown("### 📊 全局统计")
st.sidebar.metric("📚 总任务数", f"{stats['total']} 篇")
st.sidebar.progress(stats['ocr_done'] / stats['total'] if stats['total'] > 0 else 0, text=f"OCR 进度: {stats['ocr_done']}")
st.sidebar.progress(stats['analysis_done'] / stats['total'] if stats['total'] > 0 else 0, text=f"分析进度: {stats['analysis_done']}")
st.sidebar.progress(stats['tags_done'] / stats['total'] if stats['total'] > 0 else 0, text=f"打标进度: {stats['tags_done']}")
st.sidebar.progress(stats['sim_done'] / stats['total'] if stats['total'] > 0 else 0, text=f"向量进度: {stats['sim_done']}")

if st.sidebar.button("🔄 刷新数据"):
    st.cache_data.clear()
    st.rerun()

# ================= 4. 主界面 =================
tab1, tab2, tab3 = st.tabs(["📊 总览大屏", "🔍 效果预览", "🛠️ 任务管理"])

with tab1:
    st.header("Pipeline 漏斗转化图")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("OCR 成功率", f"{(stats['ocr_done']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%")
    with col2:
        st.metric("分析转化率", f"{(stats['analysis_done']/stats['ocr_done']*100):.1f}%" if stats['ocr_done'] > 0 else "0%")
    with col3:
        st.metric("打标覆盖率", f"{(stats['tags_done']/stats['analysis_done']*100):.1f}%" if stats['analysis_done'] > 0 else "0%")
    with col4:
        st.metric("向量互联率", f"{(stats['sim_done']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%")

    # 饼图展示分布
    import plotly.graph_objects as go
    fig = go.Figure(go.Funnel(
        y = ["总录入", "OCR 提取", "维度分析", "多维打标", "向量互联"],
        x = [stats['total'], stats['ocr_done'], stats['analysis_done'], stats['tags_done'], stats['sim_done']],
        textinfo = "value+percent initial"
    ))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("📄 单篇效果深度预览")
    
    paper_id_input = st.text_input("输入 Paper ID (例如: 10374):", "")
    
    if paper_id_input:
        conn = get_db_connection()
        paper_data = pd.read_sql(f"SELECT * FROM articles WHERE Paperid='{paper_id_input}'", conn)
        
        if not paper_data.empty:
            row = paper_data.iloc[0]
            
            c1, c2 = st.columns([1, 1])
            with c1:
                st.subheader("📝 OCR 原文 (Markdown)")
                st.code(row['markdown_content'][:2000] + "...", language="markdown")
            
            with c2:
                st.subheader("🧪 维度分析 (中文)")
                if row['analysis_result']:
                    st.markdown(row['analysis_result'])
                else:
                    st.warning("暂无分析结果")

            # 标签与推荐
            st.divider()
            cc1, cc2 = st.columns(2)
            with cc1:
                st.subheader("🏷️ 核心标签 (Tags)")
                tags_df = pd.read_sql(f"SELECT tag_category, tag1, score1, reason1, tag2, score2, reason2, tag3, score3, reason3 FROM article_tags WHERE Paperid='{paper_id_input}'", conn)
                if not tags_df.empty:
                    st.table(tags_df)
                else:
                    st.info("尚未进行打标")
            
            with cc2:
                st.subheader("🔗 语义推荐 (Recommendations)")
                sim_df = pd.read_sql(f"SELECT * FROM article_similarities WHERE Paperid='{paper_id_input}'", conn)
                if not sim_df.empty:
                    rec_ids = [sim_df.iloc[0][f'global_similar_id_{i}'] for i in range(1, 6)]
                    st.write("最相似的 5 个案例：")
                    st.success(", ".join([str(i) for i in rec_ids if i != "null"]))
                else:
                    st.info("尚未计算相似度")
                    
        else:
            st.error(f"未找到 PaperID: {paper_id_input}")
        conn.close()
    else:
        st.write("请在上方输入 ID 或从最新列表中选择。")

with tab3:
    st.header("⚙️ 交互式跑批与控制中心")
    
    st.markdown("""
    <div class='status-card' style='background-color: rgba(255, 165, 0, 0.1); border: 1px solid orange;'>
    ⚠️ <b>交互运行须知</b>：在此处运行会占用当前网页进程，适合小批量（5-20篇）快速验证。大规模跑批请在终端运行。
    </div>
    """, unsafe_allow_html=True)

    batch_size = st.slider("选择每波运行篇数：", 1, 50, 5)
    
    col_a, col_b, col_c = st.columns(3)
    
    # --- 阶段 1：分析 ---
    with col_a:
        st.subheader("1. 深度分析")
        if st.button(f"🧠 运行下 {batch_size} 篇分析"):
            conn = get_db_connection()
            # 找到已 OCR 但未分析的文章
            to_process = pd.read_sql(f"SELECT Paperid, markdown_content FROM articles WHERE is_processed=1 AND analysis_result IS NULL LIMIT {batch_size}", conn)
            conn.close()
            
            if to_process.empty:
                st.success("🎉 所有已 OCR 文章均已分析完成！")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                # 初始化 Keys
                keys = ThreadSafeCycle(load_keys_1())
                for idx, row in to_process.iterrows():
                    pid = row['Paperid']
                    status_text.text(f"⏳ 正在分析: {pid} ...")
                    process_single_article(pid, row['markdown_content'], keys)
                    progress_bar.progress((idx + 1) / len(to_process))
                status_text.success(f"✅ 已完成 {len(to_process)} 篇分析！")
                st.rerun()

    # --- 阶段 2：打标 ---
    with col_b:
        st.subheader("2. 自动化打标")
        if st.button(f"🏷️ 运行下 {batch_size} 篇打标"):
            conn = get_db_connection()
            # 找到已分析但未在标签表中完全打标的文章 (这里简化为查询前 N 篇)
            all_dirs = [d for d in OUTPUT_DIR.iterdir() if d.is_dir()]
            conn.close()
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            count = 0
            for d in all_dirs:
                if count >= batch_size: break
                pid = d.name
                # 核实是否已打标（简单检查文件是否存在）
                if not (d / f"{pid}_tag_citm.json").exists():
                    status_text.text(f"⏳ 正在打标: {pid} ...")
                    process_single_paper(d)
                    count += 1
                    progress_bar.progress(count / batch_size)
            
            if count == 0:
                st.info("尚未发现待打标的新文件夹。")
            else:
                status_text.success(f"✅ 已完成 {count} 篇打标！")
                st.rerun()

    # --- 阶段 3：向量 ---
    with col_c:
        st.subheader("3. 语义推荐")
        if st.button("🌐 更新相似度网络"):
            st.info("注意：全量向量计算较为耗时（110篇约需2分钟）。")
            # 这里调用 build_vector_network 的核心部分（简化版或全量）
            from build_vector_network import main as run_vector_main
            with st.spinner("正在构建全局语义网络..."):
                run_vector_main()
            st.success("✅ 向量相似度全量更新完成！")
            st.rerun()

    st.divider()
    st.subheader("📜 数据库管理")
    # ... (原有结构保持)

# 自动刷新
st.caption("每 60 秒自动更新统计数据")
time.sleep(1) # 给用户一点反应时间
st.empty()
