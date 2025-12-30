import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import base64
import plotly.express as px
import plotly.graph_objects as go

# 设置页面配置
st.set_page_config(
    page_title="企鹅种类预测",
    page_icon="🐧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 加载和预处理数据
@st.cache_data
def load_data():
    # 读取CSV文件
    try:
        df = pd.read_csv('penguins_clean.csv', encoding='utf-8')
    except:
        try:
            df = pd.read_csv('penguins-chinese.csv', encoding='gbk')
            # 重命名列名为英文
            df.columns = ['species', 'island', 'bill_length_mm', 'bill_depth_mm', 
                          'flipper_length_mm', 'body_mass_g', 'sex', 'year']
        except:
            try:
                df = pd.read_csv('penguins-chinese.csv', encoding='utf-8')
                df.columns = ['species', 'island', 'bill_length_mm', 'bill_depth_mm', 
                              'flipper_length_mm', 'body_mass_g', 'sex', 'year']
            except:
                df = pd.read_csv('penguins-chinese.csv', encoding='gb2312')
                df.columns = ['species', 'island', 'bill_length_mm', 'bill_depth_mm', 
                              'flipper_length_mm', 'body_mass_g', 'sex', 'year']
    
    # 删除缺失值
    df = df.dropna()
    
    return df

# 训练模型
@st.cache_data
def train_model(df):
    # 准备特征和标签
    features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
    X = df[features]
    y = df['species']
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 训练随机森林模型
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 计算准确率
    accuracy = model.score(X_test, y_test)
    
    return model, accuracy, X_test, y_test

def display_penguin_image(species_name):
    """显示企鹅图片"""
    penguin_images = {
        "阿德利企鹅": "阿德利企鹅.png",
        "帽带企鹅": "帽带企鹅.png", 
        "巴布亚企鹅": "巴布亚企鹅.png"
    }
    
    if species_name in penguin_images:
        try:
            with open(penguin_images[species_name], "rb") as f:
                data = f.read()
                encoded = base64.b64encode(data).decode()
                st.markdown(
                    f'<img src="data:image/png;base64,{encoded}" width="200">',
                    unsafe_allow_html=True
                )
        except:
            st.write(f"🐧 {species_name}")
    else:
        st.write(f"🐧 {species_name}")

def main():
    # 自定义CSS样式
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .prediction-result {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .feature-input {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # 主标题
    st.markdown('<div class="main-header">🐧 企鹅种类智能预测系统</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">基于机器学习的企鹅种类识别，输入身体特征即可预测企鹅种类</div>', unsafe_allow_html=True)
    
    # 加载数据
    df = load_data()
    
    # 创建标签页
    tab1, tab2, tab3 = st.tabs(["🔮 预测分析", "📊 数据探索", "📈 模型信息"])
    
    with tab1:
        show_prediction_tab(df)
    
    with tab2:
        show_exploration_tab(df)
        
    with tab3:
        show_model_info_tab(df)

def show_prediction_tab(df):
    # 自动训练模型
    if 'model' not in st.session_state:
        with st.spinner("正在初始化模型..."):
            model, accuracy, X_test, y_test = train_model(df)
            st.session_state.model = model
            st.session_state.accuracy = accuracy
            st.session_state.trained = True
    
    # 特征输入区域
    st.markdown("### 🎯 输入企鹅特征")
    
    with st.container():
        st.markdown('<div class="feature-input">', unsafe_allow_html=True)
        
        bill_length = st.slider(
            "🦆 嘴峰长度 (mm)", 
            min_value=30.0, max_value=70.0, value=45.0, step=0.1,
            help="企鹅嘴峰的长度，通常在30-70毫米之间"
        )
        
        bill_depth = st.slider(
            "📏 嘴峰深度 (mm)", 
            min_value=10.0, max_value=25.0, value=17.0, step=0.1,
            help="企鹅嘴峰的深度，通常在10-25毫米之间"
        )
        
        flipper_length = st.slider(
            "🪶 翅膀长度 (mm)", 
            min_value=170.0, max_value=240.0, value=200.0, step=1.0,
            help="企鹅翅膀的长度，通常在170-240毫米之间"
        )
        
        body_mass = st.slider(
            "⚖️ 身体质量 (g)", 
            min_value=2500.0, max_value=7000.0, value=4000.0, step=50.0,
            help="企鹅的体重，通常在2500-7000克之间"
        )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 预测按钮
    if st.button("🔮 开始预测", type="primary", use_container_width=True):
        # 进行预测
        features = np.array([[bill_length, bill_depth, flipper_length, body_mass]])
        prediction = st.session_state.model.predict(features)[0]
        probability = st.session_state.model.predict_proba(features)[0]
        
        st.session_state.prediction = prediction
        st.session_state.probability = probability
    
    # 预测结果区域
    st.markdown("---")
    st.markdown("### 🎯 预测结果")
    
    if 'prediction' in st.session_state:
        # 显示预测结果
        prediction = st.session_state.prediction
        probability = st.session_state.probability
        
        st.markdown(f'<div class="prediction-result">预测结果: {prediction}</div>', unsafe_allow_html=True)
        
        # 显示概率分布
        species_names = st.session_state.model.classes_
        prob_df = pd.DataFrame({
            '企鹅种类': species_names,
            '预测概率': probability
        }).sort_values('预测概率', ascending=False)
        
        # 创建概率条形图
        fig = px.bar(
            prob_df, 
            x='预测概率', 
            y='企鹅种类',
            orientation='h',
            color='预测概率',
            color_continuous_scale='viridis',
            title="各种类预测概率"
        )
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # 显示企鹅图片
        display_penguin_image(prediction)
        
        # 显示模型准确率
        st.markdown(f"""
        <div class="metric-card">
            <h4>模型准确率</h4>
            <h2>{st.session_state.accuracy:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("👆 请输入企鹅特征并点击预测按钮")
        
        # 显示示例
        st.markdown("### 📋 特征说明")
        st.markdown("""
        - **嘴峰长度**: 从企鹅嘴尖到头部的距离
        - **嘴峰深度**: 企鹅嘴峰的厚度
        - **翅膀长度**: 企鹅翅膀的长度
        - **身体质量**: 企鹅的体重
        """)

def show_exploration_tab(df):
    st.markdown("### 📊 数据集概览")
    
    # 指标卡片 - 改为单行显示
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>总样本数</h4>
            <h2>{len(df)}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>企鹅种类</h4>
            <h2>{df['species'].nunique()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h4>栖息岛屿</h4>
            <h2>{df['island'].nunique()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h4>观测年份</h4>
            <h2>{df['year'].nunique()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 企鹅种类分布 - 垂直布局
    st.markdown("### 🐧 企鹅种类分布")
    species_count = df['species'].value_counts()
    fig1 = px.pie(
        values=species_count.values, 
        names=species_count.index,
        title="企鹅种类分布",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig1, use_container_width=True)
    
    # 特征相关性热力图 - 垂直布局
    st.markdown("### 🔥 特征相关性分析")
    features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
    corr_matrix = df[features].corr()
    
    fig2 = px.imshow(
        corr_matrix,
        title="特征相关性矩阵",
        color_continuous_scale='RdBu',
        aspect="auto"
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    # 特征分布
    st.markdown("### 📈 特征分布分析")
    
    feature_names = {
        'bill_length_mm': '嘴峰长度 (mm)',
        'bill_depth_mm': '嘴峰深度 (mm)', 
        'flipper_length_mm': '翅膀长度 (mm)',
        'body_mass_g': '身体质量 (g)'
    }
    
    selected_feature = st.selectbox("选择要分析的特征", list(feature_names.keys()), format_func=lambda x: feature_names[x])
    
    fig3 = px.box(
        df, 
        x='species', 
        y=selected_feature,
        title=f"{feature_names[selected_feature]}按企鹅种类分布",
        color='species'
    )
    st.plotly_chart(fig3, use_container_width=True)

def show_model_info_tab(df):
    st.markdown("### 🤖 模型信息")
    
    if 'model' not in st.session_state:
        with st.spinner("正在训练模型..."):
            model, accuracy, X_test, y_test = train_model(df)
            st.session_state.model = model
            st.session_state.accuracy = accuracy
            st.session_state.trained = True
    
    # 模型详情 - 垂直布局
    st.markdown("#### 📋 模型详情")
    st.markdown(f"""
    - **算法**: 随机森林 (Random Forest)
    - **特征数量**: 4个
    - **训练样本**: {len(df)}个
    - **模型准确率**: {st.session_state.accuracy:.2%}
    - **树的数量**: 100棵
    """)
    
    # 特征重要性 - 垂直布局
    st.markdown("#### 🎯 特征重要性")
    if hasattr(st.session_state.model, 'feature_importances_'):
        feature_names = ['嘴峰长度', '嘴峰深度', '翅膀长度', '身体质量']
        importance_df = pd.DataFrame({
            '特征': feature_names,
            '重要性': st.session_state.model.feature_importances_
        }).sort_values('重要性', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='重要性',
            y='特征',
            orientation='h',
            title="特征重要性排序"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # 数据统计 - 垂直布局
    st.markdown("#### 📊 数据统计")
    st.dataframe(df.describe(), use_container_width=True)
    
    # 企鹅种类说明 - 垂直布局
    st.markdown("#### 🐧 企鹅种类说明")
    st.markdown("""
    - **阿德利企鹅**: 最小的企鹅种类，嘴峰较短
    - **帽带企鹅**: 中等大小，嘴峰深度适中  
    - **巴布亚企鹅**: 最大的企鹅种类，翅膀最长
    """)

if __name__ == "__main__":
    main()
