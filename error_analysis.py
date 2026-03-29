import pandas as pd # 导入pandas库，用于数据处理和分析
import matplotlib.pyplot as plt # 导入matplotlib库，用于数据可视化
from sklearn.model_selection import train_test_split # 导入train_test_split用于分割数据集
from sklearn.feature_extraction.text import TfidfVectorizer # 导入TfidfVectorizer用于文本向量化
from sklearn.linear_model import LogisticRegression # 导入LogisticRegression用于训练分类器
from sklearn.metrics import accuracy_score # 导入准确率评估指标
import numpy as np # 导入numpy库，用于数值计算

# 设置matplotlib以支持中文显示，避免乱码
plt.rcParams['font.family'] = 'Microsoft YaHei' # 设置字体为微软雅黑，适用于Windows中文系统
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# 日志文件设置
log_file = open("D:\\AI project\\data wash\\error_analysis_log.txt", "w", encoding="utf-8") # 打开日志文件
def log_print(message):
    print(message) # 在终端打印，方便调试
    log_file.write(message + "\n") # 将信息写入日志文件
    log_file.flush() # 立即刷新缓冲区到磁盘

# 数据文件路径
file_path = r'C:\Users\19530\OneDrive\Desktop\sentiment_project\Reviews.csv' # 定义CSV文件的完整路径

try:
    log_print("开始执行错误分析脚本...")

    # 1. 读取前50000行数据
    df = pd.read_csv(file_path, nrows=50000) # 读取CSV文件的前50000行数据
    log_print("数据读取成功，已读取前50000行。")

    # 2. 数据清洗：只保留 Text 和 Score 两列，删除Score=3，1-2分=0负面，4-5分=1正面
    df = df[['Text', 'Score']] # 筛选DataFrame，只保留'Text'和'Score'两列
    log_print("已成功保留 'Text' 和 'Score' 两列。")

    df = df[df['Score'] != 3] # 删除评分3的数据
    log_print("已成功删除评分3的数据。")

    def convert_score_to_sentiment(score):
        if score in [1, 2]:
            return 0 # 标记为0（负面）
        elif score in [4, 5]:
            return 1 # 标记为1（正面）
        else:
            return None

    df['Sentiment'] = df['Score'].apply(convert_score_to_sentiment) # 将'Score'列转换为'Sentiment'标签
    df.dropna(subset=['Sentiment'], inplace=True) # 删除可能存在的空情感标签行
    df['Sentiment'] = df['Sentiment'].astype(int) # 确保情感标签为整数类型
    log_print("已成功将评分转换为情感标签（0为负面，1为正面）。")

    # 分离特征和标签
    X = df['Text'] # 特征X为评论文本
    y = df['Sentiment'] # 标签y为情感分类

    # 3. 重新训练TF-IDF + 逻辑回归模型（class_weight='balanced'）
    # 将文本数据分割为训练集和测试集
    X_train, X_test, y_train, y_test_true = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y) # 按照80/20比例分割，并保持标签比例一致
    log_print("数据集已分割为训练集和测试集。")

    # 重新创建DataFrame以保留原始索引，方便后续查找
    X_test_df = X_test.to_frame(name='Text') # 将X_test转换为DataFrame
    X_test_df['True_Sentiment'] = y_test_true # 添加真实标签列

    # 初始化TF-IDF向量化器
    tfidf_vectorizer = TfidfVectorizer(max_features=5000) # 设置最大特征数为5000
    # 在训练集上拟合TF-IDF模型并转换训练集文本
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train) # 拟合训练集并转换文本为TF-IDF向量
    # 转换测试集文本
    X_test_tfidf = tfidf_vectorizer.transform(X_test) # 使用已拟合的模型转换测试集文本
    log_print("文本已使用TF-IDF向量化。")

    # 初始化逻辑回归模型，设置class_weight='balanced'处理类别不平衡问题
    model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42) # 设置最大迭代次数，平衡类别权重，选择liblinear优化器
    log_print("逻辑回归模型已初始化 (class_weight='balanced')。")

    # 训练模型
    model.fit(X_train_tfidf, y_train) # 使用TF-IDF向量化的训练数据训练模型
    log_print("模型训练完成。")

    # 进行预测
    y_test_pred = model.predict(X_test_tfidf) # 使用训练好的模型对测试集进行预测
    accuracy = accuracy_score(y_test_true, y_test_pred) # 计算准确率
    log_print(f"模型在测试集上的准确率: {accuracy:.4f}")

    # 将预测结果添加到测试集DataFrame中
    X_test_df['Predicted_Sentiment'] = y_test_pred # 添加预测标签列

    # 4. 找出所有预测错误的样本，分为两类
    # 找出预测错误的样本
    error_samples = X_test_df[X_test_df['True_Sentiment'] != X_test_df['Predicted_Sentiment']] # 筛选出真实标签不等于预测标签的样本
    log_print(f"总共有 {len(error_samples)} 条评论被错误预测。")

    # 正面被误判为负面 (True: 1, Predicted: 0)
    positive_as_negative = error_samples[(error_samples['True_Sentiment'] == 1) & (error_samples['Predicted_Sentiment'] == 0)] # 筛选出真实为正面但预测为负面的样本
    log_print(f"其中，正面被误判为负面的评论有 {len(positive_as_negative)} 条。")

    # 负面被误判为正面 (True: 0, Predicted: 1)
    negative_as_positive = error_samples[(error_samples['True_Sentiment'] == 0) & (error_samples['Predicted_Sentiment'] == 1)] # 筛选出真实为负面但预测为正面的样本
    log_print(f"其中，负面被误判为正面的评论有 {len(negative_as_positive)} 条。")

    # 5. 每类随机抽取50条，保存到 error_samples.csv
    # 随机抽取样本
    sampled_positive_as_negative = positive_as_negative.sample(n=min(50, len(positive_as_negative)), random_state=42) # 从正面被误判为负面中随机抽取50条或所有
    sampled_negative_as_positive = negative_as_positive.sample(n=min(50, len(negative_as_positive)), random_state=42) # 从负面被误判为正面中随机抽取50条或所有

    # 合并抽样结果
    final_error_samples = pd.concat([sampled_positive_as_negative, sampled_negative_as_positive]) # 合并两类抽样样本

    # 保存到CSV文件
    error_output_path = r'D:\AI project\data wash\error_samples.csv' # 定义错误样本输出路径
    final_error_samples.to_csv(error_output_path, index=False, encoding='utf-8') # 保存到CSV文件，不包含索引
    log_print(f"随机抽取的错误样本已保存到：{error_output_path}")

    # 6. 统计每条评论的词数，画箱线图对比正确预测和错误预测的评论长度分布
    # 计算原始评论的词数
    X_test_df['Word_Count'] = X_test_df['Text'].apply(lambda x: len(str(x).split())) # 计算每条评论的词数

    # 区分正确预测和错误预测的样本
    correct_predictions = X_test_df[X_test_df['True_Sentiment'] == X_test_df['Predicted_Sentiment']] # 筛选出正确预测的样本
    incorrect_predictions = X_test_df[X_test_df['True_Sentiment'] != X_test_df['Predicted_Sentiment']] # 筛选出错误预测的样本

    log_print(f"正确预测评论的平均词数: {correct_predictions['Word_Count'].mean():.2f}")
    log_print(f"错误预测评论的平均词数: {incorrect_predictions['Word_Count'].mean():.2f}")

    # 绘制箱线图
    plt.figure(figsize=(8, 6)) # 创建一个图形，并设置大小
    plt.boxplot([correct_predictions['Word_Count'], incorrect_predictions['Word_Count']],
                labels=['正确预测评论', '错误预测评论'],
                patch_artist=True, medianprops={'color':'red'}) # 绘制箱线图，设置标签和中位数颜色

    plt.title('评论词数分布：正确预测 vs 错误预测', fontsize=14) # 设置图表标题
    plt.xlabel('预测类型', fontsize=12) # 设置X轴标签
    plt.ylabel('评论词数', fontsize=12) # 设置Y轴标签
    plt.grid(axis='y', linestyle='--', alpha=0.7) # 添加Y轴网格线
    plt.tight_layout() # 调整布局，避免标签重叠

    # 保存箱线图为 length_analysis.png
    length_analysis_output_path = r'D:\AI project\data wash\length_analysis.png' # 定义图片保存路径
    plt.savefig(length_analysis_output_path) # 保存图表
    log_print(f"评论长度分析箱线图已保存到：{length_analysis_output_path}")

finally:
    log_file.close() # 确保日志文件被关闭
    log_print("错误分析脚本执行完毕。")
