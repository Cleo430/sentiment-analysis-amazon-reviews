import pandas as pd # 导入pandas库，用于数据处理和分析
import matplotlib.pyplot as plt # 导入matplotlib库，用于设置字体（虽然本脚本不直接绘图，但为保持一致性设置）
from sklearn.model_selection import train_test_split # 导入train_test_split用于分割数据集
from sklearn.feature_extraction.text import TfidfVectorizer # 导入TfidfVectorizer用于文本向量化
from sklearn.linear_model import LogisticRegression # 导入LogisticRegression用于训练分类器
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score # 导入评估指标

# 设置matplotlib以支持中文显示，避免乱码
plt.rcParams['font.family'] = 'Microsoft YaHei' # 设置字体为微软雅黑，适用于Windows中文系统
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# 数据文件路径
file_path = r'C:\Users\19530\OneDrive\Desktop\sentiment_project\Reviews.csv' # 定义CSV文件的完整路径

log_file = open("D:\\AI project\\data wash\\train_model_log.txt", "w", encoding="utf-8") # 打开日志文件
def log_print(message):
    #print(message) # 注释掉，避免沙箱环境下的print问题
    log_file.write(message + "\n")

# 1. 读取前50000行数据
df = pd.read_csv(file_path, nrows=50000) # 读取CSV文件的前50000行数据
log_print("数据读取成功，已读取前50000行。") # 打印提示信息

# 2. 只保留 Text 和 Score 两列
df = df[['Text', 'Score']] # 筛选DataFrame，只保留'Text'和'Score'两列
log_print("已成功保留 'Text' 和 'Score' 两列。") # 打印提示信息

# 3. 删除Score=3的行，1-2分标记为0（负面），4-5分标记为1（正面）
df = df[df['Score'] != 3] # 删除评分3的数据
log_print("已成功删除评分3的数据。") # 打印提示信息

# 定义一个函数，用于将评分转换为情感标签
def convert_score_to_sentiment(score):
    if score in [1, 2]: # 如果评分是1或2
        return 0 # 标记为0（负面）
    elif score in [4, 5]: # 如果评分是4或5
        return 1 # 标记为1（正面）
    else:
        return None # 其他情况返回None，理论上不会出现

df['Sentiment'] = df['Score'].apply(convert_score_to_sentiment) # 将'Score'列转换为'Sentiment'标签
df.dropna(subset=['Sentiment'], inplace=True) # 删除可能存在的空情感标签行
df['Sentiment'] = df['Sentiment'].astype(int) # 确保情感标签为整数类型
log_print("已成功将评分转换为情感标签（0为负面，1为正面）。") # 打印提示信息

# 分离特征和标签
X = df['Text'] # 特征X为评论文本
y = df['Sentiment'] # 标签y为情感分类

# 4. 文本向量化：TF-IDF
# 将文本数据分割为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y) # 按照80/20比例分割，并保持标签比例一致
log_print("数据集已分割为训练集和测试集。") # 打印提示信息

# 初始化TF-IDF向量化器
tfidf_vectorizer = TfidfVectorizer(max_features=5000) # 设置最大特征数为5000
# 在训练集上拟合TF-IDF模型并转换训练集文本
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train) # 拟合训练集并转换文本为TF-IDF向量
# 转换测试集文本
X_test_tfidf = tfidf_vectorizer.transform(X_test) # 使用已拟合的模型转换测试集文本
log_print("文本已使用TF-IDF向量化。") # 打印提示信息

# 5. 训练逻辑回归分类器并处理数据不平衡
# 初始化逻辑回归模型，设置class_weight='balanced'处理类别不平衡问题
model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42) # 设置最大迭代次数，平衡类别权重，选择liblinear优化器
log_print("逻辑回归模型已初始化 (class_weight='balanced')。") # 打印提示信息

# 训练模型
model.fit(X_train_tfidf, y_train) # 使用TF-IDF向量化的训练数据训练模型
log_print("模型训练完成。") # 打印提示信息

# 6. 评估模型
# 在测试集上进行预测
y_pred = model.predict(X_test_tfidf) # 使用训练好的模型对测试集进行预测

# 计算准确率
accuracy = accuracy_score(y_test, y_pred) # 计算准确率
log_print(f"\n模型的准确率 (Accuracy): {accuracy:.4f}") # 打印准确率

# 计算混淆矩阵
conf_matrix = confusion_matrix(y_test, y_pred) # 计算混淆矩阵
log_print("混淆矩阵 (Confusion Matrix):") # 打印提示信息
log_print(str(conf_matrix)) # 打印混淆矩阵

# 计算F1分数
f1 = f1_score(y_test, y_pred) # 计算F1分数
log_print(f"F1 分数 (F1 Score): {f1:.4f}") # 打印F1分数

log_file.close() # 关闭日志文件
